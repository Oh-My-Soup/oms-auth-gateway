//! Hashed scoped client bearer token registry with constant-time verification and per-client
//! `(allowed_providers, allowed_routes, allowed_models, quota)` enforcement (`RFC-0001 R19`,
//! `CS-34`, `CS-36`, `CS-54`).
//!
//! Raw client bearer tokens are NEVER retained in memory or serialized. Tokens are stored strictly
//! as 32-byte SHA-256 digests and verified in constant time across the full registry via
//! [`subtle::ConstantTimeEq`].

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::{
        Mutex, PoisonError, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

use http::HeaderMap;
use serde::{Deserialize, Serialize};
use subtle::{Choice, ConstantTimeEq as _};

use crate::{
    error::AuthGatewayError,
    http_util::{hash_bearer_tokens, sha256_token},
    secret::SecretText,
};

/// Maximum scoped clients admitted in one gateway registry (`CS-37`).
pub const MAX_GATEWAY_CLIENTS: usize = 1_024;

/// Default sliding-window duration for per-client request/token quotas (1 hour).
pub const DEFAULT_QUOTA_WINDOW_MS: u64 = 60 * 60 * 1_000;

/// Canonical routes served by the auth gateway (strictly excluding proprietary endpoints).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GatewayRoute {
    /// `GET /healthz`
    Healthz,
    /// `GET /v1/models`
    ModelsList,
    /// `GET /v1/pi/models`
    PiModelsList,
    /// `GET /v1/usage` (gateway-wide admin route)
    Usage,
    /// `GET /v1/credentials/check` (gateway-wide admin route)
    CredentialsCheck,
    /// `POST /v1/chat/completions`
    OpenAiChat,
    /// `POST /v1/responses`
    OpenAiResponses,
    /// `POST /v1/messages`
    AnthropicMessages,
    /// `POST /v1/pi/stream`
    PiNativeStream,
}

impl GatewayRoute {
    /// Canonical HTTP path for this route.
    pub const fn path(self) -> &'static str {
        match self {
            Self::Healthz => "/healthz",
            Self::ModelsList => "/v1/models",
            Self::PiModelsList => "/v1/pi/models",
            Self::Usage => "/v1/usage",
            Self::CredentialsCheck => "/v1/credentials/check",
            Self::OpenAiChat => "/v1/chat/completions",
            Self::OpenAiResponses => "/v1/responses",
            Self::AnthropicMessages => "/v1/messages",
            Self::PiNativeStream => "/v1/pi/stream",
        }
    }

    /// Parse a route from a URL path or canonical route identifier.
    pub fn parse(raw: &str) -> Result<Self, AuthGatewayError> {
        match raw.trim() {
            "/healthz" | "healthz" => Ok(Self::Healthz),
            "/v1/models" | "models_list" => Ok(Self::ModelsList),
            "/v1/pi/models" | "pi_models_list" => Ok(Self::PiModelsList),
            "/v1/usage" | "usage" => Ok(Self::Usage),
            "/v1/credentials/check" | "credentials_check" => Ok(Self::CredentialsCheck),
            "/v1/chat/completions" | "openai_chat" => Ok(Self::OpenAiChat),
            "/v1/responses" | "openai_responses" => Ok(Self::OpenAiResponses),
            "/v1/messages" | "anthropic_messages" => Ok(Self::AnthropicMessages),
            "/v1/pi/stream" | "pi_native_stream" => Ok(Self::PiNativeStream),
            other => Err(AuthGatewayError::InvalidArgument(format!(
                "unknown auth-gateway route `{other}`"
            ))),
        }
    }

    /// Returns `true` for gateway-wide administrative routes denied to scoped clients by default.
    pub const fn is_admin_only(self) -> bool {
        matches!(self, Self::Usage | Self::CredentialsCheck)
    }

    /// Returns `true` for model-inference routes that consume upstream token quotas.
    pub const fn is_inference(self) -> bool {
        matches!(
            self,
            Self::OpenAiChat
                | Self::OpenAiResponses
                | Self::AnthropicMessages
                | Self::PiNativeStream
        )
    }
}

/// Provider access policy attached to a [`ScopedClientToken`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderScope {
    /// Permits all served providers.
    All,
    /// Permits only the explicitly listed provider IDs (empty set denies all providers).
    AllowList(BTreeSet<String>),
}

impl ProviderScope {
    /// Returns `true` when `provider` is permitted by this scope.
    pub fn allows(&self, provider: &str) -> bool {
        match self {
            Self::All => true,
            Self::AllowList(allowed) => allowed.contains(provider),
        }
    }
}

/// Route access policy attached to a [`ScopedClientToken`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteScope {
    /// Permits inference and model-listing routes while denying gateway-wide admin routes.
    AllInference,
    /// Permits only the explicitly listed routes (empty set denies all routes).
    AllowList(BTreeSet<GatewayRoute>),
}

impl RouteScope {
    /// Returns `true` when `route` is permitted by this scope.
    pub fn allows(&self, route: GatewayRoute) -> bool {
        match self {
            Self::AllInference => !route.is_admin_only(),
            Self::AllowList(allowed) => allowed.contains(&route),
        }
    }
}

/// Model-level access policy attached to a [`ScopedClientToken`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelScope {
    /// Permits all served models allowed by `allowed_providers`.
    All,
    /// Permits exact `provider/model_id` grants or `provider/*` wildcard grants (empty denies all).
    Grants {
        /// Exact `provider/model_id` grants.
        exact: BTreeSet<String>,
        /// Providers granted via `provider/*`.
        wildcard_providers: BTreeSet<String>,
    },
}

impl ModelScope {
    /// Parse a list of `"provider/id"` or `"provider/*"` model grants fail-closed.
    pub fn parse_grants(grants: &[String]) -> Result<Self, AuthGatewayError> {
        let mut exact = BTreeSet::new();
        let mut wildcard_providers = BTreeSet::new();
        for grant in grants {
            let Some((provider, model_id)) = grant.split_once('/') else {
                return Err(AuthGatewayError::InvalidArgument(format!(
                    "model grant `{grant}` must have format `provider/id` or `provider/*`"
                )));
            };
            if provider.is_empty()
                || model_id.is_empty()
                || provider.trim() != provider
                || model_id.trim() != model_id
                || (model_id.contains('*') && model_id != "*")
            {
                return Err(AuthGatewayError::InvalidArgument(format!(
                    "invalid model grant `{grant}`"
                )));
            }
            if model_id == "*" {
                wildcard_providers.insert(provider.to_owned());
            } else {
                exact.insert(grant.clone());
            }
        }
        Ok(Self::Grants {
            exact,
            wildcard_providers,
        })
    }

    /// Returns `true` when `(provider, model_id)` is permitted by this model scope.
    pub fn allows(&self, provider: &str, model_id: &str) -> bool {
        match self {
            Self::All => true,
            Self::Grants {
                exact,
                wildcard_providers,
            } => {
                wildcard_providers.contains(provider)
                    || exact.contains(&format!("{provider}/{model_id}"))
            }
        }
    }

    /// Collect providers explicitly named in model grants (for consistency checks against
    /// `allowed_providers`).
    pub fn referenced_providers(&self) -> BTreeSet<String> {
        let mut providers = BTreeSet::new();
        if let Self::Grants {
            exact,
            wildcard_providers,
        } = self
        {
            for prov in wildcard_providers {
                providers.insert(prov.clone());
            }
            for grant in exact {
                if let Some((prov, _)) = grant.split_once('/') {
                    providers.insert(prov.to_owned());
                }
            }
        }
        providers
    }
}

/// Sliding-window request and token quota enforced for a [`ScopedClientToken`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientQuota {
    /// Maximum requests allowed within `window_ms` (`None` = unlimited requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_requests: Option<u64>,
    /// Maximum tokens allowed within `window_ms` (`None` = unlimited tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Sliding quota window duration in milliseconds.
    #[serde(default = "default_quota_window_ms")]
    pub window_ms: u64,
}

const fn default_quota_window_ms() -> u64 {
    DEFAULT_QUOTA_WINDOW_MS
}

impl Default for ClientQuota {
    fn default() -> Self {
        Self {
            max_requests: None,
            max_tokens: None,
            window_ms: DEFAULT_QUOTA_WINDOW_MS,
        }
    }
}

/// Snapshot of a scoped client's current quota consumption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClientQuotaUsage {
    /// Window start timestamp in Unix epoch milliseconds.
    pub window_started_unix_ms: u64,
    /// Requests consumed in the active window.
    pub requests_used: u64,
    /// Tokens consumed in the active window.
    pub tokens_used: u64,
}

/// Scoped client bearer credential stored strictly as a SHA-256 digest with constant-time
/// verification, provider/route/model restrictions, expiry/revocation state, and quota limits.
#[derive(Clone, PartialEq, Eq)]
pub struct ScopedClientToken {
    /// Operator-chosen client name (non-empty, zero control characters).
    pub name: String,
    token_sha256: [u8; 32],
    /// Allowed provider scope.
    pub allowed_providers: ProviderScope,
    /// Allowed gateway route scope.
    pub allowed_routes: RouteScope,
    /// Allowed model scope.
    pub allowed_models: ModelScope,
    /// Per-client sliding-window request/token quota.
    pub quota: ClientQuota,
    /// Optional expiration timestamp in Unix epoch milliseconds (fail-closed once reached).
    pub expires_at_unix_ms: Option<u64>,
    /// Explicit revocation flag (fail-closed when `true`).
    pub revoked: bool,
}

impl fmt::Debug for ScopedClientToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ScopedClientToken")
            .field("name", &self.name)
            .field("token_sha256", &"<redacted-sha256>")
            .field("allowed_providers", &self.allowed_providers)
            .field("allowed_routes", &self.allowed_routes)
            .field("allowed_models", &self.allowed_models)
            .field("quota", &self.quota)
            .field("expires_at_unix_ms", &self.expires_at_unix_ms)
            .field("revoked", &self.revoked)
            .finish()
    }
}

impl ScopedClientToken {
    /// Construct a [`ScopedClientToken`] by hashing `raw_token` with SHA-256 and discarding the
    /// plaintext token immediately (`CS-54`).
    pub fn from_raw_token(
        name: impl Into<String>,
        raw_token: &SecretText,
        allowed_providers: ProviderScope,
        allowed_routes: RouteScope,
        quota: ClientQuota,
    ) -> Result<Self, AuthGatewayError> {
        let token_sha256 = sha256_token(raw_token.expose_secret());
        Self::build_validated(
            name.into(),
            token_sha256,
            ScopedTokenPolicy {
                allowed_providers,
                allowed_routes,
                allowed_models: ModelScope::All,
                quota,
                expires_at_unix_ms: None,
                revoked: false,
            },
        )
    }

    /// Construct a [`ScopedClientToken`] directly from a 64-character hex SHA-256 digest.
    pub fn from_sha256_hex(
        name: impl Into<String>,
        token_sha256_hex: &str,
        allowed_providers: ProviderScope,
        allowed_routes: RouteScope,
        allowed_models: ModelScope,
        quota: ClientQuota,
        expires_at_unix_ms: Option<u64>,
    ) -> Result<Self, AuthGatewayError> {
        let token_sha256 = parse_sha256_hex(token_sha256_hex)?;
        Self::build_validated(
            name.into(),
            token_sha256,
            ScopedTokenPolicy {
                allowed_providers,
                allowed_routes,
                allowed_models,
                quota,
                expires_at_unix_ms,
                revoked: false,
            },
        )
    }

    fn build_validated(
        name: String,
        token_sha256: [u8; 32],
        policy: ScopedTokenPolicy,
    ) -> Result<Self, AuthGatewayError> {
        validate_client_name(&name)?;
        for prov in policy.allowed_models.referenced_providers() {
            if !policy.allowed_providers.allows(&prov) {
                return Err(AuthGatewayError::InvalidArgument(format!(
                    "client `{name}` grants model for provider `{prov}`, which `allowed_providers` forbids"
                )));
            }
        }
        Ok(Self {
            name,
            token_sha256,
            allowed_providers: policy.allowed_providers,
            allowed_routes: policy.allowed_routes,
            allowed_models: policy.allowed_models,
            quota: policy.quota,
            expires_at_unix_ms: policy.expires_at_unix_ms,
            revoked: policy.revoked,
        })
    }

    /// Attach model-level grants (`provider/id` or `provider/*`), validating consistency with
    /// `allowed_providers`.
    pub fn with_allowed_models(mut self, models: ModelScope) -> Result<Self, AuthGatewayError> {
        for prov in models.referenced_providers() {
            if !self.allowed_providers.allows(&prov) {
                return Err(AuthGatewayError::InvalidArgument(format!(
                    "client `{}` grants model for provider `{prov}`, which `allowed_providers` forbids",
                    self.name
                )));
            }
        }
        self.allowed_models = models;
        Ok(self)
    }

    /// Set an explicit expiration timestamp in Unix epoch milliseconds.
    pub const fn with_expires_at_unix_ms(mut self, expires_at_unix_ms: u64) -> Self {
        self.expires_at_unix_ms = Some(expires_at_unix_ms);
        self
    }

    /// Mark this token revoked (fail-closed on verification).
    pub const fn with_revoked(mut self, revoked: bool) -> Self {
        self.revoked = revoked;
        self
    }

    /// Return the 32-byte SHA-256 digest of this client's bearer token.
    pub const fn token_sha256(&self) -> &[u8; 32] {
        &self.token_sha256
    }

    /// Verify a presented bearer token against this client's stored SHA-256 digest in constant
    /// time (`subtle::ConstantTimeEq`).
    pub fn verify_token(&self, presented_bearer: &str) -> bool {
        let presented_hash = sha256_token(presented_bearer);
        bool::from(presented_hash.ct_eq(&self.token_sha256))
    }

    /// Returns `true` when this token is neither revoked nor expired at `now_unix_ms`.
    pub const fn is_active_at(&self, now_unix_ms: u64) -> bool {
        if self.revoked {
            return false;
        }
        match self.expires_at_unix_ms {
            Some(expires) => now_unix_ms < expires,
            None => true,
        }
    }

    /// Returns `true` when `provider` is permitted.
    pub fn allows_provider(&self, provider: &str) -> bool {
        self.allowed_providers.allows(provider)
    }

    /// Returns `true` when `route` is permitted.
    pub fn allows_route(&self, route: GatewayRoute) -> bool {
        self.allowed_routes.allows(route)
    }

    /// Returns `true` when `(provider, model_id)` is permitted.
    pub fn allows_model(&self, provider: &str, model_id: &str) -> bool {
        self.allowed_providers.allows(provider) && self.allowed_models.allows(provider, model_id)
    }
}

struct ScopedTokenPolicy {
    allowed_providers: ProviderScope,
    allowed_routes: RouteScope,
    allowed_models: ModelScope,
    quota: ClientQuota,
    expires_at_unix_ms: Option<u64>,
    revoked: bool,
}

/// Authenticated caller identity resolved by [`GatewayClientRegistry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthenticatedClient {
    /// Unscoped gateway admin bearer (or loopback `--no-auth` local caller).
    GatewayAdmin,
    /// Scoped client admitted via a validated [`ScopedClientToken`].
    Scoped(Box<ScopedClientToken>),
}

impl AuthenticatedClient {
    /// Returns the operator name of a scoped client, or `None` for gateway admin.
    pub fn scoped_name(&self) -> Option<&str> {
        match self {
            Self::GatewayAdmin => None,
            Self::Scoped(token) => Some(token.name.as_str()),
        }
    }

    /// Returns `true` when this caller may call `(provider, model_id)`.
    pub fn allows_model(&self, provider: &str, model_id: &str) -> bool {
        match self {
            Self::GatewayAdmin => true,
            Self::Scoped(token) => token.allows_model(provider, model_id),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClientsFileEntryDto {
    #[serde(rename = "tokenSha256")]
    token_sha256: String,
    #[serde(default)]
    providers: Option<Vec<String>>,
    #[serde(default)]
    routes: Option<Vec<String>>,
    #[serde(default)]
    models: Option<Vec<String>>,
    #[serde(default)]
    quota: Option<ClientQuota>,
    #[serde(default)]
    expires_at_unix_ms: Option<u64>,
    #[serde(default)]
    revoked: bool,
}

/// Thread-safe registry of gateway admin token hashes and scoped client tokens with constant-time
/// authentication, fail-closed hot reload, and sliding-window quota accounting.
pub struct GatewayClientRegistry {
    gateway_token_hashes: Vec<[u8; 32]>,
    clients: RwLock<Vec<ScopedClientToken>>,
    quota_usage: Mutex<BTreeMap<String, ClientQuotaUsage>>,
    require_auth: AtomicBool,
}

impl fmt::Debug for GatewayClientRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let client_count = self.clients.read().map_or(0, |guard| guard.len());
        formatter
            .debug_struct("GatewayClientRegistry")
            .field("gateway_token_count", &self.gateway_token_hashes.len())
            .field("scoped_client_count", &client_count)
            .field("require_auth", &self.require_auth.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl GatewayClientRegistry {
    /// Create a new [`GatewayClientRegistry`] with optional gateway admin bearer tokens and
    /// initial scoped client tokens.
    ///
    /// Supplying `scoped_clients = Some(...)` (even empty!) enables mandatory bearer auth.
    pub fn new(
        gateway_tokens: &[SecretText],
        scoped_clients: Option<Vec<ScopedClientToken>>,
    ) -> Result<Self, AuthGatewayError> {
        let gateway_token_hashes = hash_bearer_tokens(gateway_tokens);
        let require_auth = !gateway_token_hashes.is_empty() || scoped_clients.is_some();
        let registry = Self {
            gateway_token_hashes,
            clients: RwLock::new(Vec::new()),
            quota_usage: Mutex::new(BTreeMap::new()),
            require_auth: AtomicBool::new(require_auth),
        };
        if let Some(list) = scoped_clients {
            registry.replace_clients(list)?;
        }
        Ok(registry)
    }

    /// Returns `true` when bearer authentication is required on inbound requests.
    pub fn requires_auth(&self) -> bool {
        self.require_auth.load(Ordering::Acquire)
    }

    /// Replace the active scoped client table atomically after validating uniqueness and verifying
    /// that no scoped client collides with a reserved gateway admin token digest.
    pub fn replace_clients(&self, clients: Vec<ScopedClientToken>) -> Result<(), AuthGatewayError> {
        if clients.len() > MAX_GATEWAY_CLIENTS {
            return Err(AuthGatewayError::InvalidArgument(format!(
                "scoped client count {} exceeds limit {MAX_GATEWAY_CLIENTS}",
                clients.len()
            )));
        }
        let mut names = BTreeSet::new();
        let mut digests = BTreeSet::new();
        for client in &clients {
            if !names.insert(client.name.clone()) {
                return Err(AuthGatewayError::InvalidArgument(format!(
                    "duplicate scoped client name `{}`",
                    client.name
                )));
            }
            if !digests.insert(*client.token_sha256()) {
                return Err(AuthGatewayError::InvalidArgument(format!(
                    "scoped client `{}` shares a duplicate tokenSha256 digest",
                    client.name
                )));
            }
            if self
                .gateway_token_hashes
                .iter()
                .any(|reserved| bool::from(reserved.ct_eq(client.token_sha256())))
            {
                return Err(AuthGatewayError::InvalidArgument(format!(
                    "scoped client `{}` must not reuse the gateway admin token digest",
                    client.name
                )));
            }
        }
        let mut guard = self.clients.write().unwrap_or_else(PoisonError::into_inner);
        *guard = clients;
        drop(guard);
        let mut usage_guard = self
            .quota_usage
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        usage_guard.retain(|name, _| names.contains(name));
        self.require_auth.store(true, Ordering::Release);
        Ok(())
    }

    /// Parse a `--clients` JSON document (mapping client name -> `{ tokenSha256, providers?,
    /// routes?, models?, quota?, expires_at_unix_ms?, revoked? }`) and replace the registry table.
    pub fn replace_clients_from_json(&self, raw_json: &str) -> Result<usize, AuthGatewayError> {
        let parsed = parse_clients_json(raw_json)?;
        let count = parsed.len();
        self.replace_clients(parsed)?;
        Ok(count)
    }

    /// Fail-closed hot reload of `--clients` JSON: if parsing or validation fails, immediately
    /// revokes every scoped client (`replace_clients(Vec::new())`) so a revoked token cannot remain
    /// active while the operator repairs the file (`CS-34`).
    pub fn reload_clients_fail_closed(&self, raw_json: &str) -> Result<usize, AuthGatewayError> {
        match self.replace_clients_from_json(raw_json) {
            Ok(count) => Ok(count),
            Err(err) => {
                let mut guard = self.clients.write().unwrap_or_else(PoisonError::into_inner);
                guard.clear();
                drop(guard);
                self.quota_usage
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clear();
                self.require_auth.store(true, Ordering::Release);
                Err(err)
            }
        }
    }

    /// Authenticate a presented bearer token in constant time across ALL gateway admin digests and
    /// ALL scoped client digests (`CS-54`).
    pub fn authenticate(
        &self,
        presented_bearer: Option<&str>,
        now_unix_ms: u64,
    ) -> Result<AuthenticatedClient, AuthGatewayError> {
        if !self.requires_auth() {
            return Ok(AuthenticatedClient::GatewayAdmin);
        }
        let Some(token) = presented_bearer else {
            return Err(AuthGatewayError::Unauthorized(
                "missing Authorization: Bearer token".to_owned(),
            ));
        };
        let presented_hash = sha256_token(token);

        // Scan every admin hash without early return to avoid timing side-channels.
        let mut admin_match = Choice::from(0u8);
        for expected in &self.gateway_token_hashes {
            admin_match |= presented_hash.ct_eq(expected);
        }
        if bool::from(admin_match) {
            return Ok(AuthenticatedClient::GatewayAdmin);
        }

        // Scan every scoped client hash in constant time without short-circuiting.
        let matched_client = {
            let guard = self.clients.read().unwrap_or_else(PoisonError::into_inner);
            let mut found: Option<ScopedClientToken> = None;
            for entry in guard.iter() {
                if bool::from(presented_hash.ct_eq(entry.token_sha256())) {
                    found = Some(entry.clone());
                }
            }
            found
        };

        let Some(client) = matched_client else {
            return Err(AuthGatewayError::Unauthorized(
                "invalid bearer token".to_owned(),
            ));
        };
        if !client.is_active_at(now_unix_ms) {
            return Err(AuthGatewayError::Unauthorized(format!(
                "scoped client token `{}` is expired or revoked",
                client.name
            )));
        }
        Ok(AuthenticatedClient::Scoped(Box::new(client)))
    }

    /// Authorize an authenticated caller for `(route, provider, model_id)` and charge its
    /// sliding-window request & token quota atomically using checked arithmetic (`CS-34`, `CS-36`).
    pub fn authorize_and_charge(
        &self,
        caller: &AuthenticatedClient,
        route: GatewayRoute,
        provider: Option<&str>,
        model_id: Option<&str>,
        tokens: u64,
        now_unix_ms: u64,
    ) -> Result<(), AuthGatewayError> {
        let AuthenticatedClient::Scoped(token) = caller else {
            return Ok(());
        };
        if !token.is_active_at(now_unix_ms) {
            return Err(AuthGatewayError::Unauthorized(format!(
                "scoped client `{}` is expired or revoked",
                token.name
            )));
        }
        if !token.allows_route(route) {
            return Err(AuthGatewayError::Forbidden(format!(
                "scoped client `{}` is not allowed on route `{}`",
                token.name,
                route.path()
            )));
        }
        if let Some(prov) = provider {
            if !token.allows_provider(prov) {
                return Err(AuthGatewayError::Forbidden(format!(
                    "scoped client `{}` is not allowed to access provider `{prov}`",
                    token.name
                )));
            }
            if let Some(model) = model_id {
                if !token.allows_model(prov, model) {
                    return Err(AuthGatewayError::Forbidden(format!(
                        "scoped client `{}` is not allowed to access model `{prov}/{model}`",
                        token.name
                    )));
                }
            }
        }

        // Charge sliding-window quota under lock.
        let mut usage_map = self
            .quota_usage
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let usage = usage_map
            .entry(token.name.clone())
            .or_insert(ClientQuotaUsage {
                window_started_unix_ms: now_unix_ms,
                requests_used: 0,
                tokens_used: 0,
            });
        if token.quota.window_ms == 0
            || now_unix_ms.saturating_sub(usage.window_started_unix_ms) >= token.quota.window_ms
        {
            usage.window_started_unix_ms = now_unix_ms;
            usage.requests_used = 0;
            usage.tokens_used = 0;
        }

        let next_requests =
            usage
                .requests_used
                .checked_add(1)
                .ok_or_else(|| AuthGatewayError::QuotaExceeded {
                    client: token.name.clone(),
                    limit: token.quota.max_requests.unwrap_or(u64::MAX),
                })?;
        if let Some(max_req) = token.quota.max_requests {
            if next_requests > max_req {
                return Err(AuthGatewayError::QuotaExceeded {
                    client: token.name.clone(),
                    limit: max_req,
                });
            }
        }

        let next_tokens = usage.tokens_used.checked_add(tokens).ok_or_else(|| {
            AuthGatewayError::QuotaExceeded {
                client: token.name.clone(),
                limit: token.quota.max_tokens.unwrap_or(u64::MAX),
            }
        })?;
        if let Some(max_tok) = token.quota.max_tokens {
            if next_tokens > max_tok || (route.is_inference() && usage.tokens_used >= max_tok) {
                return Err(AuthGatewayError::QuotaExceeded {
                    client: token.name.clone(),
                    limit: max_tok,
                });
            }
        }

        usage.requests_used = next_requests;
        usage.tokens_used = next_tokens;
        Ok(())
    }

    /// Reconcile a scoped client's sliding-window token quota after an upstream turn finishes,
    /// replacing the pre-dispatch `estimated_charged` placeholder with the actual upstream
    /// `input_tokens + output_tokens` consumed (`CS-34`, `CS-36`).
    pub fn record_actual_token_usage(
        &self,
        caller: &AuthenticatedClient,
        estimated_charged: u64,
        actual_tokens: u64,
        now_unix_ms: u64,
    ) {
        let AuthenticatedClient::Scoped(token) = caller else {
            return;
        };
        let mut usage_map = self
            .quota_usage
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let usage = usage_map
            .entry(token.name.clone())
            .or_insert(ClientQuotaUsage {
                window_started_unix_ms: now_unix_ms,
                requests_used: 0,
                tokens_used: 0,
            });
        if token.quota.window_ms == 0
            || now_unix_ms.saturating_sub(usage.window_started_unix_ms) >= token.quota.window_ms
        {
            usage.window_started_unix_ms = now_unix_ms;
            usage.requests_used = 0;
            usage.tokens_used = actual_tokens;
            return;
        }
        usage.tokens_used = usage
            .tokens_used
            .saturating_sub(estimated_charged)
            .saturating_add(actual_tokens);
    }

    /// Inspect current quota usage for a named client (zero secret material).
    pub fn quota_usage(&self, client_name: &str) -> Option<ClientQuotaUsage> {
        let guard = self
            .quota_usage
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.get(client_name).copied()
    }
}

/// Check whether `presented_bearer` was smuggled outside `Authorization` into the request URL
/// path/query (raw or percent-decoded) or passthrough/forwarded headers (`CS-54`).
pub fn has_misplaced_bearer(
    path_and_query: &str,
    headers: &HeaderMap,
    presented_bearer: &str,
) -> bool {
    if presented_bearer.is_empty() {
        return false;
    }
    if path_and_query.contains(presented_bearer) {
        return true;
    }
    let decoded = decode_percent_lenient(path_and_query);
    if decoded.contains(presented_bearer) {
        return true;
    }
    for (name, val) in headers {
        let lower = name.as_str().to_ascii_lowercase();
        if lower == "authorization" {
            continue;
        }
        let inspected = matches!(
            lower.as_str(),
            "anthropic-beta"
                | "anthropic-version"
                | "openai-organization"
                | "openai-project"
                | "openai-beta"
                | "x-forwarded-for"
                | "x-real-ip"
                | "forwarded"
                | "x-api-key"
        ) || lower.starts_with("x-stainless-")
            || lower.starts_with("x-oms-");
        if inspected
            && val
                .to_str()
                .is_ok_and(|text| text.contains(presented_bearer))
        {
            return true;
        }
    }
    false
}

fn decode_percent_lenient(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes.get(idx) == Some(&b'%') {
            if let (Some(hi), Some(lo)) = (
                bytes
                    .get(idx.saturating_add(1))
                    .and_then(|byte| hex_nibble(*byte)),
                bytes
                    .get(idx.saturating_add(2))
                    .and_then(|byte| hex_nibble(*byte)),
            ) {
                out.push((hi << 4) | lo);
                idx = idx.saturating_add(3);
                continue;
            }
        }
        if let Some(&byte) = bytes.get(idx) {
            out.push(byte);
        }
        idx = idx.saturating_add(1);
    }
    String::from_utf8_lossy(&out).into_owned()
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte.saturating_sub(b'0')),
        b'a'..=b'f' => Some(byte.saturating_sub(b'a').saturating_add(10)),
        b'A'..=b'F' => Some(byte.saturating_sub(b'A').saturating_add(10)),
        _ => None,
    }
}

fn parse_clients_json(raw_json: &str) -> Result<Vec<ScopedClientToken>, AuthGatewayError> {
    let map: BTreeMap<String, ClientsFileEntryDto> =
        serde_json::from_str(raw_json).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("invalid auth-gateway clients JSON: {err}"))
        })?;
    let mut out = Vec::with_capacity(map.len());
    for (name, entry) in map {
        let providers = match entry.providers {
            Some(list) => ProviderScope::AllowList(list.into_iter().collect()),
            None => ProviderScope::All,
        };
        let routes = match entry.routes {
            Some(list) => {
                let mut parsed_routes = BTreeSet::new();
                for raw_route in list {
                    parsed_routes.insert(GatewayRoute::parse(&raw_route)?);
                }
                RouteScope::AllowList(parsed_routes)
            }
            None => RouteScope::AllInference,
        };
        let models = match entry.models {
            Some(list) => ModelScope::parse_grants(&list)?,
            None => ModelScope::All,
        };
        let token = ScopedClientToken::from_sha256_hex(
            name,
            &entry.token_sha256,
            providers,
            routes,
            models,
            entry.quota.unwrap_or_default(),
            entry.expires_at_unix_ms,
        )?
        .with_revoked(entry.revoked);
        out.push(token);
    }
    Ok(out)
}

fn parse_sha256_hex(raw: &str) -> Result<[u8; 32], AuthGatewayError> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 {
        return Err(AuthGatewayError::InvalidArgument(
            "tokenSha256 must be exactly 64 hex characters".to_owned(),
        ));
    }
    let decoded = hex::decode(trimmed).map_err(|err| {
        AuthGatewayError::InvalidArgument(format!("invalid hex in tokenSha256: {err}"))
    })?;
    let mut out = [0u8; 32];
    if decoded.len() != 32 {
        return Err(AuthGatewayError::InvalidArgument(
            "tokenSha256 must decode to 32 bytes".to_owned(),
        ));
    }
    out.copy_from_slice(&decoded);
    Ok(out)
}

fn validate_client_name(name: &str) -> Result<(), AuthGatewayError> {
    if name.is_empty() || name.len() > 128 {
        return Err(AuthGatewayError::InvalidArgument(
            "scoped client name must be 1..=128 bytes".to_owned(),
        ));
    }
    if name
        .bytes()
        .any(|byte| byte == 0 || byte.is_ascii_control())
    {
        return Err(AuthGatewayError::InvalidArgument(
            "scoped client name must not contain control or NUL characters".to_owned(),
        ));
    }
    Ok(())
}
