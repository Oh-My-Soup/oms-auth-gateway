//! Wire-safe auth-broker snapshot projection, strict secret-leak validation, SSE snapshot delta
//! framing, and AES-256-GCM encrypted local snapshot caching (`RFC-0001 R19`, `CS-54`, `CS-55`).
//!
//! Wire snapshots structurally omit broker-private secret fields (`refresh_token`, `client_secret`,
//! `dpop_private_key`). OAuth entries always emit [`REMOTE_REFRESH_SENTINEL`] in place of a refresh
//! token, and inbound snapshot parsing fails closed if any forbidden secret key appears anywhere in
//! the JSON payload.

use std::{collections::BTreeMap, fmt, path::Path, sync::Arc};

use aes_gcm::{
    Aes256Gcm, Nonce,
    aead::{Aead as _, KeyInit as _, Payload},
};
use oms_platform_user::private;
use oms_sdk::Clock;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use zeroize::Zeroize as _;

use crate::{
    error::AuthGatewayError,
    secret::{SecretText, StoredSecretPayload},
    store_port::{CredentialBlockRecord, StoredBrokerCredential},
};

/// Sentinel emitted in the `refresh` field of OAuth wire snapshot entries so clients know the
/// broker retains refresh ownership without ever sending raw refresh tokens over the wire.
pub const REMOTE_REFRESH_SENTINEL: &str = "<broker-managed>";

/// Forbidden JSON keys that MUST NEVER appear anywhere in a broker wire snapshot or token endpoint
/// response (`RFC-0001 R19`, `CS-54`).
pub const FORBIDDEN_WIRE_SECRET_KEYS: &[&str] = &[
    "refresh_token",
    "refreshToken",
    "client_secret",
    "clientSecret",
    "kiroClientSecret",
    "kiro_client_secret",
    "dpop_private_key",
    "dpopPrivateKey",
    "dpopKey",
    "dpop_key",
];

/// Maximum permitted wire snapshot JSON size in bytes (4 MiB, `CS-37`).
pub const MAX_WIRE_SNAPSHOT_BYTES: usize = 4 * 1024 * 1024;

/// Maximum JSON nesting depth checked during wire validation (`CS-37`).
const MAX_WIRE_JSON_DEPTH: usize = 32;

const CACHE_MAGIC: [u8; 4] = *b"OMPS";
const CACHE_VERSION: u8 = 2;
const CACHE_NONCE_LEN: usize = 12;
const CACHE_HEADER_LEN: usize = 4 + 1 + CACHE_NONCE_LEN;

/// Broker background refresher schedule advertised in snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefresherScheduleSnapshot {
    /// Whether the broker background refresh loop is active.
    pub enabled: bool,
    /// Refresh sweep cadence in milliseconds.
    pub interval_ms: u64,
    /// Proactive refresh lead window before token expiry in milliseconds.
    pub skew_ms: u64,
    /// Milliseconds until the next scheduled sweep.
    pub next_sweep_in_ms: u64,
}

impl Default for RefresherScheduleSnapshot {
    fn default() -> Self {
        Self {
            enabled: false,
            interval_ms: 0,
            skew_ms: 0,
            next_sweep_in_ms: u64::MAX,
        }
    }
}

/// Wire-projected cooldown block entry (omits redundant `credential_id`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireBlockSnapshot {
    /// Provider key (e.g. `"openai-codex:oauth"`).
    pub provider_key: String,
    /// Block scope (e.g. `"shared"`, `"chat"`, `"spark"`).
    pub block_scope: String,
    /// Expiration timestamp in Unix epoch milliseconds.
    pub blocked_until_unix_ms: u64,
    /// Last update timestamp in Unix epoch milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at_unix_ms: Option<u64>,
}

/// Wire-safe API-key credential projection.
///
/// Redacts `key` in `Debug` and zeroizes memory on drop (`CS-54`).
#[derive(Clone, PartialEq, Eq)]
pub struct WireApiKeyCredential {
    /// Active API key secret (zeroized on drop, redacted in `Debug`).
    pub key: SecretText,
    /// Optional source tag (e.g. `"login"`).
    pub source: Option<String>,
}

impl fmt::Debug for WireApiKeyCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WireApiKeyCredential")
            .field("key", &"<redacted>")
            .field("source", &self.source)
            .finish()
    }
}

/// Wire-safe OAuth credential projection.
///
/// Structurally CANNOT carry `refresh_token`, `client_secret`, or `dpop_private_key`.
/// `refresh` is ALWAYS [`REMOTE_REFRESH_SENTINEL`], and `Debug` redacts `access`.
#[derive(Clone, PartialEq, Eq)]
pub struct WireOAuthCredential {
    /// Short-lived OAuth bearer access token (zeroized on drop, redacted in `Debug`).
    pub access: SecretText,
    /// Always [`REMOTE_REFRESH_SENTINEL`]; never a real refresh token.
    pub refresh: String,
    /// Access token expiry timestamp in Unix epoch milliseconds.
    pub expires_at_unix_ms: u64,
    /// Optional account email.
    pub email: Option<String>,
    /// Optional account ID.
    pub account_id: Option<String>,
    /// Optional organization ID.
    pub org_id: Option<String>,
    /// Optional organization name.
    pub org_name: Option<String>,
    /// Optional cloud project ID.
    pub project_id: Option<String>,
    /// Optional enterprise hostname/URL.
    pub enterprise_url: Option<String>,
    /// Optional provider-discovered inference endpoint.
    pub api_endpoint: Option<String>,
    /// Optional non-secret `DPoP` nonce.
    pub dpop_nonce: Option<String>,
}

impl fmt::Debug for WireOAuthCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WireOAuthCredential")
            .field("access", &"<redacted>")
            .field("refresh", &self.refresh)
            .field("expires_at_unix_ms", &self.expires_at_unix_ms)
            .field("email", &self.email)
            .field("account_id", &self.account_id)
            .field("org_id", &self.org_id)
            .finish_non_exhaustive()
    }
}

/// Wire-safe credential union emitted in [`BrokerWireSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireCredential {
    /// API-key credential projection.
    ApiKey(WireApiKeyCredential),
    /// OAuth credential projection (with `refresh == "<broker-managed>"`).
    OAuth(Box<WireOAuthCredential>),
}

/// Single credential row inside a [`BrokerWireSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokerWireSnapshotEntry {
    /// Stable broker credential identifier.
    pub id: u64,
    /// Provider identifier.
    pub provider: String,
    /// Wire-safe credential payload.
    pub credential: WireCredential,
    /// Optional stable account identity key.
    pub identity_key: Option<String>,
    /// Estimated milliseconds until next proactive OAuth rotation, when applicable.
    pub rotates_in_ms: Option<u64>,
    /// Active non-expired cooldown blocks in canonical sorted order.
    pub blocks: Vec<WireBlockSnapshot>,
}

/// Complete redacted snapshot served by `GET /v1/snapshot` and initial `GET /v1/snapshot/stream`
/// frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokerWireSnapshot {
    /// Monotonic broker store generation.
    pub generation: u64,
    /// Snapshot creation timestamp in Unix epoch milliseconds.
    pub generated_at_unix_ms: u64,
    /// Broker wall-clock timestamp in Unix epoch milliseconds.
    pub server_now_unix_ms: u64,
    /// Background refresher schedule metadata.
    pub refresher: RefresherScheduleSnapshot,
    /// Redacted active credential entries.
    pub credentials: Vec<BrokerWireSnapshotEntry>,
}

/// SSE event emitted by `GET /v1/snapshot/stream`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotStreamEvent {
    /// Initial full snapshot frame (`event: snapshot`).
    Snapshot(BrokerWireSnapshot),
    /// Single added or refreshed credential delta (`event: entry`).
    Entry {
        /// Store generation.
        generation: u64,
        /// Server timestamp in Unix epoch milliseconds.
        server_now_unix_ms: u64,
        /// Refresher schedule metadata.
        refresher: RefresherScheduleSnapshot,
        /// Updated wire entry.
        entry: Box<BrokerWireSnapshotEntry>,
    },
    /// Single removed or disabled credential delta (`event: removed`).
    Removed {
        /// Store generation.
        generation: u64,
        /// Server timestamp in Unix epoch milliseconds.
        server_now_unix_ms: u64,
        /// Refresher schedule metadata.
        refresher: RefresherScheduleSnapshot,
        /// Removed credential identifier.
        id: u64,
    },
}

// Private serde transport DTOs keep raw `Serialize` off public secret types while letting the
// controlled wire encoder/decoder enforce strict schema & forbidden-key checks.
#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireCredentialDto {
    ApiKey {
        key: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
    },
    Oauth {
        access: String,
        refresh: String,
        expires: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        email: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        account_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        org_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        org_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        project_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enterprise_url: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_endpoint: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dpop_nonce: Option<String>,
    },
}

#[derive(Serialize, Deserialize)]
struct WireEntryDto {
    id: u64,
    provider: String,
    credential: WireCredentialDto,
    identity_key: Option<String>,
    rotates_in_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    blocks: Vec<WireBlockSnapshot>,
}

#[derive(Serialize, Deserialize)]
struct WireSnapshotDto {
    generation: u64,
    generated_at_unix_ms: u64,
    server_now_unix_ms: u64,
    refresher: RefresherScheduleSnapshot,
    credentials: Vec<WireEntryDto>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum WireStreamEventDto {
    Snapshot {
        generation: u64,
        generated_at_unix_ms: u64,
        server_now_unix_ms: u64,
        refresher: RefresherScheduleSnapshot,
        credentials: Vec<WireEntryDto>,
    },
    Entry {
        generation: u64,
        server_now_unix_ms: u64,
        refresher: RefresherScheduleSnapshot,
        entry: Box<WireEntryDto>,
    },
    Removed {
        generation: u64,
        server_now_unix_ms: u64,
        refresher: RefresherScheduleSnapshot,
        id: u64,
    },
}

impl BrokerWireSnapshotEntry {
    /// Project a broker-stored credential into a wire-safe snapshot entry, stripping all
    /// broker-private fields (`refresh_token`, `client_secret`, `dpop_private_key`).
    pub fn from_stored(
        stored: &StoredBrokerCredential,
        blocks: Vec<WireBlockSnapshot>,
        rotates_in_ms: Option<u64>,
    ) -> Self {
        let credential = match &stored.secret {
            StoredSecretPayload::ApiKey(api_key) => WireCredential::ApiKey(WireApiKeyCredential {
                key: api_key.api_key.clone(),
                source: api_key.source.clone(),
            }),
            StoredSecretPayload::OAuth(oauth) => {
                WireCredential::OAuth(Box::new(WireOAuthCredential {
                    access: oauth.access_token.clone(),
                    refresh: REMOTE_REFRESH_SENTINEL.to_owned(),
                    expires_at_unix_ms: oauth.expires_at_unix_ms,
                    email: oauth.email.clone(),
                    account_id: oauth.account_id.clone(),
                    org_id: oauth.org_id.clone(),
                    org_name: oauth.org_name.clone(),
                    project_id: oauth.project_id.clone(),
                    enterprise_url: oauth.enterprise_url.clone(),
                    api_endpoint: oauth.api_endpoint.clone(),
                    dpop_nonce: oauth.dpop_nonce.clone(),
                }))
            }
        };
        Self {
            id: stored.id,
            provider: stored.provider.clone(),
            credential,
            identity_key: stored.identity_key.clone(),
            rotates_in_ms,
            blocks,
        }
    }

    fn to_dto(&self) -> WireEntryDto {
        let credential = match &self.credential {
            WireCredential::ApiKey(api_key) => WireCredentialDto::ApiKey {
                key: api_key.key.expose_secret().to_owned(),
                source: api_key.source.clone(),
            },
            WireCredential::OAuth(oauth) => WireCredentialDto::Oauth {
                access: oauth.access.expose_secret().to_owned(),
                refresh: REMOTE_REFRESH_SENTINEL.to_owned(),
                expires: oauth.expires_at_unix_ms,
                email: oauth.email.clone(),
                account_id: oauth.account_id.clone(),
                org_id: oauth.org_id.clone(),
                org_name: oauth.org_name.clone(),
                project_id: oauth.project_id.clone(),
                enterprise_url: oauth.enterprise_url.clone(),
                api_endpoint: oauth.api_endpoint.clone(),
                dpop_nonce: oauth.dpop_nonce.clone(),
            },
        };
        WireEntryDto {
            id: self.id,
            provider: self.provider.clone(),
            credential,
            identity_key: self.identity_key.clone(),
            rotates_in_ms: self.rotates_in_ms,
            blocks: self.blocks.clone(),
        }
    }

    fn try_from_dto(dto: WireEntryDto) -> Result<Self, AuthGatewayError> {
        if dto.provider.is_empty() {
            return Err(AuthGatewayError::InvalidArgument(
                "wire snapshot entry has empty provider".to_owned(),
            ));
        }
        let credential = match dto.credential {
            WireCredentialDto::ApiKey { mut key, source } => {
                let secret_key = SecretText::new(key.clone())?;
                key.zeroize();
                WireCredential::ApiKey(WireApiKeyCredential {
                    key: secret_key,
                    source,
                })
            }
            WireCredentialDto::Oauth {
                mut access,
                refresh,
                expires,
                email,
                account_id,
                org_id,
                org_name,
                project_id,
                enterprise_url,
                api_endpoint,
                dpop_nonce,
            } => {
                if refresh != REMOTE_REFRESH_SENTINEL {
                    access.zeroize();
                    return Err(AuthGatewayError::InvalidArgument(format!(
                        "wire snapshot OAuth credential must carry sentinel `{REMOTE_REFRESH_SENTINEL}`, refusing leaked refresh material"
                    )));
                }
                let secret_access = SecretText::new(access.clone())?;
                access.zeroize();
                WireCredential::OAuth(Box::new(WireOAuthCredential {
                    access: secret_access,
                    refresh,
                    expires_at_unix_ms: expires,
                    email,
                    account_id,
                    org_id,
                    org_name,
                    project_id,
                    enterprise_url,
                    api_endpoint,
                    dpop_nonce,
                }))
            }
        };
        Ok(Self {
            id: dto.id,
            provider: dto.provider,
            credential,
            identity_key: dto.identity_key,
            rotates_in_ms: dto.rotates_in_ms,
            blocks: dto.blocks,
        })
    }

    /// Encode this single entry to validated JSON bytes.
    pub fn to_wire_json_value(&self) -> Result<serde_json::Value, AuthGatewayError> {
        let value = serde_json::to_value(self.to_dto()).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to serialize wire entry: {err}"))
        })?;
        validate_no_forbidden_secret_keys(&value)?;
        Ok(value)
    }

    /// Parse a single wire entry from a JSON value after enforcing forbidden-key rejection.
    pub fn from_wire_json_value(value: &serde_json::Value) -> Result<Self, AuthGatewayError> {
        validate_no_forbidden_secret_keys(value)?;
        let dto: WireEntryDto = serde_json::from_value(value.clone()).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("invalid wire entry JSON: {err}"))
        })?;
        Self::try_from_dto(dto)
    }
}

impl BrokerWireSnapshot {
    /// Construct a redacted wire snapshot from broker-stored credentials and blocks.
    pub fn from_stored(
        generation: u64,
        server_now_unix_ms: u64,
        refresher: RefresherScheduleSnapshot,
        credentials: &[StoredBrokerCredential],
        blocks: &[CredentialBlockRecord],
    ) -> Self {
        let mut blocks_by_id: BTreeMap<u64, Vec<WireBlockSnapshot>> = BTreeMap::new();
        for block in blocks {
            if block.blocked_until_unix_ms <= server_now_unix_ms {
                continue;
            }
            blocks_by_id
                .entry(block.credential_id)
                .or_default()
                .push(WireBlockSnapshot {
                    provider_key: block.provider_key.clone(),
                    block_scope: block.block_scope.clone(),
                    blocked_until_unix_ms: block.blocked_until_unix_ms,
                    updated_at_unix_ms: block.updated_at_unix_ms,
                });
        }
        for group in blocks_by_id.values_mut() {
            group.sort_by(|left, right| {
                left.provider_key
                    .cmp(&right.provider_key)
                    .then_with(|| left.block_scope.cmp(&right.block_scope))
                    .then_with(|| left.blocked_until_unix_ms.cmp(&right.blocked_until_unix_ms))
                    .then_with(|| left.updated_at_unix_ms.cmp(&right.updated_at_unix_ms))
            });
        }

        let projected = credentials
            .iter()
            .map(|cred| {
                let rotates_in_ms = compute_rotates_in_ms(cred, &refresher, server_now_unix_ms);
                let cred_blocks = blocks_by_id.remove(&cred.id).unwrap_or_default();
                BrokerWireSnapshotEntry::from_stored(cred, cred_blocks, rotates_in_ms)
            })
            .collect();

        Self {
            generation,
            generated_at_unix_ms: server_now_unix_ms,
            server_now_unix_ms,
            refresher,
            credentials: projected,
        }
    }

    /// Encode this snapshot as wire JSON bytes after asserting zero forbidden secret keys exist.
    pub fn to_wire_json_bytes(&self) -> Result<Vec<u8>, AuthGatewayError> {
        let dto = WireSnapshotDto {
            generation: self.generation,
            generated_at_unix_ms: self.generated_at_unix_ms,
            server_now_unix_ms: self.server_now_unix_ms,
            refresher: self.refresher.clone(),
            credentials: self
                .credentials
                .iter()
                .map(BrokerWireSnapshotEntry::to_dto)
                .collect(),
        };
        let value = serde_json::to_value(&dto).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to serialize wire snapshot: {err}"))
        })?;
        validate_no_forbidden_secret_keys(&value)?;
        let bytes = serde_json::to_vec(&value).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to encode wire snapshot JSON: {err}"))
        })?;
        if bytes.len() > MAX_WIRE_SNAPSHOT_BYTES {
            return Err(AuthGatewayError::PayloadTooLarge {
                limit_bytes: MAX_WIRE_SNAPSHOT_BYTES,
            });
        }
        Ok(bytes)
    }

    /// Decode and validate a [`BrokerWireSnapshot`] from JSON bytes, rejecting oversized payloads,
    /// forbidden secret keys (`refresh_token`, `client_secret`, `dpop_private_key`), and non-sentinel
    /// OAuth refresh values.
    pub fn from_wire_json_bytes(bytes: &[u8]) -> Result<Self, AuthGatewayError> {
        if bytes.len() > MAX_WIRE_SNAPSHOT_BYTES {
            return Err(AuthGatewayError::PayloadTooLarge {
                limit_bytes: MAX_WIRE_SNAPSHOT_BYTES,
            });
        }
        let value: serde_json::Value = serde_json::from_slice(bytes).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("invalid wire snapshot JSON: {err}"))
        })?;
        validate_no_forbidden_secret_keys(&value)?;
        let dto: WireSnapshotDto = serde_json::from_value(value).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("wire snapshot schema mismatch: {err}"))
        })?;
        let mut entries = Vec::with_capacity(dto.credentials.len());
        for entry_dto in dto.credentials {
            entries.push(BrokerWireSnapshotEntry::try_from_dto(entry_dto)?);
        }
        Ok(Self {
            generation: dto.generation,
            generated_at_unix_ms: dto.generated_at_unix_ms,
            server_now_unix_ms: dto.server_now_unix_ms,
            refresher: dto.refresher,
            credentials: entries,
        })
    }
}

impl SnapshotStreamEvent {
    /// SSE `event:` header name for this stream event.
    pub const fn event_name(&self) -> &'static str {
        match self {
            Self::Snapshot(_) => "snapshot",
            Self::Entry { .. } => "entry",
            Self::Removed { .. } => "removed",
        }
    }

    /// Encode this event as a complete SSE frame (`event: <kind>\ndata: <json>\n\n`).
    pub fn to_sse_frame(&self) -> Result<String, AuthGatewayError> {
        let dto = match self {
            Self::Snapshot(snapshot) => WireStreamEventDto::Snapshot {
                generation: snapshot.generation,
                generated_at_unix_ms: snapshot.generated_at_unix_ms,
                server_now_unix_ms: snapshot.server_now_unix_ms,
                refresher: snapshot.refresher.clone(),
                credentials: snapshot
                    .credentials
                    .iter()
                    .map(BrokerWireSnapshotEntry::to_dto)
                    .collect(),
            },
            Self::Entry {
                generation,
                server_now_unix_ms,
                refresher,
                entry,
            } => WireStreamEventDto::Entry {
                generation: *generation,
                server_now_unix_ms: *server_now_unix_ms,
                refresher: refresher.clone(),
                entry: Box::new(entry.to_dto()),
            },
            Self::Removed {
                generation,
                server_now_unix_ms,
                refresher,
                id,
            } => WireStreamEventDto::Removed {
                generation: *generation,
                server_now_unix_ms: *server_now_unix_ms,
                refresher: refresher.clone(),
                id: *id,
            },
        };
        let value = serde_json::to_value(&dto).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to serialize stream event: {err}"))
        })?;
        validate_no_forbidden_secret_keys(&value)?;
        let json = serde_json::to_string(&value).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to encode stream event JSON: {err}"))
        })?;
        Ok(format!("event: {}\ndata: {json}\n\n", self.event_name()))
    }

    /// Parse and validate one SSE `data:` payload into a [`SnapshotStreamEvent`].
    pub fn from_json_str(raw: &str) -> Result<Self, AuthGatewayError> {
        if raw.len() > MAX_WIRE_SNAPSHOT_BYTES {
            return Err(AuthGatewayError::PayloadTooLarge {
                limit_bytes: MAX_WIRE_SNAPSHOT_BYTES,
            });
        }
        let value: serde_json::Value = serde_json::from_str(raw).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("invalid snapshot stream JSON: {err}"))
        })?;
        validate_no_forbidden_secret_keys(&value)?;
        let dto: WireStreamEventDto = serde_json::from_value(value).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!(
                "snapshot stream event schema mismatch: {err}"
            ))
        })?;
        match dto {
            WireStreamEventDto::Snapshot {
                generation,
                generated_at_unix_ms,
                server_now_unix_ms,
                refresher,
                credentials,
            } => {
                let mut entries = Vec::with_capacity(credentials.len());
                for item in credentials {
                    entries.push(BrokerWireSnapshotEntry::try_from_dto(item)?);
                }
                Ok(Self::Snapshot(BrokerWireSnapshot {
                    generation,
                    generated_at_unix_ms,
                    server_now_unix_ms,
                    refresher,
                    credentials: entries,
                }))
            }
            WireStreamEventDto::Entry {
                generation,
                server_now_unix_ms,
                refresher,
                entry,
            } => Ok(Self::Entry {
                generation,
                server_now_unix_ms,
                refresher,
                entry: Box::new(BrokerWireSnapshotEntry::try_from_dto(*entry)?),
            }),
            WireStreamEventDto::Removed {
                generation,
                server_now_unix_ms,
                refresher,
                id,
            } => Ok(Self::Removed {
                generation,
                server_now_unix_ms,
                refresher,
                id,
            }),
        }
    }
}

/// Recursively inspect a wire JSON value and reject any forbidden broker-private secret key
/// (`refresh_token`, `client_secret`, `dpop_private_key`, etc.) or non-sentinel OAuth `refresh`.
pub fn validate_no_forbidden_secret_keys(
    value: &serde_json::Value,
) -> Result<(), AuthGatewayError> {
    validate_json_depth(value, 0)
}

fn validate_json_depth(value: &serde_json::Value, depth: usize) -> Result<(), AuthGatewayError> {
    if depth > MAX_WIRE_JSON_DEPTH {
        return Err(AuthGatewayError::InvalidArgument(format!(
            "wire JSON exceeds maximum nesting depth of {MAX_WIRE_JSON_DEPTH}"
        )));
    }
    match value {
        serde_json::Value::Object(map) => {
            let is_oauth = map
                .get("type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|kind| kind.eq_ignore_ascii_case("oauth"));
            for (key, nested) in map {
                if FORBIDDEN_WIRE_SECRET_KEYS
                    .iter()
                    .any(|forbidden| key.eq_ignore_ascii_case(forbidden))
                {
                    return Err(AuthGatewayError::InvalidArgument(format!(
                        "forbidden broker-private field `{key}` must never appear on wire"
                    )));
                }
                if is_oauth && key == "refresh" {
                    let valid_sentinel = nested
                        .as_str()
                        .is_some_and(|val| val == REMOTE_REFRESH_SENTINEL);
                    if !valid_sentinel {
                        return Err(AuthGatewayError::InvalidArgument(
                            "wire OAuth object carries non-sentinel `refresh` field".to_owned(),
                        ));
                    }
                }
                validate_json_depth(nested, depth.saturating_add(1))?;
            }
            Ok(())
        }
        serde_json::Value::Array(items) => {
            for item in items {
                validate_json_depth(item, depth.saturating_add(1))?;
            }
            Ok(())
        }
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::String(_) => Ok(()),
    }
}

fn compute_rotates_in_ms(
    cred: &StoredBrokerCredential,
    schedule: &RefresherScheduleSnapshot,
    server_now_unix_ms: u64,
) -> Option<u64> {
    if !schedule.enabled || schedule.interval_ms == 0 {
        return None;
    }
    let StoredSecretPayload::OAuth(oauth) = &cred.secret else {
        return None;
    };
    let due_at = oauth.expires_at_unix_ms.saturating_sub(schedule.skew_ms);
    let next_sweep_at = server_now_unix_ms.saturating_add(schedule.next_sweep_in_ms);
    let eligible_at = server_now_unix_ms.max(due_at);
    if due_at <= server_now_unix_ms && schedule.next_sweep_in_ms == 0 {
        return Some(0);
    }
    if next_sweep_at >= eligible_at {
        return Some(next_sweep_at.saturating_sub(server_now_unix_ms));
    }
    let delta = eligible_at.saturating_sub(next_sweep_at);
    let remainder = delta.checked_rem(schedule.interval_ms)?;
    let steps = delta
        .checked_div(schedule.interval_ms)?
        .saturating_add(u64::from(remainder > 0));
    let rotates_at = next_sweep_at.saturating_add(steps.saturating_mul(schedule.interval_ms));
    Some(rotates_at.saturating_sub(server_now_unix_ms))
}

/// AES-256-GCM encrypted local snapshot cache with broker-URL associated data (`CS-49`, `CS-54`).
pub struct EncryptedSnapshotCache {
    clock: Arc<dyn Clock>,
}

impl fmt::Debug for EncryptedSnapshotCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("EncryptedSnapshotCache").finish()
    }
}

impl EncryptedSnapshotCache {
    /// Construct a new [`EncryptedSnapshotCache`] using `clock`.
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self { clock }
    }

    /// Encrypt and atomically persist `snapshot` to `path` using `oms_platform_user::private::replace_file`.
    pub fn write(
        &self,
        path: &Path,
        broker_url: &str,
        bearer_token: &SecretText,
        snapshot: &BrokerWireSnapshot,
    ) -> Result<(), AuthGatewayError> {
        let mut plaintext = snapshot.to_wire_json_bytes()?;
        let mut key_bytes = derive_cache_key(bearer_token);
        let cipher = Aes256Gcm::new_from_slice(&key_bytes).map_err(|err| {
            key_bytes.zeroize();
            plaintext.zeroize();
            AuthGatewayError::Store(format!("failed to initialize snapshot cache cipher: {err}"))
        })?;
        key_bytes.zeroize();

        let mut nonce_bytes = [0u8; CACHE_NONCE_LEN];
        getrandom::fill(&mut nonce_bytes).map_err(|err| {
            plaintext.zeroize();
            AuthGatewayError::Store(format!("failed to generate snapshot cache nonce: {err}"))
        })?;
        let aad = cache_aad(broker_url);
        let ciphertext = cipher
            .encrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: &plaintext,
                    aad: &aad,
                },
            )
            .map_err(|err| {
                plaintext.zeroize();
                AuthGatewayError::Store(format!("failed to encrypt snapshot cache: {err}"))
            })?;
        plaintext.zeroize();

        let mut sealed = Vec::with_capacity(CACHE_HEADER_LEN.saturating_add(ciphertext.len()));
        sealed.extend_from_slice(&CACHE_MAGIC);
        sealed.push(CACHE_VERSION);
        sealed.extend_from_slice(&nonce_bytes);
        sealed.extend_from_slice(&ciphertext);

        if let Some(parent) = path.parent() {
            private::create_dir_all(parent).map_err(|err| {
                AuthGatewayError::Io(format!("failed to create snapshot cache directory: {err}"))
            })?;
        }
        private::replace_file(path, &sealed).map_err(|err| {
            AuthGatewayError::Io(format!("failed to write snapshot cache file: {err}"))
        })?;
        Ok(())
    }

    /// Decrypt and validate a cached snapshot if it exists, authenticates against `broker_url` and
    /// `bearer_token`, and has not exceeded `ttl_ms`.
    pub fn read(
        &self,
        path: &Path,
        broker_url: &str,
        bearer_token: &SecretText,
        ttl_ms: u64,
    ) -> Result<Option<BrokerWireSnapshot>, AuthGatewayError> {
        if ttl_ms == 0 {
            return Ok(None);
        }
        let data = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(AuthGatewayError::Io(format!(
                    "failed to read snapshot cache file: {err}"
                )));
            }
        };
        if data.len() <= CACHE_HEADER_LEN
            || data.len() > MAX_WIRE_SNAPSHOT_BYTES.saturating_add(128)
        {
            return Ok(None);
        }
        let Some((header, ciphertext)) = data.split_at_checked(CACHE_HEADER_LEN) else {
            return Ok(None);
        };
        let magic_ok = header.get(0..4) == Some(CACHE_MAGIC.as_slice());
        let version_ok = header.get(4) == Some(&CACHE_VERSION);
        let Some(nonce_slice) = header.get(5..CACHE_HEADER_LEN) else {
            return Ok(None);
        };
        if !magic_ok || !version_ok {
            return Ok(None);
        }

        let mut key_bytes = derive_cache_key(bearer_token);
        let cipher = Aes256Gcm::new_from_slice(&key_bytes).map_err(|err| {
            key_bytes.zeroize();
            AuthGatewayError::Store(format!("failed to initialize snapshot cache cipher: {err}"))
        })?;
        key_bytes.zeroize();

        let aad = cache_aad(broker_url);
        let Ok(mut plaintext) = cipher.decrypt(
            Nonce::from_slice(nonce_slice),
            Payload {
                msg: ciphertext,
                aad: &aad,
            },
        ) else {
            return Ok(None);
        };
        let parsed = BrokerWireSnapshot::from_wire_json_bytes(&plaintext);
        plaintext.zeroize();
        let Ok(mut snapshot) = parsed else {
            return Ok(None);
        };

        let now_ms = self.clock.now_unix_ms();
        let age_ms = now_ms.saturating_sub(snapshot.generated_at_unix_ms);
        if age_ms > ttl_ms {
            return Ok(None);
        }
        if age_ms > 0 {
            for entry in &mut snapshot.credentials {
                if let Some(rotates_in_ms) = entry.rotates_in_ms {
                    entry.rotates_in_ms = Some(rotates_in_ms.saturating_sub(age_ms));
                }
            }
        }
        Ok(Some(snapshot))
    }
}

fn derive_cache_key(bearer_token: &SecretText) -> [u8; 32] {
    let digest = Sha256::digest(bearer_token.expose_secret().as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn cache_aad(broker_url: &str) -> Vec<u8> {
    let mut aad = Vec::with_capacity(5usize.saturating_add(broker_url.len()));
    aad.extend_from_slice(&CACHE_MAGIC);
    aad.push(CACHE_VERSION);
    aad.extend_from_slice(broker_url.as_bytes());
    aad
}
