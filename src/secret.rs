//! Zeroizing, debug-redacted secret types and broker credential payloads (`RFC-0001 R19`,
//! `CS-54`, `CS-56`).
//!
//! Every secret container in this module:
//! - Redacts its [`fmt::Debug`] and [`fmt::Display`] representations to `"<redacted>"`.
//! - Zeroizes owned heap bytes on [`Drop`] via [`zeroize::Zeroize`].
//! - Compares secret material in constant time via [`subtle::ConstantTimeEq`].
//! - Deliberately omits public [`serde::Serialize`] so raw secrets cannot accidentally leak into
//!   wire snapshots, telemetry, or logs.

use std::{collections::BTreeMap, fmt};

use subtle::ConstantTimeEq as _;
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::error::AuthGatewayError;

/// Maximum UTF-8 byte length permitted for a single secret value (`CS-37`).
pub const MAX_SECRET_BYTES: usize = 32 * 1024;

/// Maximum byte length permitted for a non-secret metadata string (`CS-37`).
pub const MAX_METADATA_BYTES: usize = 256;

/// Maximum number of OAuth scopes attached to a credential (`CS-37`).
pub const MAX_OAUTH_SCOPES: usize = 64;

/// Heap-allocated UTF-8 secret string with redacted `Debug`/`Display`, constant-time equality,
/// and automatic zeroization on drop.
#[derive(Clone)]
pub struct SecretText {
    inner: String,
}

impl SecretText {
    /// Validate and wrap `value` as a [`SecretText`].
    ///
    /// Rejects empty values, embedded NUL bytes, and values exceeding [`MAX_SECRET_BYTES`].
    pub fn new(value: impl Into<String>) -> Result<Self, AuthGatewayError> {
        let mut inner = value.into();
        if inner.is_empty() {
            return Err(AuthGatewayError::InvalidArgument(
                "secret value must not be empty".to_owned(),
            ));
        }
        if inner.len() > MAX_SECRET_BYTES {
            inner.zeroize();
            return Err(AuthGatewayError::InvalidArgument(format!(
                "secret value exceeds maximum length of {MAX_SECRET_BYTES} bytes"
            )));
        }
        if inner.bytes().any(|byte| byte == 0) {
            inner.zeroize();
            return Err(AuthGatewayError::InvalidArgument(
                "secret value must not contain NUL bytes".to_owned(),
            ));
        }
        Ok(Self { inner })
    }

    /// Explicitly borrow the underlying secret string slice.
    pub fn expose_secret(&self) -> &str {
        &self.inner
    }

    /// Byte length of the wrapped secret.
    pub const fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if empty (never true for validated instances).
    pub const fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

impl fmt::Debug for SecretText {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted>")
    }
}

impl fmt::Display for SecretText {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted>")
    }
}

impl PartialEq for SecretText {
    fn eq(&self, other: &Self) -> bool {
        bool::from(self.inner.as_bytes().ct_eq(other.inner.as_bytes()))
    }
}

impl Eq for SecretText {}

impl Zeroize for SecretText {
    fn zeroize(&mut self) {
        self.inner.zeroize();
    }
}

impl Drop for SecretText {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl ZeroizeOnDrop for SecretText {}

/// Heap-allocated byte buffer that zeroizes on drop and prints `"<redacted>"` in `Debug`.
#[derive(Clone)]
pub struct SecretBytes {
    inner: Vec<u8>,
}

impl SecretBytes {
    /// Wrap `bytes` in a zeroizing secret container.
    pub const fn new(bytes: Vec<u8>) -> Self {
        Self { inner: bytes }
    }

    /// Borrow the underlying secret bytes.
    pub fn as_slice(&self) -> &[u8] {
        &self.inner
    }

    /// Byte length of the secret buffer.
    pub const fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when empty.
    pub const fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

impl fmt::Debug for SecretBytes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted>")
    }
}

impl PartialEq for SecretBytes {
    fn eq(&self, other: &Self) -> bool {
        bool::from(self.inner.as_slice().ct_eq(other.inner.as_slice()))
    }
}

impl Eq for SecretBytes {}

impl Zeroize for SecretBytes {
    fn zeroize(&mut self) {
        self.inner.zeroize();
    }
}

impl Drop for SecretBytes {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl ZeroizeOnDrop for SecretBytes {}

/// Broker-held API-key credential secret (never directly serialized onto wire snapshots without
/// explicit projection).
#[derive(Clone, PartialEq, Eq)]
pub struct StoredApiKeySecret {
    /// API key secret material.
    pub api_key: SecretText,
    /// Optional non-secret source tag (e.g. `"login"`).
    pub source: Option<String>,
    /// Optional operator label.
    pub label: Option<String>,
}

impl StoredApiKeySecret {
    /// Construct a new API-key credential payload.
    pub const fn new(api_key: SecretText) -> Self {
        Self {
            api_key,
            source: None,
            label: None,
        }
    }

    /// Attach a non-secret source label.
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Validate metadata fields fail-closed.
    pub fn validate(&self) -> Result<(), AuthGatewayError> {
        validate_optional_metadata("source", self.source.as_deref())?;
        validate_optional_metadata("label", self.label.as_deref())?;
        Ok(())
    }
}

impl fmt::Debug for StoredApiKeySecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted>")
    }
}

impl Drop for StoredApiKeySecret {
    fn drop(&mut self) {
        self.api_key.zeroize();
    }
}

impl ZeroizeOnDrop for StoredApiKeySecret {}

/// Broker-held OAuth 2.0 credential secret.
///
/// `refresh_token`, `client_secret`, and `dpop_private_key` are strictly broker-private and are
/// NEVER emitted on wire snapshots or token endpoints (`RFC-0001 R19`, `CS-54`).
#[derive(Clone, PartialEq, Eq)]
pub struct StoredOAuthSecret {
    /// Short-lived OAuth bearer access token.
    pub access_token: SecretText,
    /// Broker-private OAuth refresh token (NEVER exposed on wire snapshots).
    pub refresh_token: Option<SecretText>,
    /// Broker-private OAuth client secret (NEVER exposed on wire snapshots).
    pub client_secret: Option<SecretText>,
    /// Broker-private `DPoP` JWK/PEM private key material (NEVER exposed on wire snapshots).
    pub dpop_private_key: Option<SecretText>,
    /// Access token expiry timestamp in Unix epoch milliseconds.
    pub expires_at_unix_ms: u64,
    /// Optional refresh token expiry timestamp in Unix epoch milliseconds.
    pub refresh_expires_at_unix_ms: Option<u64>,
    /// Optional OAuth token refresh endpoint URL.
    pub token_url: Option<String>,
    /// Optional OAuth client identifier.
    pub client_id: Option<String>,
    /// Granted OAuth scopes.
    pub scopes: Vec<String>,
    /// Normalized account email, when known.
    pub email: Option<String>,
    /// Provider-assigned stable account identifier, when known.
    pub account_id: Option<String>,
    /// Organization identifier, when known.
    pub org_id: Option<String>,
    /// Organization display name, when known.
    pub org_name: Option<String>,
    /// Cloud project identifier, when known.
    pub project_id: Option<String>,
    /// Optional enterprise hostname/URL.
    pub enterprise_url: Option<String>,
    /// Optional provider-discovered inference endpoint URL.
    pub api_endpoint: Option<String>,
    /// Optional non-secret `DPoP` nonce value.
    pub dpop_nonce: Option<String>,
    /// Optional non-secret extension attributes preserved for provider routing.
    pub extra_metadata: BTreeMap<String, String>,
}

impl StoredOAuthSecret {
    /// Construct a minimal OAuth secret payload with access token and expiry.
    pub const fn new(access_token: SecretText, expires_at_unix_ms: u64) -> Self {
        Self {
            access_token,
            refresh_token: None,
            client_secret: None,
            dpop_private_key: None,
            expires_at_unix_ms,
            refresh_expires_at_unix_ms: None,
            token_url: None,
            client_id: None,
            scopes: Vec::new(),
            email: None,
            account_id: None,
            org_id: None,
            org_name: None,
            project_id: None,
            enterprise_url: None,
            api_endpoint: None,
            dpop_nonce: None,
            extra_metadata: BTreeMap::new(),
        }
    }

    /// Attach a broker-private refresh token.
    pub fn with_refresh_token(mut self, refresh_token: SecretText) -> Self {
        self.refresh_token = Some(refresh_token);
        self
    }

    /// Attach a broker-private OAuth client secret.
    pub fn with_client_secret(mut self, client_secret: SecretText) -> Self {
        self.client_secret = Some(client_secret);
        self
    }

    /// Attach a broker-private `DPoP` private key.
    pub fn with_dpop_private_key(mut self, dpop_private_key: SecretText) -> Self {
        self.dpop_private_key = Some(dpop_private_key);
        self
    }

    /// Attach account email metadata.
    pub fn with_email(mut self, email: impl Into<String>) -> Self {
        self.email = Some(email.into());
        self
    }

    /// Attach provider account identifier metadata.
    pub fn with_account_id(mut self, account_id: impl Into<String>) -> Self {
        self.account_id = Some(account_id.into());
        self
    }

    /// Returns `true` when the access token is expired or within `skew_ms` of expiring.
    pub const fn needs_refresh(&self, now_unix_ms: u64, skew_ms: u64) -> bool {
        now_unix_ms.saturating_add(skew_ms) >= self.expires_at_unix_ms
    }

    /// Collect all non-empty secret byte slices for registration in the redaction kernel.
    pub fn collect_secret_literals(&self, out: &mut Vec<Vec<u8>>) {
        out.push(self.access_token.expose_secret().as_bytes().to_vec());
        if let Some(refresh) = &self.refresh_token {
            out.push(refresh.expose_secret().as_bytes().to_vec());
        }
        if let Some(secret) = &self.client_secret {
            out.push(secret.expose_secret().as_bytes().to_vec());
        }
        if let Some(dpop) = &self.dpop_private_key {
            out.push(dpop.expose_secret().as_bytes().to_vec());
        }
    }

    /// Validate non-secret metadata fields fail-closed.
    pub fn validate(&self) -> Result<(), AuthGatewayError> {
        if self.scopes.len() > MAX_OAUTH_SCOPES {
            return Err(AuthGatewayError::InvalidArgument(format!(
                "OAuth scope count {} exceeds maximum {MAX_OAUTH_SCOPES}",
                self.scopes.len()
            )));
        }
        for scope in &self.scopes {
            validate_optional_metadata("scope", Some(scope.as_str()))?;
        }
        validate_optional_metadata("client_id", self.client_id.as_deref())?;
        validate_optional_metadata("email", self.email.as_deref())?;
        validate_optional_metadata("account_id", self.account_id.as_deref())?;
        validate_optional_metadata("org_id", self.org_id.as_deref())?;
        validate_optional_metadata("org_name", self.org_name.as_deref())?;
        validate_optional_metadata("project_id", self.project_id.as_deref())?;
        validate_optional_metadata("enterprise_url", self.enterprise_url.as_deref())?;
        validate_optional_metadata("api_endpoint", self.api_endpoint.as_deref())?;
        validate_optional_metadata("dpop_nonce", self.dpop_nonce.as_deref())?;
        Ok(())
    }
}

impl fmt::Debug for StoredOAuthSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted>")
    }
}

impl Drop for StoredOAuthSecret {
    fn drop(&mut self) {
        self.access_token.zeroize();
        if let Some(refresh) = &mut self.refresh_token {
            refresh.zeroize();
        }
        if let Some(secret) = &mut self.client_secret {
            secret.zeroize();
        }
        if let Some(dpop) = &mut self.dpop_private_key {
            dpop.zeroize();
        }
    }
}

impl ZeroizeOnDrop for StoredOAuthSecret {}

/// Unified broker-stored credential payload.
///
/// Redacts all contents in `Debug` and zeroizes all secret fields on drop.
#[derive(Clone, PartialEq, Eq)]
pub enum StoredSecretPayload {
    /// Static or login-minted API key.
    ApiKey(StoredApiKeySecret),
    /// OAuth 2.0 credential holding broker-private refresh/client/DPoP material.
    OAuth(Box<StoredOAuthSecret>),
}

impl StoredSecretPayload {
    /// Validate payload invariants fail-closed.
    pub fn validate(&self) -> Result<(), AuthGatewayError> {
        match self {
            Self::ApiKey(api_key) => api_key.validate(),
            Self::OAuth(oauth) => oauth.validate(),
        }
    }

    /// Collect secret literals owned by this payload for redaction registration.
    pub fn collect_secret_literals(&self, out: &mut Vec<Vec<u8>>) {
        match self {
            Self::ApiKey(api_key) => {
                out.push(api_key.api_key.expose_secret().as_bytes().to_vec());
            }
            Self::OAuth(oauth) => oauth.collect_secret_literals(out),
        }
    }

    /// Return the access/API-key material used for outbound provider authorization.
    pub fn outbound_bearer_secret(&self) -> &SecretText {
        match self {
            Self::ApiKey(api_key) => &api_key.api_key,
            Self::OAuth(oauth) => &oauth.access_token,
        }
    }
}

impl fmt::Debug for StoredSecretPayload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted>")
    }
}

impl Drop for StoredSecretPayload {
    fn drop(&mut self) {
        match self {
            Self::ApiKey(api_key) => api_key.api_key.zeroize(),
            Self::OAuth(oauth) => {
                oauth.access_token.zeroize();
                if let Some(refresh) = &mut oauth.refresh_token {
                    refresh.zeroize();
                }
                if let Some(secret) = &mut oauth.client_secret {
                    secret.zeroize();
                }
                if let Some(dpop) = &mut oauth.dpop_private_key {
                    dpop.zeroize();
                }
            }
        }
    }
}

impl ZeroizeOnDrop for StoredSecretPayload {}

fn validate_optional_metadata(
    field: &'static str,
    value: Option<&str>,
) -> Result<(), AuthGatewayError> {
    let Some(text) = value else {
        return Ok(());
    };
    if text.is_empty() || text.len() > MAX_METADATA_BYTES {
        return Err(AuthGatewayError::InvalidArgument(format!(
            "metadata field `{field}` must be 1..={MAX_METADATA_BYTES} bytes"
        )));
    }
    if text
        .bytes()
        .any(|byte| byte == 0 || byte.is_ascii_control())
    {
        return Err(AuthGatewayError::InvalidArgument(format!(
            "metadata field `{field}` must not contain control or NUL bytes"
        )));
    }
    Ok(())
}
