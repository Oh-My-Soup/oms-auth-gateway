//! Typed error hierarchy for `oms-auth-gateway` (`CS-32`).

use thiserror::Error;

/// Unified typed error enum returned by auth-broker and auth-gateway operations.
#[derive(Debug, Error)]
pub enum AuthGatewayError {
    /// Caller supplied an invalid argument, malformed wire schema, or out-of-range configuration.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Caller lacked a valid bearer token or presented an expired/revoked credential.
    #[error("unauthorized: {0}")]
    Unauthorized(String),

    /// Authenticated caller attempted to access a provider, route, or model outside its scope.
    #[error("forbidden: {0}")]
    Forbidden(String),

    /// Scoped client exhausted its configured request or token quota in the active window.
    #[error("quota exceeded for client `{client}` (limit {limit})")]
    QuotaExceeded {
        /// Operator-assigned client name.
        client: String,
        /// Configured quota ceiling that was reached.
        limit: u64,
    },

    /// Requested HTTP or stdio route does not exist.
    #[error("no route: {method} {path}")]
    RouteNotFound {
        /// HTTP method.
        method: String,
        /// Request path.
        path: String,
    },

    /// Referenced credential row does not exist in the backing store.
    #[error("credential {0} not found")]
    CredentialNotFound(u64),

    /// Compare-and-swap update or conditional disable failed because the row changed concurrently.
    #[error("credential conflict: {0}")]
    CredentialConflict(String),

    /// Per-credential refresh cooldown has not elapsed yet.
    #[error(
        "refresh cooldown active for credential {credential_id}; retry after {retry_after_ms}ms"
    )]
    RefreshCooldownActive {
        /// Credential identifier.
        credential_id: u64,
        /// Remaining cooldown duration in milliseconds.
        retry_after_ms: u64,
    },

    /// Per-credential refresh count limit in the active window was reached.
    #[error("refresh limit exceeded for credential {credential_id} (max {max_refreshes})")]
    RefreshLimitExceeded {
        /// Credential identifier.
        credential_id: u64,
        /// Maximum permitted refreshes per window.
        max_refreshes: u32,
    },

    /// Upstream OAuth authorization server definitively revoked the grant (`invalid_grant`, etc.).
    #[error("OAuth grant revoked for `{provider}`: {reason}")]
    RefreshGrantRevoked {
        /// Provider identifier.
        provider: String,
        /// Redacted upstream revocation reason.
        reason: String,
    },

    /// Transient or transport failure during OAuth token refresh.
    #[error("OAuth refresh failed for credential {credential_id}: {message}")]
    RefreshFailed {
        /// Credential identifier.
        credential_id: u64,
        /// Redacted diagnostic failure reason.
        message: String,
    },

    /// Server bind configuration violated loopback-only policy (`RFC-0001 B5`).
    #[error("bind policy denied: {0}")]
    BindPolicyDenied(String),

    /// Inbound HTTP, SSE, or stdio payload exceeded its configured byte limit (`CS-37`).
    #[error("payload exceeds maximum limit of {limit_bytes} bytes")]
    PayloadTooLarge {
        /// Maximum allowed bytes.
        limit_bytes: usize,
    },

    /// Server or transport reached its concurrent connection/request cap (`CS-37`).
    #[error("connection limit reached (max {limit})")]
    ConnectionLimitReached {
        /// Maximum concurrent connections or requests.
        limit: usize,
    },

    /// Rejected `-`-prefixed flag, `ProxyCommand`, or metacharacter injection in SSH parameters.
    #[error("SSH option injection blocked: {0}")]
    OptionInjectionBlocked(String),

    /// SSH host key was not found in the pinned `known_hosts` store (zero TOFU).
    #[error("unknown SSH host key for `{host}:{port}`")]
    UnknownHostKey {
        /// Target SSH host.
        host: String,
        /// Target SSH port.
        port: u16,
    },

    /// SSH host key matched an explicit `@revoked` marker in `known_hosts`.
    #[error("revoked SSH host key for `{host}:{port}`")]
    RevokedHostKey {
        /// Target SSH host.
        host: String,
        /// Target SSH port.
        port: u16,
    },

    /// SSH host presented a key whose SHA-256 fingerprint did not match pinned `known_hosts`.
    #[error("SSH host key mismatch for `{host}:{port}` (presented {presented})")]
    HostKeyMismatch {
        /// Target SSH host.
        host: String,
        /// Target SSH port.
        port: u16,
        /// Expected SHA-256 fingerprints.
        expected: Vec<String>,
        /// Presented SHA-256 fingerprint.
        presented: String,
    },

    /// Outbound upstream request was rejected by origin allow-list, DNS pinning, or redirect policy.
    #[error("upstream request denied: {0}")]
    UpstreamDenied(String),

    /// Upstream HTTP endpoint returned an error status or transport failure.
    #[error("upstream HTTP failure (status={status:?}): {message}")]
    UpstreamHttp {
        /// HTTP status code when received.
        status: Option<u16>,
        /// Redacted error detail.
        message: String,
    },

    /// Wire protocol parsing or response encoding failed.
    #[error("protocol translation failed: {0}")]
    ProtocolTranslation(String),

    /// Importing credentials from external files failed.
    #[error("credential import failed: {0}")]
    ImportFailed(String),

    /// Backing credential store operation failed.
    #[error("broker store error: {0}")]
    Store(String),

    /// Secret redaction kernel rejected a rule or failed to scrub output.
    #[error("redaction error: {0}")]
    Redaction(String),

    /// Local filesystem, socket, or stream I/O failure.
    #[error("I/O error: {0}")]
    Io(String),

    /// Network, refresh, or health-probe deadline expired (`CS-37`).
    #[error("operation timed out: {0}")]
    Timeout(String),

    /// Underlying OMS SDK error (including `CapabilityDenied` or `StaleEpoch`).
    #[error("SDK error: {0}")]
    Sdk(#[from] oms_sdk::SdkError),
}
