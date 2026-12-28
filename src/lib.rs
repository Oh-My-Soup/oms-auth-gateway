//! `oms-auth-gateway` — Standalone remote HTTP auth broker and multi-protocol auth gateway proxy
//! for OMS.
//!
//! # Security & Architectural Guarantees
//! - `#![forbid(unsafe_code)]`: pure-Rust implementation with zero `unsafe` blocks (`CS-15`,
//!   `CS-64`).
//! - **Decoupled store boundary (`CS-29`)**: zero dependency on `oms-auth`; credential persistence
//!   is injected through [`store_port::BrokerStorePort`].
//! - **Zero broker-private secret leakage (`RFC-0001 R19`, `CS-54`..`CS-56`)**: wire snapshots and
//!   token endpoints NEVER return `refresh_token`, `client_secret`, or `dpop_private_key`. Secret
//!   structs zeroize on [`Drop`] and redact [`std::fmt::Debug`].
//! - **Loopback-only defaults (`RFC-0001 B5`)**: servers default strictly to `127.0.0.1` and
//!   reject non-loopback binds without explicit operator opt-in and bearer authentication.
//! - **Pinned & scrubbed egress (`RFC-0001 R19`, `B5`, `CS-55`)**: outbound HTTP calls enforce
//!   DNS-pinned [`oms_sdk::HttpCredentialBroker::execute_http_pinned`],
//!   [`oms_contracts::RedirectPolicy::DenyAll`], origin allow-listing, and `oms-redaction-kernel`
//!   scrubbing.
//! - **Hardened SSH `--via` OAuth tunnel**: strict `known_hosts` SHA-256 pinning (zero TOFU) and
//!   option/`ProxyCommand` injection blocking.
//! - **Bounded resource limits (`CS-37`)**: request body caps, SSE byte/event caps, stdio line
//!   caps, connection semaphores, and refresh/probe timeouts.

#![forbid(unsafe_code)]
#![warn(clippy::arithmetic_side_effects)]

pub mod bind;
#[cfg(feature = "broker")]
pub mod broker;
pub mod error;
#[cfg(feature = "gateway")]
pub mod gateway;
#[cfg(any(feature = "broker", feature = "gateway"))]
mod http_util;
pub mod pinned_http;
pub mod redaction;
pub mod secret;
pub mod store_port;

pub use bind::{BindConfig, DEFAULT_AUTH_BROKER_BIND, DEFAULT_AUTH_GATEWAY_BIND};
pub use error::AuthGatewayError;
pub use pinned_http::{
    DEFAULT_DNS_RESOLVE_TIMEOUT_MS, DEFAULT_PINNED_HTTP_TIMEOUT_MS, DnsPinResolver,
    MAX_PINNED_ADDRS, MAX_PINNED_HTTP_TIMEOUT_MS, OriginPolicy, PinnedHttpForwarder,
    PinnedHttpRequest, TokioDnsPinResolver,
};
pub use redaction::{GatewayRedactor, MAX_REDACTION_RULES, REDACTED_SENTINEL};
pub use secret::{
    MAX_METADATA_BYTES, MAX_OAUTH_SCOPES, MAX_SECRET_BYTES, SecretBytes, SecretText,
    StoredApiKeySecret, StoredOAuthSecret, StoredSecretPayload,
};
pub use store_port::{
    BrokerStorePort, ClientUsageAggregate, CredentialBlockRecord, DisableIfMatchesOutcome,
    DisabledCredentialTombstone, InMemoryBrokerStore, MAX_OBSERVED_USAGE_ENTRIES, MAX_STORE_BLOCKS,
    MAX_STORE_CREDENTIALS, ObservedUsageEntry, ObservedUsageReport, StoredBrokerCredential,
    bearer_fingerprint,
};
