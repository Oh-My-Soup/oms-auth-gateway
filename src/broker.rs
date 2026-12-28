//! Standalone HTTP auth broker server, pinned remote broker client, single-flight OAuth refresh
//! coordinator, hardened SSH `--via` OAuth tunnel, and `CLIProxyAPI` importer.

pub mod client;
pub mod cliproxy_import;
pub mod refresh;
pub mod server;
mod server_handlers;
pub mod ssh_tunnel;
pub mod wire;

pub use crate::{
    broker::{
        client::{
            RemoteAuthBrokerClient, RemoteAuthBrokerClientConfig, SnapshotFetchOptions,
            SnapshotFetchResult,
        },
        cliproxy_import::{
            CliProxyApiImporter, CliProxyImportOptions, ImportExecutionReport, ImportPlan,
            ImportPlanEntry, MAX_IMPORT_FILE_BYTES, MAX_IMPORT_FILES, SkippedImportFile,
            parse_rfc3339_unix_ms,
        },
        refresh::{
            BrokeredOAuthRefreshExecutor, DEFAULT_FAILURE_COOLDOWN_MS, DEFAULT_MAX_REFRESHES,
            DEFAULT_RATE_WINDOW_MS, DEFAULT_REFRESH_COOLDOWN_MS, DEFAULT_REFRESH_SKEW_MS,
            DEFAULT_REFRESH_TIMEOUT_MS, HARD_MAX_REFRESH_TIMEOUT_MS, OAuthRefreshExecutor,
            RefreshOutcome, RefreshPolicy, RefreshRequest, SingleFlightRefreshCoordinator,
        },
        server::{
            AUTH_BROKER_VERSION_HEADER, AuthBrokerServer, AuthBrokerServerConfig,
            AuthBrokerServerHandle, DEFAULT_BROKER_MAX_BODY_BYTES, DEFAULT_BROKER_MAX_CONNECTIONS,
            DEFAULT_BROKER_MAX_STREAM_SUBSCRIBERS, MAX_SNAPSHOT_LONG_POLL_MS,
        },
        ssh_tunnel::{
            DEFAULT_SSH_PORT, ParsedSshDestination, PresentedSshHostKey, SshKnownHostsPinStore,
            SshTunnelConfig, SshViaOAuthTunnel, VerifiedSshHostKey,
            compute_openssh_sha256_fingerprint,
        },
        wire::{
            BrokerWireSnapshot, BrokerWireSnapshotEntry, EncryptedSnapshotCache,
            FORBIDDEN_WIRE_SECRET_KEYS, MAX_WIRE_SNAPSHOT_BYTES, REMOTE_REFRESH_SENTINEL,
            RefresherScheduleSnapshot, SnapshotStreamEvent, WireApiKeyCredential,
            WireBlockSnapshot, WireCredential, WireOAuthCredential,
            validate_no_forbidden_secret_keys,
        },
    },
    store_port::{
        BrokerStorePort, ClientUsageAggregate, CredentialBlockRecord, DisableIfMatchesOutcome,
        DisabledCredentialTombstone, InMemoryBrokerStore, ObservedUsageEntry, ObservedUsageReport,
        StoredBrokerCredential, bearer_fingerprint,
    },
};
