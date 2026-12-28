//! Standalone HTTP auth-broker server (`oms auth-broker serve`).
//!
//! Exposes redacted credential snapshots, long-poll and SSE snapshot streaming, single-flight
//! OAuth refresh, conditional disable, cooldown block management, and observed usage tracking over
//! HTTP/1.1 with loopback-only defaults, bounded connections/bodies, constant-time hashed bearer
//! authentication, and `oms-redaction-kernel` error scrubbing (`RFC-0001 R19`, `B5`, `CS-37`,
//! `CS-54`, `CS-55`).

use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::{Arc, atomic::AtomicUsize},
    time::Duration,
};

use http::{HeaderName, HeaderValue, Method, Request, Response, StatusCode, header};
use hyper::{body::Incoming, server::conn::http1, service::service_fn};
use hyper_util::rt::TokioIo;
use oms_sdk::{Clock, SystemClock};
use serde_json::{Value, json};
use tokio::{
    net::TcpListener,
    sync::{Semaphore, broadcast, oneshot},
};

use crate::{
    bind::BindConfig,
    broker::{
        refresh::SingleFlightRefreshCoordinator,
        server_handlers::{
            CredentialAction, handle_delete_all_blocks, handle_delete_block,
            handle_disable_credential, handle_disable_if_matches, handle_get_snapshot,
            handle_observed_usage, handle_refresh_credential, handle_snapshot_stream,
            handle_upload_credential, handle_upsert_block, parse_credential_route,
        },
        wire::RefresherScheduleSnapshot,
    },
    error::AuthGatewayError,
    http_util::{
        GatewayHttpBody, extract_bearer_token, hash_bearer_tokens, json_response, query_param,
        redacted_error_response, verify_bearer_hashes_ct,
    },
    redaction::GatewayRedactor,
    secret::SecretText,
    store_port::BrokerStorePort,
};

/// Response header advertising the auth broker's version on every reply.
pub const AUTH_BROKER_VERSION_HEADER: &str = "oms-auth-broker-version";

/// Default maximum request body size accepted by [`AuthBrokerServer`] (1 MiB, `CS-37`).
pub const DEFAULT_BROKER_MAX_BODY_BYTES: usize = 1024 * 1024;

/// Default maximum simultaneous HTTP connections accepted by [`AuthBrokerServer`] (`CS-37`).
pub const DEFAULT_BROKER_MAX_CONNECTIONS: usize = 256;

/// Default maximum simultaneous `/v1/snapshot/stream` SSE subscribers (`CS-37`).
pub const DEFAULT_BROKER_MAX_STREAM_SUBSCRIBERS: usize = 64;

/// Maximum long-poll wait duration honored on `GET /v1/snapshot?wait=<ms>` (30s, `CS-37`).
pub const MAX_SNAPSHOT_LONG_POLL_MS: u64 = 30_000;

const GENERATION_CHANNEL_CAPACITY: usize = 64;

/// Configuration for [`AuthBrokerServer`].
#[derive(Debug, Clone)]
pub struct AuthBrokerServerConfig {
    /// Listener bind address and non-loopback opt-in policy (default `127.0.0.1:8765`).
    pub bind: BindConfig,
    /// Bearer tokens authorizing all endpoints except `GET /v1/healthz`.
    ///
    /// Empty disables bearer authentication strictly on loopback addresses; non-loopback binds
    /// ALWAYS require at least one bearer token.
    pub bearer_tokens: Vec<SecretText>,
    /// Broker version string returned on `/v1/healthz` and `OMS-Auth-Broker-Version`.
    pub version: String,
    /// Maximum HTTP request body size in bytes (`CS-37`).
    pub max_body_bytes: usize,
    /// Maximum concurrent TCP connections (`CS-37`).
    pub max_connections: usize,
    /// Maximum concurrent SSE snapshot stream subscribers (`CS-37`).
    pub max_stream_subscribers: usize,
    /// Timeout for reading an incoming HTTP request body (`CS-37`).
    pub request_timeout: Duration,
    /// Keepalive heartbeat interval for `GET /v1/snapshot/stream`.
    pub stream_keepalive: Duration,
    /// Refresher schedule metadata advertised in snapshots.
    pub refresher_schedule: RefresherScheduleSnapshot,
}

impl Default for AuthBrokerServerConfig {
    fn default() -> Self {
        Self {
            bind: BindConfig::broker_default(),
            bearer_tokens: Vec::new(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            max_body_bytes: DEFAULT_BROKER_MAX_BODY_BYTES,
            max_connections: DEFAULT_BROKER_MAX_CONNECTIONS,
            max_stream_subscribers: DEFAULT_BROKER_MAX_STREAM_SUBSCRIBERS,
            request_timeout: Duration::from_secs(30),
            stream_keepalive: Duration::from_secs(20),
            refresher_schedule: RefresherScheduleSnapshot::default(),
        }
    }
}

/// Handle to a running [`AuthBrokerServer`].
#[derive(Debug)]
pub struct AuthBrokerServerHandle {
    local_addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<tokio::task::JoinHandle<()>>,
}

impl AuthBrokerServerHandle {
    /// Bound socket address (useful when bound to port `0` in tests).
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Base HTTP URL (`http://<host>:<port>`).
    pub fn url(&self) -> String {
        format!("http://{}", self.local_addr)
    }

    /// Gracefully stop accepting new connections and wait for the listener task to exit.
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            if tx.send(()).is_err() {
                // Server task already exited.
            }
        }
        if let Some(handle) = self.join_handle.take() {
            if handle.await.is_err() {
                // Server task finished with cancellation.
            }
        }
    }
}

impl Drop for AuthBrokerServerHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            if tx.send(()).is_err() {
                // Already stopped.
            }
        }
    }
}

pub(super) struct BrokerServerState {
    pub(super) store: Arc<dyn BrokerStorePort>,
    pub(super) refresher: Option<Arc<SingleFlightRefreshCoordinator>>,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) redactor: GatewayRedactor,
    pub(super) bearer_hashes: Vec<[u8; 32]>,
    pub(super) version: String,
    pub(super) max_body_bytes: usize,
    pub(super) max_stream_subscribers: usize,
    pub(super) active_streams: Arc<AtomicUsize>,
    pub(super) request_timeout: Duration,
    pub(super) stream_keepalive: Duration,
    pub(super) refresher_schedule: RefresherScheduleSnapshot,
    pub(super) gen_tx: broadcast::Sender<u64>,
}

/// Standalone HTTP auth broker server exposing wire-redacted credential snapshots and single-flight
/// refresh endpoints.
pub struct AuthBrokerServer {
    config: AuthBrokerServerConfig,
    store: Arc<dyn BrokerStorePort>,
    refresher: Option<Arc<SingleFlightRefreshCoordinator>>,
    clock: Arc<dyn Clock>,
    redactor: GatewayRedactor,
}

impl std::fmt::Debug for AuthBrokerServer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AuthBrokerServer")
            .field("bind", &self.config.bind)
            .field("version", &self.config.version)
            .field("has_bearer_auth", &!self.config.bearer_tokens.is_empty())
            .finish_non_exhaustive()
    }
}

impl AuthBrokerServer {
    /// Construct a new [`AuthBrokerServer`].
    pub fn new(
        config: AuthBrokerServerConfig,
        store: Arc<dyn BrokerStorePort>,
        refresher: Option<Arc<SingleFlightRefreshCoordinator>>,
        redactor: GatewayRedactor,
    ) -> Self {
        Self {
            config,
            store,
            refresher,
            clock: Arc::new(SystemClock),
            redactor,
        }
    }

    /// Override the wall-clock implementation (e.g. `FixedClock` for deterministic tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Validate bind policy, bind the TCP listener, and spawn the HTTP/1.1 accept loop.
    pub async fn start(self) -> Result<AuthBrokerServerHandle, AuthGatewayError> {
        let has_bearer_auth = !self.config.bearer_tokens.is_empty();
        self.config.bind.validate(has_bearer_auth)?;
        if self.config.max_connections == 0 || self.config.max_body_bytes == 0 {
            return Err(AuthGatewayError::InvalidArgument(
                "broker server max_connections and max_body_bytes must be > 0".to_owned(),
            ));
        }

        for token in &self.config.bearer_tokens {
            self.redactor.protect_secret_str(token.expose_secret())?;
        }
        let bearer_hashes = hash_bearer_tokens(&self.config.bearer_tokens);

        let listener = TcpListener::bind(self.config.bind.addr)
            .await
            .map_err(|err| {
                AuthGatewayError::Io(format!(
                    "failed to bind auth broker on {}: {err}",
                    self.config.bind.addr
                ))
            })?;
        let local_addr = listener.local_addr().map_err(|err| {
            AuthGatewayError::Io(format!("failed to read bound broker address: {err}"))
        })?;

        let (gen_tx, _rx) = broadcast::channel(GENERATION_CHANNEL_CAPACITY);
        let state = Arc::new(BrokerServerState {
            store: self.store,
            refresher: self.refresher,
            clock: self.clock,
            redactor: self.redactor,
            bearer_hashes,
            version: self.config.version,
            max_body_bytes: self.config.max_body_bytes,
            max_stream_subscribers: self.config.max_stream_subscribers,
            active_streams: Arc::new(AtomicUsize::new(0)),
            request_timeout: self.config.request_timeout,
            stream_keepalive: self.config.stream_keepalive,
            refresher_schedule: self.config.refresher_schedule,
            gen_tx,
        });

        let permits = Arc::new(Semaphore::new(self.config.max_connections));
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        let join_handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    accepted = listener.accept() => {
                        let Ok((stream, _peer)) = accepted else {
                            continue;
                        };
                        let Ok(permit) = Arc::clone(&permits).try_acquire_owned() else {
                            drop(stream);
                            continue;
                        };
                        let conn_state = Arc::clone(&state);
                        tokio::spawn(async move {
                            let _permit = permit;
                            let io = TokioIo::new(stream);
                            let service = service_fn(move |req| {
                                let req_state = Arc::clone(&conn_state);
                                async move {
                                    Ok::<_, Infallible>(handle_broker_request(req_state, req).await)
                                }
                            });
                            if http1::Builder::new().serve_connection(io, service).await.is_err() {
                                // Connection closed or malformed peer HTTP; handled per-connection.
                            }
                        });
                    }
                }
            }
        });

        Ok(AuthBrokerServerHandle {
            local_addr,
            shutdown_tx: Some(shutdown_tx),
            join_handle: Some(join_handle),
        })
    }
}

pub(super) fn version_headers(version: &str) -> Vec<(HeaderName, HeaderValue)> {
    HeaderValue::from_str(version)
        .ok()
        .map_or_default(|val| vec![(HeaderName::from_static(AUTH_BROKER_VERSION_HEADER), val)])
}

pub(super) fn snapshot_etag_headers(
    version: &str,
    generation: u64,
) -> Vec<(HeaderName, HeaderValue)> {
    let mut headers = version_headers(version);
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{generation}\"")) {
        headers.push((header::ETAG, etag));
    }
    headers
}

pub(super) fn map_error_response(
    err: &AuthGatewayError,
    redactor: &GatewayRedactor,
    base_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let status = match err {
        AuthGatewayError::InvalidArgument(_)
        | AuthGatewayError::ProtocolTranslation(_)
        | AuthGatewayError::OptionInjectionBlocked(_) => StatusCode::BAD_REQUEST,
        AuthGatewayError::Unauthorized(_) | AuthGatewayError::RefreshGrantRevoked { .. } => {
            StatusCode::UNAUTHORIZED
        }
        AuthGatewayError::Forbidden(_)
        | AuthGatewayError::BindPolicyDenied(_)
        | AuthGatewayError::UpstreamDenied(_) => StatusCode::FORBIDDEN,
        AuthGatewayError::RouteNotFound { .. } | AuthGatewayError::CredentialNotFound(_) => {
            StatusCode::NOT_FOUND
        }
        AuthGatewayError::CredentialConflict(_) => StatusCode::CONFLICT,
        AuthGatewayError::PayloadTooLarge { .. } => StatusCode::PAYLOAD_TOO_LARGE,
        AuthGatewayError::Timeout(_) => StatusCode::REQUEST_TIMEOUT,
        AuthGatewayError::RefreshCooldownActive { .. }
        | AuthGatewayError::RefreshLimitExceeded { .. }
        | AuthGatewayError::QuotaExceeded { .. } => StatusCode::TOO_MANY_REQUESTS,
        AuthGatewayError::ConnectionLimitReached { .. } => StatusCode::SERVICE_UNAVAILABLE,
        AuthGatewayError::UpstreamHttp { .. } | AuthGatewayError::RefreshFailed { .. } => {
            StatusCode::BAD_GATEWAY
        }
        AuthGatewayError::UnknownHostKey { .. }
        | AuthGatewayError::RevokedHostKey { .. }
        | AuthGatewayError::HostKeyMismatch { .. }
        | AuthGatewayError::ImportFailed(_)
        | AuthGatewayError::Store(_)
        | AuthGatewayError::Redaction(_)
        | AuthGatewayError::Io(_)
        | AuthGatewayError::Sdk(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    let body: Value = json!({ "error": redactor.scrub_str(&err.to_string()) });
    json_response(status, &body, base_headers)
}

async fn handle_broker_request(
    state: Arc<BrokerServerState>,
    req: Request<Incoming>,
) -> Response<GatewayHttpBody> {
    let method = req.method().clone();
    let path = req.uri().path().to_owned();
    let query = req.uri().query().map(str::to_owned);
    let base_headers = version_headers(&state.version);

    if method == Method::GET && path == "/v1/healthz" {
        let body = json!({ "ok": true, "version": state.version });
        return json_response(StatusCode::OK, &body, &base_headers);
    }

    if !state.bearer_hashes.is_empty() {
        let authorized = extract_bearer_token(req.headers())
            .is_some_and(|presented| verify_bearer_hashes_ct(presented, &state.bearer_hashes));
        if !authorized {
            return json_response(
                StatusCode::UNAUTHORIZED,
                &json!({ "error": "unauthorized" }),
                &base_headers,
            );
        }
    }

    if method == Method::GET && path == "/v1/snapshot" {
        return handle_get_snapshot(&state, req.headers(), query.as_deref()).await;
    }
    if method == Method::GET && path == "/v1/snapshot/stream" {
        return handle_snapshot_stream(state).await;
    }
    if method == Method::GET && path == "/v1/credentials/disabled" {
        let provider = query_param(query.as_deref(), "provider");
        return match state.store.list_disabled(provider.as_deref()).await {
            Ok(disabled) => json_response(
                StatusCode::OK,
                &json!({
                    "generated_at_unix_ms": state.clock.now_unix_ms(),
                    "disabled": disabled,
                }),
                &base_headers,
            ),
            Err(err) => redacted_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err.to_string(),
                &state.redactor,
                &base_headers,
            ),
        };
    }
    if method == Method::GET && path == "/v1/usage/clients" {
        let since_ms = query_param(query.as_deref(), "sinceMs")
            .and_then(|val| val.parse::<u64>().ok())
            .unwrap_or(0);
        return match state.store.list_usage_summary(since_ms).await {
            Ok(clients) => json_response(
                StatusCode::OK,
                &json!({
                    "generated_at_unix_ms": state.clock.now_unix_ms(),
                    "clients": clients,
                }),
                &base_headers,
            ),
            Err(err) => redacted_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err.to_string(),
                &state.redactor,
                &base_headers,
            ),
        };
    }

    if method == Method::POST && path == "/v1/usage/observed" {
        return handle_observed_usage(&state, req, &base_headers).await;
    }
    if method == Method::POST && path == "/v1/credential" {
        return handle_upload_credential(&state, req, &base_headers).await;
    }
    if let Some((cred_id, action)) = parse_credential_route(&path) {
        return match (method.clone(), action) {
            (Method::POST, CredentialAction::Refresh) => {
                handle_refresh_credential(&state, cred_id, query.as_deref(), &base_headers).await
            }
            (Method::POST, CredentialAction::Disable) => {
                handle_disable_credential(&state, cred_id, req, &base_headers).await
            }
            (Method::POST, CredentialAction::DisableIfMatches) => {
                handle_disable_if_matches(&state, cred_id, req, &base_headers).await
            }
            (Method::POST, CredentialAction::Block) => {
                handle_upsert_block(&state, cred_id, req, &base_headers).await
            }
            (Method::DELETE, CredentialAction::Block) => {
                handle_delete_block(&state, cred_id, req, &base_headers).await
            }
            (Method::DELETE, CredentialAction::Blocks) => {
                handle_delete_all_blocks(&state, cred_id, &base_headers).await
            }
            _ => json_response(
                StatusCode::NOT_FOUND,
                &json!({ "error": format!("No route: {method} <unrouted>") }),
                &base_headers,
            ),
        };
    }

    json_response(
        StatusCode::NOT_FOUND,
        &json!({ "error": format!("No route: {method} <unrouted>") }),
        &base_headers,
    )
}
