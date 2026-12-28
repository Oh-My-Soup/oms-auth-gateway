//! HTTP/1.1 auth-gateway server (`oms auth-gateway serve`) wrapping [`AuthGatewayRouter`] with
//! loopback-only defaults, bounded connections/bodies, constant-time bearer auth, and misplaced
//! bearer rejection (`RFC-0001 R19`, `B5`, `CS-37`, `CS-54`, `CS-55`).

use std::{
    collections::{BTreeMap, BTreeSet},
    convert::Infallible,
    net::SocketAddr,
    sync::Arc,
    time::Duration,
};

use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode, header};
use hyper::{body::Incoming, server::conn::http1, service::service_fn};
use hyper_util::rt::TokioIo;
use oms_security_runtime::parse_canonical_origin;
use serde_json::json;
use tokio::{
    net::TcpListener,
    sync::{Semaphore, mpsc, oneshot},
};

use crate::{
    bind::BindConfig,
    error::AuthGatewayError,
    gateway::{
        clients::{AuthenticatedClient, has_misplaced_bearer},
        router::{
            AuthGatewayRouter, DEFAULT_GATEWAY_MAX_BODY_BYTES, GatewayRouterResponse,
            classify_gateway_error,
        },
    },
    http_util::{
        GatewayHttpBody, bytes_response, empty_response, extract_bearer_token, json_response,
        read_bounded_body, redacted_error_response,
    },
};

/// Default maximum simultaneous HTTP connections accepted by [`AuthGatewayServer`] (`CS-37`).
pub const DEFAULT_GATEWAY_MAX_CONNECTIONS: usize = 256;

const SSE_STREAM_QUEUE_CAPACITY: usize = 64;

/// Configuration for [`AuthGatewayServer`].
#[derive(Debug, Clone)]
pub struct AuthGatewayServerConfig {
    /// Listener bind address and non-loopback opt-in policy (default `127.0.0.1:4000`).
    pub bind: BindConfig,
    /// Maximum HTTP request body bytes (`CS-37`).
    pub max_body_bytes: usize,
    /// Maximum concurrent TCP connections (`CS-37`).
    pub max_connections: usize,
    /// Per-request body read timeout (`CS-37`).
    pub request_timeout: Duration,
    /// Optional explicit allow-list of browser CORS origins (empty by default: ZERO CORS headers
    /// emitted, preventing unauthenticated localhost browser cross-origin hijacking).
    ///
    /// Non-empty lists require bearer authentication to be enabled on the gateway registry and
    /// strictly forbid wildcard `"*"`.
    pub allowed_cors_origins: Vec<String>,
}

impl Default for AuthGatewayServerConfig {
    fn default() -> Self {
        Self {
            bind: BindConfig::gateway_default(),
            max_body_bytes: DEFAULT_GATEWAY_MAX_BODY_BYTES,
            max_connections: DEFAULT_GATEWAY_MAX_CONNECTIONS,
            request_timeout: Duration::from_secs(30),
            allowed_cors_origins: Vec::new(),
        }
    }
}

/// Handle to a running [`AuthGatewayServer`].
#[derive(Debug)]
pub struct AuthGatewayServerHandle {
    local_addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<tokio::task::JoinHandle<()>>,
}

impl AuthGatewayServerHandle {
    /// Bound socket address.
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Base HTTP URL (`http://<host>:<port>`).
    pub fn url(&self) -> String {
        format!("http://{}", self.local_addr)
    }

    /// Gracefully stop the gateway HTTP server.
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            if tx.send(()).is_err() {
                // Already stopped.
            }
        }
        if let Some(handle) = self.join_handle.take() {
            if handle.await.is_err() {
                // Task ended.
            }
        }
    }
}

impl Drop for AuthGatewayServerHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            if tx.send(()).is_err() {
                // Already stopped.
            }
        }
    }
}

/// Multi-protocol HTTP auth-gateway proxy server (`oms auth-gateway serve`).
#[derive(Debug)]
pub struct AuthGatewayServer {
    config: AuthGatewayServerConfig,
    router: Arc<AuthGatewayRouter>,
}

impl AuthGatewayServer {
    /// Create a new [`AuthGatewayServer`] wrapping `router`.
    pub const fn new(config: AuthGatewayServerConfig, router: Arc<AuthGatewayRouter>) -> Self {
        Self { config, router }
    }

    /// Validate bind policy, bind the TCP listener, and launch the HTTP/1.1 service loop.
    pub async fn start(self) -> Result<AuthGatewayServerHandle, AuthGatewayError> {
        let requires_auth = self.router.registry().requires_auth();
        self.config.bind.validate(requires_auth)?;
        if self.config.max_connections == 0 || self.config.max_body_bytes == 0 {
            return Err(AuthGatewayError::InvalidArgument(
                "gateway server max_connections and max_body_bytes must be > 0".to_owned(),
            ));
        }
        let allowed_cors_origins = Arc::new(validate_cors_origins(
            &self.config.allowed_cors_origins,
            requires_auth,
        )?);

        let listener = TcpListener::bind(self.config.bind.addr)
            .await
            .map_err(|err| {
                AuthGatewayError::Io(format!(
                    "failed to bind auth gateway on {}: {err}",
                    self.config.bind.addr
                ))
            })?;
        let local_addr = listener.local_addr().map_err(|err| {
            AuthGatewayError::Io(format!("failed to read bound gateway address: {err}"))
        })?;

        let permits = Arc::new(Semaphore::new(self.config.max_connections));
        let router = self.router;
        let max_body_bytes = self.config.max_body_bytes;
        let request_timeout = self.config.request_timeout;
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
                        let conn_router = Arc::clone(&router);
                        let conn_cors = Arc::clone(&allowed_cors_origins);
                        tokio::spawn(async move {
                            let _permit = permit;
                            let io = TokioIo::new(stream);
                            let service = service_fn(move |req| {
                                let req_router = Arc::clone(&conn_router);
                                let req_cors = Arc::clone(&conn_cors);
                                async move {
                                    Ok::<_, Infallible>(
                                        handle_http_gateway_request(
                                            req_router,
                                            req,
                                            max_body_bytes,
                                            request_timeout,
                                            &req_cors,
                                        )
                                        .await,
                                    )
                                }
                            });
                            if http1::Builder::new().serve_connection(io, service).await.is_err() {
                                // Per-connection I/O or client close.
                            }
                        });
                    }
                }
            }
        });

        Ok(AuthGatewayServerHandle {
            local_addr,
            shutdown_tx: Some(shutdown_tx),
            join_handle: Some(join_handle),
        })
    }
}

async fn handle_http_gateway_request(
    router: Arc<AuthGatewayRouter>,
    req: Request<Incoming>,
    max_body_bytes: usize,
    request_timeout: Duration,
    allowed_cors_origins: &BTreeSet<String>,
) -> Response<GatewayHttpBody> {
    let method = req.method().clone();
    let path = req.uri().path().to_owned();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map_or(path.as_str(), http::uri::PathAndQuery::as_str)
        .to_owned();
    let cors = cors_headers_for_request(req.headers(), allowed_cors_origins);

    if method == Method::OPTIONS {
        if cors.is_empty() {
            return empty_response(StatusCode::FORBIDDEN, &[]);
        }
        return empty_response(StatusCode::NO_CONTENT, &cors);
    }
    if method == Method::GET && path == "/healthz" {
        let resp = router
            .route(
                "GET",
                "/healthz",
                &BTreeMap::new(),
                &[],
                &AuthenticatedClient::GatewayAdmin,
            )
            .await;
        return to_hyper_response(resp, cors);
    }

    let presented_bearer = extract_bearer_token(req.headers()).map(str::to_owned);
    if let Some(ref bearer) = presented_bearer {
        if has_misplaced_bearer(&path_and_query, req.headers(), bearer) {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": "gateway bearer token must only be sent in Authorization" }),
                &cors,
            );
        }
    }

    let now_ms = router.now_unix_ms();
    let caller = match router
        .registry()
        .authenticate(presented_bearer.as_deref(), now_ms)
    {
        Ok(auth) => auth,
        Err(err) => {
            return redacted_error_response(
                StatusCode::UNAUTHORIZED,
                &err.to_string(),
                router.redactor(),
                &cors,
            );
        }
    };

    let header_map = flatten_headers(req.headers());
    let body_bytes = match read_bounded_body(req.into_body(), max_body_bytes, request_timeout).await
    {
        Ok(bytes) => bytes,
        Err(err) => {
            let (status, _) = classify_gateway_error(&err);
            return redacted_error_response(status, &err.to_string(), router.redactor(), &cors);
        }
    };

    let route_output = router
        .route(method.as_str(), &path, &header_map, &body_bytes, &caller)
        .await;
    to_hyper_response(route_output, cors)
}

fn to_hyper_response(
    route_output: GatewayRouterResponse,
    mut extra: Vec<(HeaderName, HeaderValue)>,
) -> Response<GatewayHttpBody> {
    for (key, val) in &route_output.headers {
        if let (Ok(name), Ok(hval)) = (
            HeaderName::from_bytes(key.as_bytes()),
            HeaderValue::from_str(val),
        ) {
            extra.push((name, hval));
        }
    }
    if let Some(frames) = route_output.sse_frames {
        let (tx, rx) = mpsc::channel::<Bytes>(SSE_STREAM_QUEUE_CAPACITY);
        tokio::spawn(async move {
            for frame in frames {
                if tx.send(Bytes::from(frame)).await.is_err() {
                    break;
                }
            }
        });
        let mut builder = Response::builder()
            .status(route_output.status)
            .header(header::CONTENT_TYPE, route_output.content_type)
            .header(header::CACHE_CONTROL, "no-cache");
        for (name, val) in extra {
            builder = builder.header(name, val);
        }
        return builder
            .body(GatewayHttpBody::from_stream(rx))
            .unwrap_or_else(|_| Response::new(GatewayHttpBody::from_bytes(Vec::new())));
    }
    bytes_response(
        route_output.status,
        &route_output.content_type,
        route_output.body,
        &extra,
    )
}

fn flatten_headers(headers: &HeaderMap) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for (key, val) in headers {
        if let Ok(text) = val.to_str() {
            map.insert(key.as_str().to_ascii_lowercase(), text.to_owned());
        }
    }
    map
}

fn validate_cors_origins(
    raw_origins: &[String],
    requires_auth: bool,
) -> Result<BTreeSet<String>, AuthGatewayError> {
    if raw_origins.is_empty() {
        return Ok(BTreeSet::new());
    }
    if !requires_auth {
        return Err(AuthGatewayError::BindPolicyDenied(
            "CORS origin allow-list requires bearer authentication to be enabled".to_owned(),
        ));
    }
    let mut allowed = BTreeSet::new();
    for origin in raw_origins {
        let trimmed = origin.trim();
        if trimmed == "*" || trimmed.is_empty() {
            return Err(AuthGatewayError::BindPolicyDenied(
                "wildcard or empty CORS origin is forbidden; list explicit trusted origins"
                    .to_owned(),
            ));
        }
        let canonical = parse_canonical_origin(trimmed).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("invalid CORS origin `{origin}`: {err}"))
        })?;
        allowed.insert(canonical);
    }
    Ok(allowed)
}

fn cors_headers_for_request(
    req_headers: &HeaderMap,
    allowed_origins: &BTreeSet<String>,
) -> Vec<(HeaderName, HeaderValue)> {
    if allowed_origins.is_empty() {
        return Vec::new();
    }
    let Some(raw_origin) = req_headers
        .get(header::ORIGIN)
        .and_then(|val| val.to_str().ok())
    else {
        return Vec::new();
    };
    let Ok(canonical) = parse_canonical_origin(raw_origin) else {
        return Vec::new();
    };
    if !allowed_origins.contains(&canonical) {
        return Vec::new();
    }
    let Ok(origin_val) = HeaderValue::from_str(raw_origin.trim()) else {
        return Vec::new();
    };
    vec![
        (header::ACCESS_CONTROL_ALLOW_ORIGIN, origin_val),
        (header::VARY, HeaderValue::from_static("Origin")),
        (
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        ),
        (
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static(
                "authorization, content-type, anthropic-version, anthropic-beta, openai-organization, openai-project",
            ),
        ),
    ]
}
