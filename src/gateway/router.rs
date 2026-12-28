//! Transport-independent auth-gateway router and DNS-pinned upstream forwarder
//! (`RFC-0001 R19`, `B5`, `CS-34`, `CS-37`, `CS-55`).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use http::StatusCode;
use oms_contracts::{
    ContentBlock, ProviderEvent, ProviderFinishReason, ProviderTurnResult, SecretHandleId,
    TokenUsage,
};
use oms_sdk::{Clock, SystemClock};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    error::AuthGatewayError,
    gateway::{
        clients::{AuthenticatedClient, GatewayClientRegistry, GatewayRoute},
        health::{GatewayHealthChecker, HealthCheckConfig},
        translator::{
            CanonicalGatewayRequest, DEFAULT_TRANSLATOR_MAX_BODY_BYTES, GatewayProtocol,
            ProtocolTranslator,
        },
    },
    pinned_http::{DEFAULT_PINNED_HTTP_TIMEOUT_MS, PinnedHttpForwarder, PinnedHttpRequest},
    redaction::GatewayRedactor,
    store_port::{BrokerStorePort, StoredBrokerCredential},
};

/// Default maximum HTTP request body size accepted by the gateway (4 MiB, `CS-37`).
pub const DEFAULT_GATEWAY_MAX_BODY_BYTES: usize = DEFAULT_TRANSLATOR_MAX_BODY_BYTES;

/// Default maximum total SSE response bytes emitted for a single streaming turn (8 MiB, `CS-37`).
pub const DEFAULT_GATEWAY_MAX_SSE_BYTES: usize = 8 * 1024 * 1024;

/// Default maximum SSE events emitted for a single streaming turn (`CS-37`).
pub const DEFAULT_GATEWAY_MAX_SSE_EVENTS: usize = 16_384;

/// Served model metadata exposed on `GET /v1/models` and `GET /v1/pi/models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayModelDescriptor {
    /// Owning provider ID (e.g. `"anthropic"`, `"openai"`).
    pub provider: String,
    /// Model ID within the provider (e.g. `"claude-sonnet-4"`, `"gpt-5"`).
    pub model_id: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Native wire protocol spoken by this model's upstream provider.
    pub native_protocol: GatewayProtocol,
    /// Context window size in tokens, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
    /// Maximum output tokens, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Whether this model supports tool calling.
    #[serde(default = "default_true")]
    pub supports_tools: bool,
}

const fn default_true() -> bool {
    true
}

impl GatewayModelDescriptor {
    /// Qualified `provider/model_id` selector.
    pub fn qualified_id(&self) -> String {
        format!("{}/{}", self.provider, self.model_id)
    }
}

/// Result returned by an upstream inference handler ([`GatewayUpstreamPort`]).
#[derive(Debug, Clone)]
pub enum GatewayUpstreamOutcome {
    /// Non-streaming completed provider turn.
    Buffered(Box<ProviderTurnResult>),
    /// Ordered streaming provider events translated into protocol SSE frames.
    Stream(Vec<ProviderEvent>),
}

/// Port dispatching a canonicalized gateway request to an upstream provider.
#[async_trait]
pub trait GatewayUpstreamPort: Send + Sync {
    /// Execute `request` against `model` using optional broker credential `credential`.
    async fn dispatch(
        &self,
        request: CanonicalGatewayRequest,
        model: &GatewayModelDescriptor,
        credential: Option<&StoredBrokerCredential>,
    ) -> Result<GatewayUpstreamOutcome, AuthGatewayError>;
}

/// Production [`GatewayUpstreamPort`] forwarding canonical gateway requests strictly through
/// [`PinnedHttpForwarder`] (`HttpCredentialBroker::execute_http_pinned` +
/// `RedirectPolicy::DenyAll` + `oms-redaction-kernel` scrubbing).
#[derive(Debug, Clone)]
pub struct PinnedUpstreamForwarder {
    forwarder: PinnedHttpForwarder,
    provider_endpoints: BTreeMap<String, (String, SecretHandleId)>,
}

impl PinnedUpstreamForwarder {
    /// Construct a new [`PinnedUpstreamForwarder`].
    pub fn new(
        forwarder: PinnedHttpForwarder,
        provider_endpoints: BTreeMap<String, (String, SecretHandleId)>,
    ) -> Self {
        Self {
            forwarder,
            provider_endpoints,
        }
    }
}

#[async_trait]
impl GatewayUpstreamPort for PinnedUpstreamForwarder {
    async fn dispatch(
        &self,
        request: CanonicalGatewayRequest,
        model: &GatewayModelDescriptor,
        _credential: Option<&StoredBrokerCredential>,
    ) -> Result<GatewayUpstreamOutcome, AuthGatewayError> {
        let (endpoint_url, secret_handle) = self
            .provider_endpoints
            .get(&model.provider)
            .ok_or_else(|| {
                AuthGatewayError::UpstreamDenied(format!(
                    "no pinned upstream endpoint configured for provider `{}`",
                    model.provider
                ))
            })?;

        let mut messages_json = Vec::new();
        for sys in &request.system_prompts {
            messages_json.push(json!({ "role": "system", "content": sys }));
        }
        for msg in &request.messages {
            let role_str = match msg.role {
                oms_contracts::MessageRole::System => "system",
                oms_contracts::MessageRole::Developer => "developer",
                oms_contracts::MessageRole::User => "user",
                oms_contracts::MessageRole::Assistant => "assistant",
                oms_contracts::MessageRole::Tool => "tool",
            };
            let text: String = msg
                .content
                .iter()
                .filter_map(|blk| match blk {
                    ContentBlock::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            messages_json.push(json!({ "role": role_str, "content": text }));
        }

        let payload = json!({
            "model": model.model_id,
            "messages": messages_json,
            "stream": false,
            "max_tokens": request.options.max_output_tokens,
            "temperature": request.options.temperature,
        });
        let body = serde_json::to_vec(&payload).map_err(|err| {
            AuthGatewayError::ProtocolTranslation(format!("failed to encode upstream body: {err}"))
        })?;
        let mut headers = request.options.passthrough_headers.clone();
        headers.insert("content-type".to_owned(), "application/json".to_owned());

        let resp = self
            .forwarder
            .send(PinnedHttpRequest {
                method: "POST".to_owned(),
                url: endpoint_url.clone(),
                headers,
                body,
                secret_handle: Some(secret_handle.clone()),
                credential_header: Some("authorization".to_owned()),
                credential_prefix: Some("Bearer ".to_owned()),
                credential_scope: None,
                timeout_ms: DEFAULT_PINNED_HTTP_TIMEOUT_MS,
            })
            .await?;

        if !(200..=299).contains(&resp.status) {
            let excerpt = self.forwarder.scrubbed_excerpt(&resp.body, 256);
            return Err(AuthGatewayError::UpstreamHttp {
                status: Some(resp.status),
                message: excerpt,
            });
        }

        let parsed: Value =
            serde_json::from_slice(&resp.body).map_err(|err| AuthGatewayError::UpstreamHttp {
                status: Some(resp.status),
                message: format!("malformed upstream JSON: {err}"),
            })?;
        let text = parsed
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .or_else(|| parsed.pointer("/content/0/text").and_then(Value::as_str))
            .unwrap_or("")
            .to_owned();
        let scrubbed_text = self.forwarder.redactor().scrub_str(&text);
        let usage_obj = parsed.get("usage");
        let input_tokens = usage_obj
            .and_then(|obj| obj.get("prompt_tokens").or_else(|| obj.get("input_tokens")))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let output_tokens = usage_obj
            .and_then(|obj| {
                obj.get("completion_tokens")
                    .or_else(|| obj.get("output_tokens"))
            })
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let turn = ProviderTurnResult {
            response_id: parsed.get("id").and_then(Value::as_str).map(str::to_owned),
            assistant_content: vec![ContentBlock::Text {
                text: scrubbed_text.clone(),
            }],
            tool_calls: Vec::new(),
            finish_reason: ProviderFinishReason::Stop,
            usage: TokenUsage {
                input_tokens,
                output_tokens,
                ..TokenUsage::default()
            },
            replay_attachments: Vec::new(),
            continuation: None,
        };
        if request.stream {
            Ok(GatewayUpstreamOutcome::Stream(vec![
                ProviderEvent::TextDelta {
                    delta: scrubbed_text,
                },
                ProviderEvent::Completed(turn),
            ]))
        } else {
            Ok(GatewayUpstreamOutcome::Buffered(Box::new(turn)))
        }
    }
}

/// Transport-independent response returned by [`AuthGatewayRouter::route`].
#[derive(Debug, Clone)]
pub struct GatewayRouterResponse {
    /// HTTP status code.
    pub status: StatusCode,
    /// `Content-Type` header value.
    pub content_type: String,
    /// Extra response headers (`x-request-id`, `x-litellm-model-id`, etc.).
    pub headers: BTreeMap<String, String>,
    /// Encoded response payload (either JSON bytes or concatenated SSE frames).
    pub body: Vec<u8>,
    /// Optional pre-framed SSE chunks for streaming HTTP responses.
    pub sse_frames: Option<Vec<String>>,
}

/// Transport-independent core gateway router shared by [`crate::gateway::AuthGatewayServer`]
/// (HTTP) and [`crate::gateway::StdioGatewayTransport`] (JSONL stdio).
pub struct AuthGatewayRouter {
    store: Arc<dyn BrokerStorePort>,
    upstream: Arc<dyn GatewayUpstreamPort>,
    registry: Arc<GatewayClientRegistry>,
    health_checker: Option<Arc<GatewayHealthChecker>>,
    models: Vec<GatewayModelDescriptor>,
    clock: Arc<dyn Clock>,
    redactor: GatewayRedactor,
    version: String,
    max_body_bytes: usize,
    max_sse_bytes: usize,
    max_sse_events: usize,
    request_counter: AtomicU64,
}

impl std::fmt::Debug for AuthGatewayRouter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AuthGatewayRouter")
            .field("model_count", &self.models.len())
            .field("version", &self.version)
            .field("redactor", &self.redactor)
            .finish_non_exhaustive()
    }
}

impl AuthGatewayRouter {
    /// Construct a new [`AuthGatewayRouter`].
    pub fn new(
        store: Arc<dyn BrokerStorePort>,
        upstream: Arc<dyn GatewayUpstreamPort>,
        registry: Arc<GatewayClientRegistry>,
        models: Vec<GatewayModelDescriptor>,
        redactor: GatewayRedactor,
    ) -> Self {
        Self {
            store,
            upstream,
            registry,
            health_checker: None,
            models,
            clock: Arc::new(SystemClock),
            redactor,
            version: env!("CARGO_PKG_VERSION").to_owned(),
            max_body_bytes: DEFAULT_GATEWAY_MAX_BODY_BYTES,
            max_sse_bytes: DEFAULT_GATEWAY_MAX_SSE_BYTES,
            max_sse_events: DEFAULT_GATEWAY_MAX_SSE_EVENTS,
            request_counter: AtomicU64::new(1),
        }
    }

    /// Attach a [`GatewayHealthChecker`] powering `GET /v1/credentials/check`.
    pub fn with_health_checker(mut self, checker: Arc<GatewayHealthChecker>) -> Self {
        self.health_checker = Some(checker);
        self
    }

    /// Override the wall-clock implementation (e.g. `FixedClock` for deterministic tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Override the gateway version string advertised on `/healthz`.
    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Override body and SSE caps (`CS-37`).
    pub fn with_limits(
        mut self,
        max_body_bytes: usize,
        max_sse_bytes: usize,
        max_sse_events: usize,
    ) -> Self {
        self.max_body_bytes = max_body_bytes.max(1);
        self.max_sse_bytes = max_sse_bytes.max(1);
        self.max_sse_events = max_sse_events.max(1);
        self
    }

    /// Borrow the shared [`GatewayClientRegistry`].
    pub const fn registry(&self) -> &Arc<GatewayClientRegistry> {
        &self.registry
    }

    /// Borrow the attached [`GatewayRedactor`].
    pub const fn redactor(&self) -> &GatewayRedactor {
        &self.redactor
    }

    /// Borrow the configured [`Clock`].
    pub fn now_unix_ms(&self) -> u64 {
        self.clock.now_unix_ms()
    }

    /// Route a single already-authenticated request (shared by HTTP and stdio transports).
    pub async fn route(
        &self,
        method: &str,
        path: &str,
        headers: &BTreeMap<String, String>,
        body: &[u8],
        caller: &AuthenticatedClient,
    ) -> GatewayRouterResponse {
        let now_ms = self.clock.now_unix_ms();
        let req_seq = self.request_counter.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("gw-{req_seq}");

        if method.eq_ignore_ascii_case("GET") && path == "/healthz" {
            return router_json(
                StatusCode::OK,
                &json!({ "ok": true, "version": self.version }),
                BTreeMap::new(),
            );
        }

        if method.eq_ignore_ascii_case("GET") && path == "/v1/models" {
            if let Err(err) = self.registry.authorize_and_charge(
                caller,
                GatewayRoute::ModelsList,
                None,
                None,
                0,
                now_ms,
            ) {
                return self.error_router_response(&err, None);
            }
            return self.handle_models_list(caller, false);
        }

        if method.eq_ignore_ascii_case("GET") && path == "/v1/pi/models" {
            if let Err(err) = self.registry.authorize_and_charge(
                caller,
                GatewayRoute::PiModelsList,
                None,
                None,
                0,
                now_ms,
            ) {
                return self.error_router_response(&err, None);
            }
            return self.handle_models_list(caller, true);
        }

        if method.eq_ignore_ascii_case("GET") && path == "/v1/usage" {
            if let Err(err) = self.registry.authorize_and_charge(
                caller,
                GatewayRoute::Usage,
                None,
                None,
                0,
                now_ms,
            ) {
                return self.error_router_response(&err, None);
            }
            return match self.store.list_usage_summary(0).await {
                Ok(clients) => router_json(
                    StatusCode::OK,
                    &json!({ "generated_at_unix_ms": now_ms, "clients": clients }),
                    BTreeMap::new(),
                ),
                Err(err) => self.error_router_response(&err, None),
            };
        }

        if method.eq_ignore_ascii_case("GET") && path == "/v1/credentials/check" {
            if let Err(err) = self.registry.authorize_and_charge(
                caller,
                GatewayRoute::CredentialsCheck,
                None,
                None,
                0,
                now_ms,
            ) {
                return self.error_router_response(&err, None);
            }
            let Some(checker) = &self.health_checker else {
                return router_json(
                    StatusCode::NOT_IMPLEMENTED,
                    &json!({ "error": "gateway health checker is not configured" }),
                    BTreeMap::new(),
                );
            };
            return match checker.check(&HealthCheckConfig::default()).await {
                Ok(report) => match serde_json::to_value(&report) {
                    Ok(val) => router_json(StatusCode::OK, &val, BTreeMap::new()),
                    Err(err) => {
                        self.error_router_response(&AuthGatewayError::Store(err.to_string()), None)
                    }
                },
                Err(err) => self.error_router_response(&err, None),
            };
        }

        let protocol = match (method.to_ascii_uppercase().as_str(), path) {
            ("POST", "/v1/chat/completions") => Some(GatewayProtocol::OpenAiChat),
            ("POST", "/v1/responses") => Some(GatewayProtocol::OpenAiResponses),
            ("POST", "/v1/messages") => Some(GatewayProtocol::AnthropicMessages),
            ("POST", "/v1/pi/stream") => Some(GatewayProtocol::PiNativeStream),
            _ => None,
        };

        if let Some(proto) = protocol {
            return self
                .handle_inference_route(proto, headers, body, caller, &request_id, now_ms)
                .await;
        }

        router_json(
            StatusCode::NOT_FOUND,
            &json!({ "error": format!("No route: {method} <unrouted>") }),
            BTreeMap::new(),
        )
    }

    fn handle_models_list(
        &self,
        caller: &AuthenticatedClient,
        pi_native_shape: bool,
    ) -> GatewayRouterResponse {
        let mut seen = BTreeSet::new();
        let mut rows = Vec::new();
        for model in &self.models {
            if !caller.allows_model(&model.provider, &model.model_id) {
                continue;
            }
            let qualified = model.qualified_id();
            if !seen.insert(qualified.clone()) {
                continue;
            }
            if pi_native_shape {
                rows.push(json!({
                    "id": model.model_id,
                    "provider": model.provider,
                    "name": model.display_name,
                    "api": model.native_protocol.label(),
                    "context_length": model.context_length,
                    "max_output_tokens": model.max_output_tokens,
                    "supports_tools": model.supports_tools,
                }));
            } else {
                rows.push(json!({
                    "id": qualified,
                    "object": "model",
                    "owned_by": model.provider,
                    "display_name": model.display_name,
                    "context_length": model.context_length,
                    "max_output_tokens": model.max_output_tokens,
                    "supports_tools": model.supports_tools,
                }));
            }
        }
        let body = if pi_native_shape {
            json!({ "models": rows })
        } else {
            json!({ "object": "list", "data": rows })
        };
        router_json(StatusCode::OK, &body, BTreeMap::new())
    }

    async fn handle_inference_route(
        &self,
        protocol: GatewayProtocol,
        headers: &BTreeMap<String, String>,
        body: &[u8],
        caller: &AuthenticatedClient,
        request_id: &str,
        now_ms: u64,
    ) -> GatewayRouterResponse {
        let parsed = match ProtocolTranslator::parse_request(
            protocol,
            body,
            headers,
            self.max_body_bytes,
            now_ms,
        ) {
            Ok(req) => req,
            Err(err) => return self.error_router_response(&err, Some(protocol)),
        };

        let Some(model) = self.resolve_model(&parsed.model_id, protocol) else {
            return self.error_router_response(
                &AuthGatewayError::RouteNotFound {
                    method: "POST".to_owned(),
                    path: format!("unknown model: {}", parsed.model_id),
                },
                Some(protocol),
            );
        };

        let estimated_tokens = u64::from(parsed.options.max_output_tokens.unwrap_or(0));
        if let Err(err) = self.registry.authorize_and_charge(
            caller,
            protocol.route(),
            Some(&model.provider),
            Some(&model.model_id),
            estimated_tokens,
            now_ms,
        ) {
            return self.error_router_response(&err, Some(protocol));
        }

        let selected_cred = match self.store.list_credentials().await {
            Ok(creds) => creds
                .into_iter()
                .find(|entry| entry.provider == model.provider),
            Err(err) => return self.error_router_response(&err, Some(protocol)),
        };
        if let Some(ref cred) = selected_cred {
            if let Err(err) = self.redactor.protect_payload(&cred.secret) {
                return self.error_router_response(&err, Some(protocol));
            }
        }

        let requested_model = parsed.model_id.clone();
        let stream_requested = parsed.stream;
        let outcome = match self
            .upstream
            .dispatch(parsed, model, selected_cred.as_ref())
            .await
        {
            Ok(res) => res,
            Err(err) => return self.error_router_response(&err, Some(protocol)),
        };

        if let Some(actual_tokens) = outcome_actual_tokens(&outcome) {
            self.registry.record_actual_token_usage(
                caller,
                estimated_tokens,
                actual_tokens,
                self.clock.now_unix_ms(),
            );
        }

        let mut resp_headers = BTreeMap::new();
        resp_headers.insert("x-request-id".to_owned(), request_id.to_owned());
        resp_headers.insert("request-id".to_owned(), request_id.to_owned());
        resp_headers.insert("x-litellm-model-id".to_owned(), model.model_id.clone());

        match outcome {
            GatewayUpstreamOutcome::Buffered(turn) if !stream_requested => {
                match ProtocolTranslator::encode_response(
                    protocol,
                    &turn,
                    &requested_model,
                    request_id,
                    &self.redactor,
                ) {
                    Ok(encoded) => router_json(StatusCode::OK, &encoded, resp_headers),
                    Err(err) => self.error_router_response(&err, Some(protocol)),
                }
            }
            GatewayUpstreamOutcome::Buffered(turn) => {
                let events = vec![ProviderEvent::Completed(*turn)];
                self.encode_sse_response(
                    protocol,
                    &events,
                    &requested_model,
                    request_id,
                    resp_headers,
                )
            }
            GatewayUpstreamOutcome::Stream(events) if stream_requested => self.encode_sse_response(
                protocol,
                &events,
                &requested_model,
                request_id,
                resp_headers,
            ),
            GatewayUpstreamOutcome::Stream(events) => {
                let completed = events
                    .iter()
                    .rev()
                    .find_map(|evt| match evt {
                        ProviderEvent::Completed(turn) => Some(turn.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| ProviderTurnResult {
                        response_id: Some(request_id.to_owned()),
                        assistant_content: Vec::new(),
                        tool_calls: Vec::new(),
                        finish_reason: ProviderFinishReason::Stop,
                        usage: TokenUsage::default(),
                        replay_attachments: Vec::new(),
                        continuation: None,
                    });
                match ProtocolTranslator::encode_response(
                    protocol,
                    &completed,
                    &requested_model,
                    request_id,
                    &self.redactor,
                ) {
                    Ok(encoded) => router_json(StatusCode::OK, &encoded, resp_headers),
                    Err(err) => self.error_router_response(&err, Some(protocol)),
                }
            }
        }
    }

    fn encode_sse_response(
        &self,
        protocol: GatewayProtocol,
        events: &[ProviderEvent],
        requested_model: &str,
        request_id: &str,
        mut resp_headers: BTreeMap<String, String>,
    ) -> GatewayRouterResponse {
        match ProtocolTranslator::encode_stream_events(
            protocol,
            events,
            requested_model,
            request_id,
            &self.redactor,
            self.max_sse_events,
            self.max_sse_bytes,
        ) {
            Ok(frames) => {
                resp_headers.insert("x-accel-buffering".to_owned(), "no".to_owned());
                let combined: String = frames.iter().map(String::as_str).collect();
                GatewayRouterResponse {
                    status: StatusCode::OK,
                    content_type: "text/event-stream; charset=utf-8".to_owned(),
                    headers: resp_headers,
                    body: combined.into_bytes(),
                    sse_frames: Some(frames),
                }
            }
            Err(err) => self.error_router_response(&err, Some(protocol)),
        }
    }

    fn resolve_model(
        &self,
        requested: &str,
        protocol: GatewayProtocol,
    ) -> Option<&GatewayModelDescriptor> {
        if let Some(exact) = self
            .models
            .iter()
            .find(|model| model.qualified_id() == requested)
        {
            return Some(exact);
        }
        self.models
            .iter()
            .find(|model| model.model_id == requested && model.native_protocol == protocol)
            .or_else(|| self.models.iter().find(|model| model.model_id == requested))
    }

    fn error_router_response(
        &self,
        err: &AuthGatewayError,
        protocol: Option<GatewayProtocol>,
    ) -> GatewayRouterResponse {
        let (status, err_type) = classify_gateway_error(err);
        let payload = match protocol {
            Some(proto) => ProtocolTranslator::encode_error(
                proto,
                err_type,
                &self.redactor.scrub_diagnostic_str(&err.to_string()),
                &self.redactor,
            ),
            None => json!({
                "error": {
                    "type": err_type,
                    "message": self.redactor.scrub_diagnostic_str(&err.to_string()),
                }
            }),
        };
        router_json(status, &payload, BTreeMap::new())
    }
}

fn outcome_actual_tokens(outcome: &GatewayUpstreamOutcome) -> Option<u64> {
    let usage = match outcome {
        GatewayUpstreamOutcome::Buffered(turn) => Some(&turn.usage),
        GatewayUpstreamOutcome::Stream(events) => events.iter().rev().find_map(|evt| match evt {
            ProviderEvent::Completed(turn) => Some(&turn.usage),
            ProviderEvent::UsageUpdate(usage) => Some(usage),
            _ => None,
        }),
    }?;
    Some(usage.input_tokens.saturating_add(usage.output_tokens))
}

pub(super) fn router_json(
    status: StatusCode,
    payload: &Value,
    headers: BTreeMap<String, String>,
) -> GatewayRouterResponse {
    let bytes = serde_json::to_vec(payload)
        .unwrap_or_else(|_| b"{\"error\":\"serialization_failed\"}".to_vec());
    GatewayRouterResponse {
        status,
        content_type: "application/json; charset=utf-8".to_owned(),
        headers,
        body: bytes,
        sse_frames: None,
    }
}

pub(super) fn classify_gateway_error(err: &AuthGatewayError) -> (StatusCode, &'static str) {
    match err {
        AuthGatewayError::InvalidArgument(_)
        | AuthGatewayError::ProtocolTranslation(_)
        | AuthGatewayError::OptionInjectionBlocked(_) => {
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        }
        AuthGatewayError::Unauthorized(_) | AuthGatewayError::RefreshGrantRevoked { .. } => {
            (StatusCode::UNAUTHORIZED, "authentication_error")
        }
        AuthGatewayError::Forbidden(_)
        | AuthGatewayError::BindPolicyDenied(_)
        | AuthGatewayError::UpstreamDenied(_) => (StatusCode::FORBIDDEN, "permission_error"),
        AuthGatewayError::RouteNotFound { .. } | AuthGatewayError::CredentialNotFound(_) => {
            (StatusCode::NOT_FOUND, "not_found_error")
        }
        AuthGatewayError::CredentialConflict(_) => (StatusCode::CONFLICT, "conflict_error"),
        AuthGatewayError::PayloadTooLarge { .. } => {
            (StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large")
        }
        AuthGatewayError::Timeout(_) => (StatusCode::REQUEST_TIMEOUT, "timeout_error"),
        AuthGatewayError::QuotaExceeded { .. }
        | AuthGatewayError::RefreshCooldownActive { .. }
        | AuthGatewayError::RefreshLimitExceeded { .. } => {
            (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error")
        }
        AuthGatewayError::ConnectionLimitReached { .. } => {
            (StatusCode::SERVICE_UNAVAILABLE, "overloaded_error")
        }
        AuthGatewayError::UpstreamHttp { status, .. } => {
            let code = status
                .and_then(|raw| StatusCode::from_u16(raw).ok())
                .unwrap_or(StatusCode::BAD_GATEWAY);
            (code, "upstream_error")
        }
        AuthGatewayError::RefreshFailed { .. } => (StatusCode::BAD_GATEWAY, "upstream_error"),
        AuthGatewayError::UnknownHostKey { .. }
        | AuthGatewayError::RevokedHostKey { .. }
        | AuthGatewayError::HostKeyMismatch { .. }
        | AuthGatewayError::ImportFailed(_)
        | AuthGatewayError::Store(_)
        | AuthGatewayError::Redaction(_)
        | AuthGatewayError::Io(_)
        | AuthGatewayError::Sdk(_) => (StatusCode::INTERNAL_SERVER_ERROR, "server_error"),
    }
}
