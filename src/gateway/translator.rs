//! Multi-protocol gateway translator interface (`OpenAiChat`, `OpenAiResponses`,
//! `AnthropicMessages`, `PiNativeStream`) (`CS-34`, `CS-37`, `CS-55`).

use std::collections::BTreeMap;

use oms_contracts::{CanonicalMessage, ProviderEvent, ProviderTurnResult, ToolDescriptor};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use crate::{
    error::AuthGatewayError,
    gateway::{clients::GatewayRoute, translator_encode, translator_openai, translator_parse},
    redaction::GatewayRedactor,
};

/// Default maximum inbound protocol request body size (4 MiB, `CS-37`).
pub const DEFAULT_TRANSLATOR_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of messages accepted in one translated request (`CS-37`).
pub const MAX_TRANSLATED_MESSAGES: usize = 2_048;

/// Maximum number of tool descriptors accepted in one translated request (`CS-37`).
pub const MAX_TRANSLATED_TOOLS: usize = 256;

/// Supported auth-gateway wire protocols (excluding proprietary spotlight/systemone).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GatewayProtocol {
    /// `OpenAI` Chat Completions API (`POST /v1/chat/completions`).
    OpenAiChat,
    /// `OpenAI` Responses API (`POST /v1/responses`).
    OpenAiResponses,
    /// Anthropic Messages API (`POST /v1/messages`).
    AnthropicMessages,
    /// Pi-native canonical streaming API (`POST /v1/pi/stream`).
    PiNativeStream,
}

impl GatewayProtocol {
    /// Corresponding [`GatewayRoute`] for this protocol.
    pub const fn route(self) -> GatewayRoute {
        match self {
            Self::OpenAiChat => GatewayRoute::OpenAiChat,
            Self::OpenAiResponses => GatewayRoute::OpenAiResponses,
            Self::AnthropicMessages => GatewayRoute::AnthropicMessages,
            Self::PiNativeStream => GatewayRoute::PiNativeStream,
        }
    }

    /// Log/diagnostic label for this protocol.
    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenAiChat => "openai-chat",
            Self::OpenAiResponses => "openai-responses",
            Self::AnthropicMessages => "anthropic-messages",
            Self::PiNativeStream => "pi-native",
        }
    }
}

/// Normalized tool-choice directive parsed from any supported wire protocol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// Model decides whether to call tools.
    Auto,
    /// Tool calls disabled.
    None,
    /// Model must emit at least one tool call.
    Required,
    /// Force a specific named tool.
    Named(String),
}

/// Typed inference options extracted from an inbound foreign-wire request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CanonicalRequestOptions {
    /// Maximum output tokens requested.
    pub max_output_tokens: Option<u32>,
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// Nucleus sampling `top_p`.
    pub top_p: Option<f64>,
    /// Top-K sampling parameter (Anthropic).
    pub top_k: Option<u32>,
    /// Explicit stop sequences.
    pub stop_sequences: Vec<String>,
    /// Normalized tool choice.
    pub tool_choice: Option<ToolChoice>,
    /// Reasoning effort tier (e.g. `"low"`, `"medium"`, `"high"`).
    pub reasoning_effort: Option<String>,
    /// Explicit Anthropic thinking token budget.
    pub thinking_budget_tokens: Option<u32>,
    /// Explicit disable-reasoning flag.
    pub disable_reasoning: bool,
    /// Optional service tier hint (`"auto"`, `"flex"`, `"priority"`, etc.).
    pub service_tier: Option<String>,
    /// Optional client-provided prompt cache / session key.
    pub prompt_cache_key: Option<String>,
    /// Optional `OpenAI` Responses `previous_response_id`.
    pub previous_response_id: Option<String>,
    /// Strictly allow-listed passthrough headers (never includes auth headers).
    pub passthrough_headers: BTreeMap<String, String>,
}

/// Canonical OMS gateway request produced by [`ProtocolTranslator::parse_request`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalGatewayRequest {
    /// Source wire protocol.
    pub protocol: GatewayProtocol,
    /// Requested model identifier (`provider/id` or bare `id`).
    pub model_id: String,
    /// System prompt strings extracted from the request.
    pub system_prompts: Vec<String>,
    /// Canonical ordered conversation messages.
    pub messages: Vec<CanonicalMessage>,
    /// Declared tool schemas.
    pub tools: Vec<ToolDescriptor>,
    /// Whether the caller requested Server-Sent Events streaming.
    pub stream: bool,
    /// Stable per-conversation routing/cache session identifier.
    pub session_id: String,
    /// Normalized sampling, reasoning, routing, and allow-listed header options.
    pub options: CanonicalRequestOptions,
}

/// Stateless cross-protocol wire translator for `OpenAiChat`, `OpenAiResponses`,
/// `AnthropicMessages`, and `PiNativeStream`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProtocolTranslator;

impl ProtocolTranslator {
    /// Parse an inbound wire request body into a [`CanonicalGatewayRequest`].
    pub fn parse_request(
        protocol: GatewayProtocol,
        body_bytes: &[u8],
        headers: &BTreeMap<String, String>,
        max_body_bytes: usize,
        now_unix_ms: u64,
    ) -> Result<CanonicalGatewayRequest, AuthGatewayError> {
        if body_bytes.len() > max_body_bytes {
            return Err(AuthGatewayError::PayloadTooLarge {
                limit_bytes: max_body_bytes,
            });
        }
        let body: Value = serde_json::from_slice(body_bytes).map_err(|err| {
            AuthGatewayError::ProtocolTranslation(format!("invalid JSON body: {err}"))
        })?;
        let obj = body.as_object().ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation("request body must be a JSON object".to_owned())
        })?;

        let mut parsed = match protocol {
            GatewayProtocol::OpenAiChat => translator_openai::parse_openai_chat(obj, now_unix_ms)?,
            GatewayProtocol::OpenAiResponses => {
                translator_openai::parse_openai_responses(obj, now_unix_ms)?
            }
            GatewayProtocol::AnthropicMessages => {
                translator_parse::parse_anthropic_messages(obj, now_unix_ms)?
            }
            GatewayProtocol::PiNativeStream => translator_parse::parse_pi_native(obj, now_unix_ms)?,
        };

        parsed.options.passthrough_headers = translator_parse::filter_passthrough_headers(headers);
        if parsed.options.prompt_cache_key.is_none() {
            parsed.options.prompt_cache_key =
                translator_parse::resolve_prompt_cache_key(obj, headers);
        }
        parsed.session_id = parsed
            .options
            .prompt_cache_key
            .clone()
            .filter(|key| !key.trim().is_empty())
            .unwrap_or_else(|| {
                derive_session_id(&parsed.model_id, &parsed.system_prompts, &parsed.messages)
            });
        Ok(parsed)
    }

    /// Encode a completed [`ProviderTurnResult`] into the caller's target wire protocol JSON,
    /// scrubbing all text/reasoning/diagnostic fields through `oms-redaction-kernel` (`CS-55`).
    pub fn encode_response(
        protocol: GatewayProtocol,
        turn: &ProviderTurnResult,
        requested_model: &str,
        response_id: &str,
        redactor: &GatewayRedactor,
    ) -> Result<Value, AuthGatewayError> {
        Ok(translator_encode::encode_response(
            protocol,
            turn,
            requested_model,
            response_id,
            redactor,
        ))
    }

    /// Encode a sequence of canonical [`ProviderEvent`]s into wire-accurate SSE frames for
    /// `protocol`, scrubbing every frame through `oms-redaction-kernel` and enforcing bounded
    /// event/byte caps (`CS-37`, `CS-55`).
    pub fn encode_stream_events(
        protocol: GatewayProtocol,
        events: &[ProviderEvent],
        requested_model: &str,
        response_id: &str,
        redactor: &GatewayRedactor,
        max_sse_events: usize,
        max_sse_bytes: usize,
    ) -> Result<Vec<String>, AuthGatewayError> {
        translator_encode::encode_stream_events(
            protocol,
            events,
            requested_model,
            response_id,
            redactor,
            max_sse_events,
            max_sse_bytes,
        )
    }

    /// Encode a protocol-specific JSON error envelope with `oms-redaction-kernel` scrubbing.
    pub fn encode_error(
        protocol: GatewayProtocol,
        error_type: &str,
        message: &str,
        redactor: &GatewayRedactor,
    ) -> Value {
        let scrubbed = redactor.scrub_str(message);
        match protocol {
            GatewayProtocol::OpenAiChat | GatewayProtocol::OpenAiResponses => json!({
                "error": {
                    "message": scrubbed,
                    "type": error_type,
                }
            }),
            GatewayProtocol::AnthropicMessages => json!({
                "type": "error",
                "error": {
                    "type": error_type,
                    "message": scrubbed,
                }
            }),
            GatewayProtocol::PiNativeStream => json!({
                "error": {
                    "type": error_type,
                    "message": scrubbed,
                }
            }),
        }
    }
}

/// Derive a deterministic UUID-shaped cache/session identity from model, system prompts, and the
/// opening conversation message.
pub fn derive_session_id(
    model_id: &str,
    system_prompts: &[String],
    messages: &[CanonicalMessage],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(model_id.as_bytes());
    hasher.update(b"\0");
    for prompt in system_prompts {
        hasher.update(prompt.as_bytes());
        hasher.update(b"\0");
    }
    if let Some(first) = messages.first() {
        if let Ok(encoded) = serde_json::to_vec(&first.content) {
            hasher.update(&encoded);
        }
    }
    let digest = hasher.finalize();
    let hex_str = hex::encode(digest);
    let seg1 = hex_str.get(0..8).unwrap_or("00000000");
    let seg2 = hex_str.get(8..12).unwrap_or("0000");
    let seg3 = hex_str.get(12..16).unwrap_or("4000");
    let seg4 = hex_str.get(16..20).unwrap_or("8000");
    let seg5 = hex_str.get(20..32).unwrap_or("000000000000");
    format!("{seg1}-{seg2}-{seg3}-{seg4}-{seg5}")
}
