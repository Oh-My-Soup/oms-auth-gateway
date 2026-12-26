//! Inbound wire request parsers for `AnthropicMessages` and `PiNativeStream`, plus shared parser
//! helpers (`CS-34`, `CS-37`).

use std::collections::BTreeMap;

use oms_contracts::{
    ApprovalSeverity, CanonicalMessage, ContentBlock, ExecutionOwner, LogicalCallId, MessageRole,
    MountMode, ProviderCallId, SchedulingClass, SpeculationClass, ToolCallSpec, ToolDescriptor,
    ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use serde_json::{Map, Value, json};

use crate::{
    error::AuthGatewayError,
    gateway::translator::{
        CanonicalGatewayRequest, CanonicalRequestOptions, GatewayProtocol, MAX_TRANSLATED_MESSAGES,
        MAX_TRANSLATED_TOOLS, ToolChoice,
    },
};

pub(super) fn parse_anthropic_messages(
    obj: &Map<String, Value>,
    now_unix_ms: u64,
) -> Result<CanonicalGatewayRequest, AuthGatewayError> {
    let model_id = required_nonempty_str(obj, "model")?;
    let mut system_prompts = Vec::new();
    match obj.get("system") {
        Some(Value::String(text)) if !text.is_empty() => system_prompts.push(text.clone()),
        Some(Value::Array(blocks)) => {
            let joined = blocks
                .iter()
                .filter_map(|block| block.get("text").and_then(Value::as_str))
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n");
            if !joined.is_empty() {
                system_prompts.push(joined);
            }
        }
        _ => {}
    }

    let raw_messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation(
                "anthropic-messages: missing `messages` array".to_owned(),
            )
        })?;
    if raw_messages.len() > MAX_TRANSLATED_MESSAGES {
        return Err(AuthGatewayError::ProtocolTranslation(format!(
            "anthropic-messages: message count exceeds limit {MAX_TRANSLATED_MESSAGES}"
        )));
    }

    let mut messages = Vec::new();
    let mut next_entry_id: u64 = 1;
    let mut next_call_id: u64 = 1;

    for raw in raw_messages {
        let msg_obj = raw.as_object().ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation(
                "anthropic-messages: each message must be an object".to_owned(),
            )
        })?;
        let role = msg_obj.get("role").and_then(Value::as_str).ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation(
                "anthropic-messages: message missing string `role`".to_owned(),
            )
        })?;
        match role {
            "user" => parse_anthropic_user_msg(
                msg_obj.get("content"),
                &mut messages,
                &mut next_entry_id,
                &mut next_call_id,
                now_unix_ms,
            )?,
            "assistant" => parse_anthropic_assistant_msg(
                msg_obj.get("content"),
                &mut messages,
                &mut next_entry_id,
                &mut next_call_id,
                now_unix_ms,
            )?,
            other => {
                return Err(AuthGatewayError::ProtocolTranslation(format!(
                    "anthropic-messages: unsupported role `{other}`"
                )));
            }
        }
    }

    let tools = parse_anthropic_tools(obj.get("tools"))?;
    let thinking_obj = obj.get("thinking").and_then(Value::as_object);
    let disable_reasoning = thinking_obj
        .and_then(|think| think.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| kind == "disabled");
    let thinking_budget_tokens = thinking_obj
        .and_then(|think| think.get("budget_tokens"))
        .and_then(Value::as_u64)
        .and_then(|val| u32::try_from(val).ok());

    let options = CanonicalRequestOptions {
        max_output_tokens: obj
            .get("max_tokens")
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok()),
        temperature: obj.get("temperature").and_then(Value::as_f64),
        top_p: obj.get("top_p").and_then(Value::as_f64),
        top_k: obj
            .get("top_k")
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok()),
        stop_sequences: parse_stop_sequences(obj.get("stop_sequences")),
        tool_choice: parse_tool_choice(obj.get("tool_choice")),
        reasoning_effort: None,
        thinking_budget_tokens,
        disable_reasoning,
        service_tier: None,
        prompt_cache_key: None,
        previous_response_id: None,
        passthrough_headers: BTreeMap::new(),
    };

    Ok(CanonicalGatewayRequest {
        protocol: GatewayProtocol::AnthropicMessages,
        model_id,
        system_prompts,
        messages,
        tools,
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        session_id: String::new(),
        options,
    })
}

fn parse_anthropic_user_msg(
    content: Option<&Value>,
    messages: &mut Vec<CanonicalMessage>,
    next_entry_id: &mut u64,
    next_call_id: &mut u64,
    now_unix_ms: u64,
) -> Result<(), AuthGatewayError> {
    match content {
        Some(Value::String(text)) => push_canonical_message(
            messages,
            next_entry_id,
            MessageRole::User,
            vec![ContentBlock::Text { text: text.clone() }],
            now_unix_ms,
        ),
        Some(Value::Array(blocks)) => {
            let mut pending = Vec::new();
            for block in blocks {
                let Some(b_obj) = block.as_object() else {
                    continue;
                };
                match b_obj.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(text) = b_obj.get("text").and_then(Value::as_str) {
                            pending.push(ContentBlock::Text {
                                text: text.to_owned(),
                            });
                        }
                    }
                    Some("tool_result") => {
                        if !pending.is_empty() {
                            push_canonical_message(
                                messages,
                                next_entry_id,
                                MessageRole::User,
                                std::mem::take(&mut pending),
                                now_unix_ms,
                            )?;
                        }
                        let provider_call_id = parse_provider_call_id(b_obj.get("tool_use_id"))?;
                        let is_error = b_obj
                            .get("is_error")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let text = extract_text(b_obj.get("content"));
                        let outcome = if is_error {
                            ToolOutcome::Failed {
                                error_code: "tool_error".to_owned(),
                                message: text,
                                retryable: false,
                            }
                        } else {
                            ToolOutcome::Completed {
                                output: ToolOutput::text(text),
                            }
                        };
                        let logical_id = LogicalCallId::new(*next_call_id);
                        *next_call_id = next_call_id.saturating_add(1);
                        push_canonical_message(
                            messages,
                            next_entry_id,
                            MessageRole::Tool,
                            vec![ContentBlock::ToolResult(ToolResultBlock {
                                logical_call_id: logical_id,
                                provider_call_id,
                                provider_item_id: None,
                                tool_name: String::new(),
                                outcome,
                            })],
                            now_unix_ms,
                        )?;
                    }
                    _ => {}
                }
            }
            if !pending.is_empty() {
                push_canonical_message(
                    messages,
                    next_entry_id,
                    MessageRole::User,
                    pending,
                    now_unix_ms,
                )?;
            }
            Ok(())
        }
        _ => Err(AuthGatewayError::ProtocolTranslation(
            "anthropic-messages: user message missing valid `content`".to_owned(),
        )),
    }
}

fn parse_anthropic_assistant_msg(
    content: Option<&Value>,
    messages: &mut Vec<CanonicalMessage>,
    next_entry_id: &mut u64,
    next_call_id: &mut u64,
    now_unix_ms: u64,
) -> Result<(), AuthGatewayError> {
    let mut out_blocks = Vec::new();
    match content {
        Some(Value::String(text)) => out_blocks.push(ContentBlock::Text { text: text.clone() }),
        Some(Value::Array(blocks)) => {
            for block in blocks {
                let Some(b_obj) = block.as_object() else {
                    continue;
                };
                match b_obj.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(text) = b_obj.get("text").and_then(Value::as_str) {
                            out_blocks.push(ContentBlock::Text {
                                text: text.to_owned(),
                            });
                        }
                    }
                    Some("thinking") => {
                        if let Some(thinking) = b_obj.get("thinking").and_then(Value::as_str) {
                            out_blocks.push(ContentBlock::Reasoning {
                                text: thinking.to_owned(),
                                signature: b_obj
                                    .get("signature")
                                    .and_then(Value::as_str)
                                    .map(str::to_owned),
                            });
                        }
                    }
                    Some("tool_use") => {
                        let name = b_obj
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let provider_call_id = parse_provider_call_id(b_obj.get("id"))?;
                        let logical_id = LogicalCallId::new(*next_call_id);
                        *next_call_id = next_call_id.saturating_add(1);
                        out_blocks.push(ContentBlock::ToolCall(ToolCallSpec {
                            logical_call_id: logical_id,
                            provider_call_id,
                            provider_item_id: None,
                            execution_owner: ExecutionOwner::Host,
                            tool_name: name,
                            arguments_json: b_obj
                                .get("input")
                                .cloned()
                                .unwrap_or_else(|| json!({})),
                        }));
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    push_canonical_message(
        messages,
        next_entry_id,
        MessageRole::Assistant,
        out_blocks,
        now_unix_ms,
    )
}

pub(super) fn parse_pi_native(
    obj: &Map<String, Value>,
    now_unix_ms: u64,
) -> Result<CanonicalGatewayRequest, AuthGatewayError> {
    let model_id = obj
        .get("modelId")
        .or_else(|| obj.get("model_id"))
        .and_then(Value::as_str)
        .or_else(|| obj.get("model").and_then(Value::as_str))
        .or_else(|| {
            obj.get("model")
                .and_then(Value::as_object)
                .and_then(|nested| nested.get("id"))
                .and_then(Value::as_str)
        })
        .filter(|val| !val.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation(
                "pi-native: missing `modelId` (or `model.id`) field".to_owned(),
            )
        })?;

    let context = obj
        .get("context")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation("pi-native: missing `context` object".to_owned())
        })?;
    let system_prompts = context
        .get("systemPrompt")
        .or_else(|| context.get("system_prompt"))
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        });

    let raw_messages = context
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation(
                "pi-native: `context.messages` must be an array".to_owned(),
            )
        })?;
    if raw_messages.len() > MAX_TRANSLATED_MESSAGES {
        return Err(AuthGatewayError::ProtocolTranslation(format!(
            "pi-native: message count exceeds limit {MAX_TRANSLATED_MESSAGES}"
        )));
    }

    let mut messages = Vec::with_capacity(raw_messages.len());
    let mut next_entry_id: u64 = 1;
    for raw in raw_messages {
        if let Ok(canonical) = serde_json::from_value::<CanonicalMessage>(raw.clone()) {
            messages.push(canonical);
            next_entry_id = next_entry_id.saturating_add(1);
            continue;
        }
        let msg_obj = raw.as_object().ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation("pi-native: message must be an object".to_owned())
        })?;
        let role = match msg_obj
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
        {
            "system" => MessageRole::System,
            "developer" => MessageRole::Developer,
            "assistant" => MessageRole::Assistant,
            "tool" | "toolResult" => MessageRole::Tool,
            _ => MessageRole::User,
        };
        push_canonical_message(
            &mut messages,
            &mut next_entry_id,
            role,
            vec![ContentBlock::Text {
                text: extract_text(msg_obj.get("content")),
            }],
            now_unix_ms,
        )?;
    }

    let raw_opts = obj.get("options").and_then(Value::as_object);
    let options = CanonicalRequestOptions {
        max_output_tokens: raw_opts
            .and_then(|opts| {
                opts.get("maxTokens")
                    .or_else(|| opts.get("max_output_tokens"))
            })
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok()),
        temperature: raw_opts
            .and_then(|opts| opts.get("temperature"))
            .and_then(Value::as_f64),
        top_p: raw_opts
            .and_then(|opts| opts.get("topP").or_else(|| opts.get("top_p")))
            .and_then(Value::as_f64),
        top_k: raw_opts
            .and_then(|opts| opts.get("topK").or_else(|| opts.get("top_k")))
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok()),
        stop_sequences: raw_opts
            .and_then(|opts| {
                opts.get("stopSequences")
                    .or_else(|| opts.get("stop_sequences"))
            })
            .map_or_default(|val| parse_stop_sequences(Some(val))),
        tool_choice: raw_opts.and_then(|opts| parse_tool_choice(opts.get("toolChoice"))),
        reasoning_effort: raw_opts
            .and_then(|opts| opts.get("reasoning"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        thinking_budget_tokens: None,
        disable_reasoning: raw_opts
            .and_then(|opts| opts.get("disableReasoning"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        service_tier: raw_opts
            .and_then(|opts| opts.get("serviceTier"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        prompt_cache_key: raw_opts
            .and_then(|opts| opts.get("sessionId").or_else(|| opts.get("promptCacheKey")))
            .and_then(Value::as_str)
            .map(str::to_owned),
        previous_response_id: None,
        passthrough_headers: BTreeMap::new(),
    };

    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(true);
    Ok(CanonicalGatewayRequest {
        protocol: GatewayProtocol::PiNativeStream,
        model_id,
        system_prompts,
        messages,
        tools: Vec::new(),
        stream,
        session_id: String::new(),
        options,
    })
}

pub(super) fn filter_passthrough_headers(
    headers: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (key, val) in headers {
        if val.is_empty() {
            continue;
        }
        let lower = key.to_ascii_lowercase();
        let allowed = matches!(
            lower.as_str(),
            "anthropic-beta"
                | "anthropic-version"
                | "anthropic-user-profile-id"
                | "openai-organization"
                | "openai-project"
                | "openai-beta"
                | "x-prompt-cache-key"
                | "x-session-id"
                | "x-conversation-id"
        ) || lower.starts_with("x-stainless-");
        if allowed {
            out.insert(lower, val.clone());
        }
    }
    out
}

pub(super) fn resolve_prompt_cache_key(
    body: &Map<String, Value>,
    headers: &BTreeMap<String, String>,
) -> Option<String> {
    if let Some(direct) = body
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .filter(|val| !val.is_empty())
    {
        return Some(direct.to_owned());
    }
    if let Some(meta) = body.get("metadata").and_then(Value::as_object) {
        for key in ["prompt_cache_key", "session_id", "conversation_id"] {
            if let Some(val) = meta
                .get(key)
                .and_then(Value::as_str)
                .filter(|item| !item.is_empty())
            {
                return Some(val.to_owned());
            }
        }
    }
    for header_name in [
        "x-prompt-cache-key",
        "x-claude-code-session-id",
        "x-session-affinity",
        "session-id",
        "x-session-id",
        "x-conversation-id",
    ] {
        for (key, val) in headers {
            if key.eq_ignore_ascii_case(header_name) && !val.trim().is_empty() {
                return Some(val.trim().to_owned());
            }
        }
    }
    None
}

pub(super) fn push_canonical_message(
    messages: &mut Vec<CanonicalMessage>,
    next_entry_id: &mut u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
    created_at_unix_ms: u64,
) -> Result<(), AuthGatewayError> {
    let entry_id = *next_entry_id;
    let parent_entry_id = entry_id.checked_sub(1).filter(|&prev| prev > 0);
    *next_entry_id = entry_id.checked_add(1).ok_or_else(|| {
        AuthGatewayError::ProtocolTranslation("message entry id overflow".to_owned())
    })?;
    messages.push(CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::initial(),
        role,
        content,
        created_at_unix_ms,
        injection_receipts: Vec::new(),
    });
    Ok(())
}

pub(super) fn required_nonempty_str(
    obj: &Map<String, Value>,
    field: &str,
) -> Result<String, AuthGatewayError> {
    obj.get(field)
        .and_then(Value::as_str)
        .filter(|val| !val.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation(format!("missing non-empty `{field}` field"))
        })
}

pub(super) fn parse_provider_call_id(
    value: Option<&Value>,
) -> Result<Option<ProviderCallId>, AuthGatewayError> {
    value
        .and_then(Value::as_str)
        .filter(|val| !val.is_empty())
        .map(|val| ProviderCallId::new(val.to_owned()))
        .transpose()
        .map_err(|err| {
            AuthGatewayError::ProtocolTranslation(format!("invalid tool call id: {err}"))
        })
}

pub(super) fn parse_json_or_string(value: Option<&Value>) -> Value {
    match value {
        Some(Value::String(raw_args)) => serde_json::from_str::<Value>(raw_args)
            .unwrap_or_else(|_| Value::String(raw_args.clone())),
        Some(other) => other.clone(),
        None => json!({}),
    }
}

pub(super) fn extract_text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    out.push_str(text);
                }
            }
            out
        }
        _ => String::new(),
    }
}

pub(super) fn parse_stop_sequences(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::String(single)) if !single.is_empty() => vec![single.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .filter(|item| !item.is_empty())
            .take(16)
            .map(str::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

pub(super) fn parse_tool_choice(value: Option<&Value>) -> Option<ToolChoice> {
    match value? {
        Value::String(val) => match val.as_str() {
            "auto" => Some(ToolChoice::Auto),
            "none" => Some(ToolChoice::None),
            "required" | "any" => Some(ToolChoice::Required),
            _ => None,
        },
        Value::Object(map) => match map.get("type").and_then(Value::as_str) {
            Some("auto") => Some(ToolChoice::Auto),
            Some("none") => Some(ToolChoice::None),
            Some("any" | "required") => Some(ToolChoice::Required),
            Some("tool" | "function") => map
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| {
                    map.get("function")
                        .and_then(Value::as_object)
                        .and_then(|func| func.get("name"))
                        .and_then(Value::as_str)
                })
                .map(|name| ToolChoice::Named(name.to_owned())),
            _ => None,
        },
        _ => None,
    }
}

fn parse_anthropic_tools(value: Option<&Value>) -> Result<Vec<ToolDescriptor>, AuthGatewayError> {
    let Some(arr) = value.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    if arr.len() > MAX_TRANSLATED_TOOLS {
        return Err(AuthGatewayError::ProtocolTranslation(format!(
            "tool count exceeds limit {MAX_TRANSLATED_TOOLS}"
        )));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = obj
            .get("input_schema")
            .cloned()
            .unwrap_or_else(|| json!({ "type": "object" }));
        out.push(make_gateway_tool_descriptor(name, description, parameters));
    }
    Ok(out)
}

pub(super) fn make_gateway_tool_descriptor(
    name: &str,
    description: String,
    input_schema_json: Value,
) -> ToolDescriptor {
    ToolDescriptor {
        tool_id: name.to_owned(),
        description,
        input_schema_json,
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}
