//! Inbound wire request parsers for `OpenAI` Chat Completions and `OpenAI` Responses (`CS-34`,
//! `CS-37`).

use std::collections::BTreeMap;

use oms_contracts::{
    ContentBlock, ExecutionOwner, LogicalCallId, MessageRole, ToolCallSpec, ToolDescriptor,
    ToolOutcome, ToolOutput, ToolResultBlock,
};
use serde_json::{Map, Value, json};

use crate::{
    error::AuthGatewayError,
    gateway::{
        translator::{
            CanonicalGatewayRequest, CanonicalRequestOptions, GatewayProtocol,
            MAX_TRANSLATED_MESSAGES, MAX_TRANSLATED_TOOLS,
        },
        translator_parse::{
            extract_text, make_gateway_tool_descriptor, parse_json_or_string,
            parse_provider_call_id, parse_stop_sequences, parse_tool_choice,
            push_canonical_message, required_nonempty_str,
        },
    },
};

pub(super) fn parse_openai_chat(
    obj: &Map<String, Value>,
    now_unix_ms: u64,
) -> Result<CanonicalGatewayRequest, AuthGatewayError> {
    if obj.contains_key("prompt_cache_options") || obj.contains_key("prompt_cache_breakpoint") {
        return Err(AuthGatewayError::ProtocolTranslation(
            "openai-chat: prompt_cache_options and prompt_cache_breakpoint are unsupported; use /v1/pi/stream"
                .to_owned(),
        ));
    }
    let model_id = required_nonempty_str(obj, "model")?;
    let raw_messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation(
                "openai-chat: missing `messages` array".to_owned(),
            )
        })?;
    if raw_messages.len() > MAX_TRANSLATED_MESSAGES {
        return Err(AuthGatewayError::ProtocolTranslation(format!(
            "openai-chat: message count exceeds limit {MAX_TRANSLATED_MESSAGES}"
        )));
    }

    let mut system_prompts = Vec::new();
    let mut messages = Vec::new();
    let mut tool_names_by_id: BTreeMap<String, String> = BTreeMap::new();
    let mut next_entry_id: u64 = 1;
    let mut next_call_id: u64 = 1;

    for raw in raw_messages {
        let msg_obj = raw.as_object().ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation(
                "openai-chat: each message must be an object".to_owned(),
            )
        })?;
        let role = msg_obj.get("role").and_then(Value::as_str).ok_or_else(|| {
            AuthGatewayError::ProtocolTranslation(
                "openai-chat: message missing string `role`".to_owned(),
            )
        })?;
        match role {
            "system" => {
                let text = extract_text(msg_obj.get("content"));
                if !text.is_empty() {
                    system_prompts.push(text);
                }
            }
            "developer" => push_canonical_message(
                &mut messages,
                &mut next_entry_id,
                MessageRole::Developer,
                vec![ContentBlock::Text {
                    text: extract_text(msg_obj.get("content")),
                }],
                now_unix_ms,
            )?,
            "user" => push_canonical_message(
                &mut messages,
                &mut next_entry_id,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: extract_text(msg_obj.get("content")),
                }],
                now_unix_ms,
            )?,
            "assistant" => {
                let mut blocks = Vec::new();
                if let Some(reasoning) = msg_obj.get("reasoning_content").and_then(Value::as_str) {
                    if !reasoning.is_empty() {
                        blocks.push(ContentBlock::Reasoning {
                            text: reasoning.to_owned(),
                            signature: None,
                        });
                    }
                }
                let text = extract_text(msg_obj.get("content"));
                if !text.is_empty() {
                    blocks.push(ContentBlock::Text { text });
                }
                if let Some(calls) = msg_obj.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        let Some(call_obj) = call.as_object() else {
                            continue;
                        };
                        let Some(func) = call_obj.get("function").and_then(Value::as_object) else {
                            continue;
                        };
                        let name = func
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let provider_call_id = parse_provider_call_id(call_obj.get("id"))?;
                        if let Some(ref cid) = provider_call_id {
                            tool_names_by_id.insert(cid.as_str().to_owned(), name.clone());
                        }
                        let args_val = parse_json_or_string(func.get("arguments"));
                        let logical_id = LogicalCallId::new(next_call_id);
                        next_call_id = next_call_id.saturating_add(1);
                        blocks.push(ContentBlock::ToolCall(ToolCallSpec {
                            logical_call_id: logical_id,
                            provider_call_id,
                            provider_item_id: None,
                            execution_owner: ExecutionOwner::Host,
                            tool_name: name,
                            arguments_json: args_val,
                        }));
                    }
                }
                push_canonical_message(
                    &mut messages,
                    &mut next_entry_id,
                    MessageRole::Assistant,
                    blocks,
                    now_unix_ms,
                )?;
            }
            "tool" => {
                let provider_call_id = parse_provider_call_id(msg_obj.get("tool_call_id"))?;
                let tool_name = msg_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or_else(|| {
                        provider_call_id
                            .as_ref()
                            .and_then(|cid| tool_names_by_id.get(cid.as_str()).cloned())
                    })
                    .unwrap_or_default();
                let logical_id = LogicalCallId::new(next_call_id);
                next_call_id = next_call_id.saturating_add(1);
                push_canonical_message(
                    &mut messages,
                    &mut next_entry_id,
                    MessageRole::Tool,
                    vec![ContentBlock::ToolResult(ToolResultBlock {
                        logical_call_id: logical_id,
                        provider_call_id,
                        provider_item_id: None,
                        tool_name,
                        outcome: ToolOutcome::Completed {
                            output: ToolOutput::text(extract_text(msg_obj.get("content"))),
                        },
                    })],
                    now_unix_ms,
                )?;
            }
            other => {
                return Err(AuthGatewayError::ProtocolTranslation(format!(
                    "openai-chat: unsupported message role `{other}`"
                )));
            }
        }
    }

    let tools = parse_openai_tools(obj.get("tools"))?;
    let max_output_tokens = obj
        .get("max_completion_tokens")
        .or_else(|| obj.get("max_tokens"))
        .and_then(Value::as_u64)
        .and_then(|val| u32::try_from(val).ok());
    let reasoning_effort = obj
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .filter(|val| *val != "none")
        .map(str::to_owned);
    let disable_reasoning = obj
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .is_some_and(|val| val == "none");

    let options = CanonicalRequestOptions {
        max_output_tokens,
        temperature: obj.get("temperature").and_then(Value::as_f64),
        top_p: obj.get("top_p").and_then(Value::as_f64),
        top_k: None,
        stop_sequences: parse_stop_sequences(obj.get("stop")),
        tool_choice: parse_tool_choice(obj.get("tool_choice")),
        reasoning_effort,
        thinking_budget_tokens: None,
        disable_reasoning,
        service_tier: obj
            .get("service_tier")
            .and_then(Value::as_str)
            .map(str::to_owned),
        prompt_cache_key: obj
            .get("prompt_cache_key")
            .and_then(Value::as_str)
            .map(str::to_owned),
        previous_response_id: None,
        passthrough_headers: BTreeMap::new(),
    };

    Ok(CanonicalGatewayRequest {
        protocol: GatewayProtocol::OpenAiChat,
        model_id,
        system_prompts,
        messages,
        tools,
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        session_id: String::new(),
        options,
    })
}

pub(super) fn parse_openai_responses(
    obj: &Map<String, Value>,
    now_unix_ms: u64,
) -> Result<CanonicalGatewayRequest, AuthGatewayError> {
    if obj.contains_key("prompt_cache_options") || obj.contains_key("prompt_cache_breakpoint") {
        return Err(AuthGatewayError::ProtocolTranslation(
            "openai-responses: prompt_cache_options and prompt_cache_breakpoint are unsupported"
                .to_owned(),
        ));
    }
    let model_id = required_nonempty_str(obj, "model")?;
    let mut system_prompts = Vec::new();
    if let Some(instructions) = obj.get("instructions").and_then(Value::as_str) {
        if !instructions.is_empty() {
            system_prompts.push(instructions.to_owned());
        }
    }

    let mut messages = Vec::new();
    let mut next_entry_id: u64 = 1;
    let mut next_call_id: u64 = 1;

    match obj.get("input") {
        Some(Value::String(text)) => push_canonical_message(
            &mut messages,
            &mut next_entry_id,
            MessageRole::User,
            vec![ContentBlock::Text { text: text.clone() }],
            now_unix_ms,
        )?,
        Some(Value::Array(items)) => {
            if items.len() > MAX_TRANSLATED_MESSAGES {
                return Err(AuthGatewayError::ProtocolTranslation(format!(
                    "openai-responses: input item count exceeds limit {MAX_TRANSLATED_MESSAGES}"
                )));
            }
            for item in items {
                let item_obj = item.as_object().ok_or_else(|| {
                    AuthGatewayError::ProtocolTranslation(
                        "openai-responses: input item must be an object".to_owned(),
                    )
                })?;
                let item_type = item_obj
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("message");
                match item_type {
                    "message" => {
                        let role_str = item_obj
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("user");
                        let text = extract_text(item_obj.get("content"));
                        match role_str {
                            "system" => {
                                if !text.is_empty() {
                                    system_prompts.push(text);
                                }
                            }
                            "developer" => push_canonical_message(
                                &mut messages,
                                &mut next_entry_id,
                                MessageRole::Developer,
                                vec![ContentBlock::Text { text }],
                                now_unix_ms,
                            )?,
                            "assistant" => push_canonical_message(
                                &mut messages,
                                &mut next_entry_id,
                                MessageRole::Assistant,
                                vec![ContentBlock::Text { text }],
                                now_unix_ms,
                            )?,
                            _ => push_canonical_message(
                                &mut messages,
                                &mut next_entry_id,
                                MessageRole::User,
                                vec![ContentBlock::Text { text }],
                                now_unix_ms,
                            )?,
                        }
                    }
                    "function_call" => {
                        let name = item_obj
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let provider_call_id = parse_provider_call_id(item_obj.get("call_id"))?;
                        let logical_id = LogicalCallId::new(next_call_id);
                        next_call_id = next_call_id.saturating_add(1);
                        push_canonical_message(
                            &mut messages,
                            &mut next_entry_id,
                            MessageRole::Assistant,
                            vec![ContentBlock::ToolCall(ToolCallSpec {
                                logical_call_id: logical_id,
                                provider_call_id,
                                provider_item_id: None,
                                execution_owner: ExecutionOwner::Host,
                                tool_name: name,
                                arguments_json: parse_json_or_string(item_obj.get("arguments")),
                            })],
                            now_unix_ms,
                        )?;
                    }
                    "function_call_output" => {
                        let provider_call_id = parse_provider_call_id(item_obj.get("call_id"))?;
                        let logical_id = LogicalCallId::new(next_call_id);
                        next_call_id = next_call_id.saturating_add(1);
                        push_canonical_message(
                            &mut messages,
                            &mut next_entry_id,
                            MessageRole::Tool,
                            vec![ContentBlock::ToolResult(ToolResultBlock {
                                logical_call_id: logical_id,
                                provider_call_id,
                                provider_item_id: None,
                                tool_name: String::new(),
                                outcome: ToolOutcome::Completed {
                                    output: ToolOutput::text(extract_text(item_obj.get("output"))),
                                },
                            })],
                            now_unix_ms,
                        )?;
                    }
                    "reasoning" => {
                        let summary_text = item_obj
                            .get("summary")
                            .and_then(Value::as_array)
                            .map_or_default(|arr| {
                                arr.iter()
                                    .filter_map(|part| part.get("text").and_then(Value::as_str))
                                    .collect::<String>()
                            });
                        if !summary_text.is_empty() {
                            push_canonical_message(
                                &mut messages,
                                &mut next_entry_id,
                                MessageRole::Assistant,
                                vec![ContentBlock::Reasoning {
                                    text: summary_text,
                                    signature: None,
                                }],
                                now_unix_ms,
                            )?;
                        }
                    }
                    other => {
                        return Err(AuthGatewayError::ProtocolTranslation(format!(
                            "openai-responses: unsupported input item type `{other}`"
                        )));
                    }
                }
            }
        }
        None => {
            return Err(AuthGatewayError::ProtocolTranslation(
                "openai-responses: missing `input` field".to_owned(),
            ));
        }
        Some(_) => {
            return Err(AuthGatewayError::ProtocolTranslation(
                "openai-responses: `input` must be a string or array".to_owned(),
            ));
        }
    }

    let tools = parse_responses_tools(obj.get("tools"))?;
    let reasoning_effort = obj
        .get("reasoning")
        .and_then(Value::as_object)
        .and_then(|sub| sub.get("effort"))
        .and_then(Value::as_str)
        .map(str::to_owned);

    let options = CanonicalRequestOptions {
        max_output_tokens: obj
            .get("max_output_tokens")
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok()),
        temperature: obj.get("temperature").and_then(Value::as_f64),
        top_p: obj.get("top_p").and_then(Value::as_f64),
        top_k: None,
        stop_sequences: Vec::new(),
        tool_choice: parse_tool_choice(obj.get("tool_choice")),
        reasoning_effort,
        thinking_budget_tokens: None,
        disable_reasoning: false,
        service_tier: obj
            .get("service_tier")
            .and_then(Value::as_str)
            .map(str::to_owned),
        prompt_cache_key: obj
            .get("prompt_cache_key")
            .and_then(Value::as_str)
            .map(str::to_owned),
        previous_response_id: obj
            .get("previous_response_id")
            .and_then(Value::as_str)
            .map(str::to_owned),
        passthrough_headers: BTreeMap::new(),
    };

    Ok(CanonicalGatewayRequest {
        protocol: GatewayProtocol::OpenAiResponses,
        model_id,
        system_prompts,
        messages,
        tools,
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        session_id: String::new(),
        options,
    })
}

fn parse_openai_tools(value: Option<&Value>) -> Result<Vec<ToolDescriptor>, AuthGatewayError> {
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
        let Some(func) = item.get("function").and_then(Value::as_object) else {
            continue;
        };
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = func
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = func
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({ "type": "object" }));
        out.push(make_gateway_tool_descriptor(name, description, parameters));
    }
    Ok(out)
}

fn parse_responses_tools(value: Option<&Value>) -> Result<Vec<ToolDescriptor>, AuthGatewayError> {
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
        if obj.get("type").and_then(Value::as_str) != Some("function") {
            continue;
        }
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = obj
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({ "type": "object" }));
        out.push(make_gateway_tool_descriptor(name, description, parameters));
    }
    Ok(out)
}
