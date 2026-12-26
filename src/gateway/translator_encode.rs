//! Outbound wire response and Server-Sent Events encoding for `OpenAiChat`, `OpenAiResponses`,
//! `AnthropicMessages`, and `PiNativeStream` with mandatory `oms-redaction-kernel` scrubbing
//! (`CS-37`, `CS-55`).

use oms_contracts::{
    ContentBlock, ProviderEvent, ProviderFinishReason, ProviderTurnResult, ToolCallSpec,
};
use serde_json::{Value, json};

use crate::{
    error::AuthGatewayError, gateway::translator::GatewayProtocol, redaction::GatewayRedactor,
};

pub(super) fn encode_response(
    protocol: GatewayProtocol,
    turn: &ProviderTurnResult,
    requested_model: &str,
    response_id: &str,
    redactor: &GatewayRedactor,
) -> Value {
    match protocol {
        GatewayProtocol::OpenAiChat => {
            encode_openai_chat_response(turn, requested_model, response_id, redactor)
        }
        GatewayProtocol::OpenAiResponses => {
            encode_openai_responses_response(turn, requested_model, response_id, redactor)
        }
        GatewayProtocol::AnthropicMessages => {
            encode_anthropic_messages_response(turn, requested_model, response_id, redactor)
        }
        GatewayProtocol::PiNativeStream => encode_pi_native_response(turn, redactor),
    }
}

pub(super) fn encode_stream_events(
    protocol: GatewayProtocol,
    events: &[ProviderEvent],
    requested_model: &str,
    response_id: &str,
    redactor: &GatewayRedactor,
    max_sse_events: usize,
    max_sse_bytes: usize,
) -> Result<Vec<String>, AuthGatewayError> {
    if events.len() > max_sse_events {
        return Err(AuthGatewayError::PayloadTooLarge {
            limit_bytes: max_sse_bytes,
        });
    }
    let raw_frames = match protocol {
        GatewayProtocol::OpenAiChat => {
            encode_openai_chat_stream(events, requested_model, response_id, redactor)
        }
        GatewayProtocol::OpenAiResponses => {
            encode_openai_responses_stream(events, requested_model, response_id, redactor)
        }
        GatewayProtocol::AnthropicMessages => {
            encode_anthropic_messages_stream(events, requested_model, response_id, redactor)
        }
        GatewayProtocol::PiNativeStream => encode_pi_native_stream(events, redactor)?,
    };

    let mut total_bytes: usize = 0;
    let mut frames = Vec::with_capacity(raw_frames.len());
    for frame in raw_frames {
        let scrubbed = redactor.scrub_str(&frame);
        total_bytes =
            total_bytes
                .checked_add(scrubbed.len())
                .ok_or(AuthGatewayError::PayloadTooLarge {
                    limit_bytes: max_sse_bytes,
                })?;
        if total_bytes > max_sse_bytes {
            return Err(AuthGatewayError::PayloadTooLarge {
                limit_bytes: max_sse_bytes,
            });
        }
        frames.push(scrubbed);
    }
    Ok(frames)
}

fn collect_text_and_reasoning(
    turn: &ProviderTurnResult,
    redactor: &GatewayRedactor,
) -> (String, String, Vec<ToolCallSpec>) {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    for block in &turn.assistant_content {
        match block {
            ContentBlock::Text { text: chunk } => text.push_str(&redactor.scrub_str(chunk)),
            ContentBlock::Reasoning { text: chunk, .. } => {
                reasoning.push_str(&redactor.scrub_str(chunk));
            }
            ContentBlock::ToolCall(spec) => calls.push(spec.clone()),
            ContentBlock::ImageRef { .. }
            | ContentBlock::ToolResult(_)
            | ContentBlock::ArtifactRef { .. }
            | ContentBlock::Redacted { .. } => {}
        }
    }
    if calls.is_empty() && !turn.tool_calls.is_empty() {
        calls.extend(turn.tool_calls.iter().cloned());
    }
    (text, reasoning, calls)
}

fn call_wire_id(spec: &ToolCallSpec) -> String {
    spec.provider_call_id.as_ref().map_or_else(
        || format!("call_{}", spec.logical_call_id.as_u64()),
        |id| id.as_str().to_owned(),
    )
}

fn openai_finish_reason(reason: ProviderFinishReason) -> &'static str {
    match reason {
        ProviderFinishReason::Stop
        | ProviderFinishReason::Cancelled
        | ProviderFinishReason::Error => "stop",
        ProviderFinishReason::ToolCalls => "tool_calls",
        ProviderFinishReason::Length => "length",
        ProviderFinishReason::ContentFilter | ProviderFinishReason::Refusal => "content_filter",
    }
}

fn anthropic_stop_reason(reason: ProviderFinishReason) -> &'static str {
    match reason {
        ProviderFinishReason::Stop
        | ProviderFinishReason::Cancelled
        | ProviderFinishReason::Error => "end_turn",
        ProviderFinishReason::ToolCalls => "tool_use",
        ProviderFinishReason::Length => "max_tokens",
        ProviderFinishReason::ContentFilter | ProviderFinishReason::Refusal => "refusal",
    }
}

fn encode_openai_chat_response(
    turn: &ProviderTurnResult,
    requested_model: &str,
    response_id: &str,
    redactor: &GatewayRedactor,
) -> Value {
    let (text, reasoning, calls) = collect_text_and_reasoning(turn, redactor);
    let mut message = serde_json::Map::new();
    message.insert("role".to_owned(), Value::String("assistant".to_owned()));
    message.insert(
        "content".to_owned(),
        if text.is_empty() && !calls.is_empty() {
            Value::Null
        } else {
            Value::String(text)
        },
    );
    if !reasoning.is_empty() {
        message.insert("reasoning_content".to_owned(), Value::String(reasoning));
    }
    if !calls.is_empty() {
        let wire_calls: Vec<Value> = calls
            .iter()
            .map(|spec| {
                let args = redactor.scrub_str(&spec.arguments_json.to_string());
                json!({
                    "id": call_wire_id(spec),
                    "type": "function",
                    "function": {
                        "name": spec.tool_name,
                        "arguments": args,
                    }
                })
            })
            .collect();
        message.insert("tool_calls".to_owned(), Value::Array(wire_calls));
    }
    let total_tokens = turn
        .usage
        .input_tokens
        .saturating_add(turn.usage.output_tokens);
    json!({
        "id": format!("chatcmpl-{response_id}"),
        "object": "chat.completion",
        "model": requested_model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": openai_finish_reason(turn.finish_reason),
        }],
        "usage": {
            "prompt_tokens": turn.usage.input_tokens,
            "completion_tokens": turn.usage.output_tokens,
            "total_tokens": total_tokens,
        }
    })
}

fn encode_openai_responses_response(
    turn: &ProviderTurnResult,
    requested_model: &str,
    response_id: &str,
    redactor: &GatewayRedactor,
) -> Value {
    let (text, reasoning, calls) = collect_text_and_reasoning(turn, redactor);
    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "type": "reasoning",
            "id": format!("rs_{response_id}"),
            "summary": [{ "type": "summary_text", "text": reasoning }],
        }));
    }
    if !text.is_empty() {
        output.push(json!({
            "type": "message",
            "id": format!("msg_{response_id}"),
            "role": "assistant",
            "status": "completed",
            "content": [{ "type": "output_text", "text": text, "annotations": [] }],
        }));
    }
    for spec in &calls {
        let args = redactor.scrub_str(&spec.arguments_json.to_string());
        output.push(json!({
            "type": "function_call",
            "id": format!("fc_{}", spec.logical_call_id.as_u64()),
            "call_id": call_wire_id(spec),
            "name": spec.tool_name,
            "arguments": args,
            "status": "completed",
        }));
    }
    let total_tokens = turn
        .usage
        .input_tokens
        .saturating_add(turn.usage.output_tokens);
    json!({
        "id": format!("resp_{response_id}"),
        "object": "response",
        "status": "completed",
        "model": requested_model,
        "output": output,
        "usage": {
            "input_tokens": turn.usage.input_tokens,
            "output_tokens": turn.usage.output_tokens,
            "total_tokens": total_tokens,
        }
    })
}

fn encode_anthropic_messages_response(
    turn: &ProviderTurnResult,
    requested_model: &str,
    response_id: &str,
    redactor: &GatewayRedactor,
) -> Value {
    let (text, reasoning, calls) = collect_text_and_reasoning(turn, redactor);
    let mut content = Vec::new();
    if !reasoning.is_empty() {
        content.push(json!({
            "type": "thinking",
            "thinking": reasoning,
        }));
    }
    if !text.is_empty() {
        content.push(json!({
            "type": "text",
            "text": text,
        }));
    }
    for spec in &calls {
        let scrubbed_args_str = redactor.scrub_str(&spec.arguments_json.to_string());
        let scrubbed_args: Value =
            serde_json::from_str(&scrubbed_args_str).unwrap_or_else(|_| json!({}));
        content.push(json!({
            "type": "tool_use",
            "id": call_wire_id(spec),
            "name": spec.tool_name,
            "input": scrubbed_args,
        }));
    }
    json!({
        "id": format!("msg_{response_id}"),
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content,
        "stop_reason": anthropic_stop_reason(turn.finish_reason),
        "usage": {
            "input_tokens": turn.usage.input_tokens,
            "output_tokens": turn.usage.output_tokens,
            "cache_read_input_tokens": turn.usage.cached_input_tokens,
        }
    })
}

fn encode_pi_native_response(turn: &ProviderTurnResult, redactor: &GatewayRedactor) -> Value {
    let (text, reasoning, calls) = collect_text_and_reasoning(turn, redactor);
    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({ "type": "reasoning", "text": reasoning }));
    }
    if !text.is_empty() {
        blocks.push(json!({ "type": "text", "text": text }));
    }
    for spec in &calls {
        let scrubbed_args_str = redactor.scrub_str(&spec.arguments_json.to_string());
        let scrubbed_args: Value =
            serde_json::from_str(&scrubbed_args_str).unwrap_or_else(|_| json!({}));
        blocks.push(json!({
            "type": "tool_call",
            "id": call_wire_id(spec),
            "name": spec.tool_name,
            "arguments": scrubbed_args,
        }));
    }
    json!({
        "message": {
            "role": "assistant",
            "content": blocks,
            "finish_reason": turn.finish_reason,
            "usage": turn.usage,
        }
    })
}

fn encode_openai_chat_stream(
    events: &[ProviderEvent],
    requested_model: &str,
    response_id: &str,
    redactor: &GatewayRedactor,
) -> Vec<String> {
    let chunk_id = format!("chatcmpl-{response_id}");
    let mut frames = Vec::new();
    let mut tool_index: usize = 0;

    for event in events {
        match event {
            ProviderEvent::TextDelta { delta } => {
                let payload = json!({
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "model": requested_model,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": redactor.scrub_str(delta) },
                        "finish_reason": Value::Null,
                    }]
                });
                frames.push(format!("data: {payload}\n\n"));
            }
            ProviderEvent::ReasoningDelta { delta } => {
                let payload = json!({
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "model": requested_model,
                    "choices": [{
                        "index": 0,
                        "delta": { "reasoning_content": redactor.scrub_str(delta) },
                        "finish_reason": Value::Null,
                    }]
                });
                frames.push(format!("data: {payload}\n\n"));
            }
            ProviderEvent::ToolCallProposed(spec) => {
                let args = redactor.scrub_str(&spec.arguments_json.to_string());
                let payload = json!({
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "model": requested_model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": tool_index,
                                "id": call_wire_id(spec),
                                "type": "function",
                                "function": {
                                    "name": spec.tool_name,
                                    "arguments": args,
                                }
                            }]
                        },
                        "finish_reason": Value::Null,
                    }]
                });
                tool_index = tool_index.saturating_add(1);
                frames.push(format!("data: {payload}\n\n"));
            }
            ProviderEvent::ToolCallArgumentsDelta { delta_json, .. } => {
                let active_idx = tool_index.saturating_sub(1);
                let payload = json!({
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "model": requested_model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": active_idx,
                                "function": { "arguments": redactor.scrub_str(delta_json) }
                            }]
                        },
                        "finish_reason": Value::Null,
                    }]
                });
                frames.push(format!("data: {payload}\n\n"));
            }
            ProviderEvent::Completed(turn) => {
                let payload = json!({
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "model": requested_model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": openai_finish_reason(turn.finish_reason),
                    }],
                    "usage": {
                        "prompt_tokens": turn.usage.input_tokens,
                        "completion_tokens": turn.usage.output_tokens,
                        "total_tokens": turn.usage.input_tokens.saturating_add(turn.usage.output_tokens),
                    }
                });
                frames.push(format!("data: {payload}\n\n"));
            }
            ProviderEvent::RequestAcknowledged { .. }
            | ProviderEvent::UsageUpdate(_)
            | ProviderEvent::ReplayAttachmentProduced(_)
            | ProviderEvent::ContinuationUpdated(_)
            | ProviderEvent::RefusalDiagnostic { .. } => {}
        }
    }
    frames.push("data: [DONE]\n\n".to_owned());
    frames
}

fn encode_openai_responses_stream(
    events: &[ProviderEvent],
    requested_model: &str,
    response_id: &str,
    redactor: &GatewayRedactor,
) -> Vec<String> {
    let resp_id = format!("resp_{response_id}");
    let mut frames = vec![format!(
        "event: response.created\ndata: {}\n\n",
        json!({
            "type": "response.created",
            "response": { "id": resp_id, "object": "response", "status": "in_progress", "model": requested_model }
        })
    )];

    for event in events {
        match event {
            ProviderEvent::TextDelta { delta } => {
                let payload = json!({
                    "type": "response.output_text.delta",
                    "delta": redactor.scrub_str(delta),
                });
                frames.push(format!(
                    "event: response.output_text.delta\ndata: {payload}\n\n"
                ));
            }
            ProviderEvent::ReasoningDelta { delta } => {
                let payload = json!({
                    "type": "response.reasoning_summary_text.delta",
                    "delta": redactor.scrub_str(delta),
                });
                frames.push(format!(
                    "event: response.reasoning_summary_text.delta\ndata: {payload}\n\n"
                ));
            }
            ProviderEvent::ToolCallProposed(spec) => {
                let payload = json!({
                    "type": "response.output_item.added",
                    "item": {
                        "type": "function_call",
                        "call_id": call_wire_id(spec),
                        "name": spec.tool_name,
                        "arguments": redactor.scrub_str(&spec.arguments_json.to_string()),
                    }
                });
                frames.push(format!(
                    "event: response.output_item.added\ndata: {payload}\n\n"
                ));
            }
            ProviderEvent::ToolCallArgumentsDelta { delta_json, .. } => {
                let payload = json!({
                    "type": "response.function_call_arguments.delta",
                    "delta": redactor.scrub_str(delta_json),
                });
                frames.push(format!(
                    "event: response.function_call_arguments.delta\ndata: {payload}\n\n"
                ));
            }
            ProviderEvent::Completed(turn) => {
                let completed =
                    encode_openai_responses_response(turn, requested_model, response_id, redactor);
                let payload = json!({
                    "type": "response.completed",
                    "response": completed,
                });
                frames.push(format!("event: response.completed\ndata: {payload}\n\n"));
            }
            ProviderEvent::RequestAcknowledged { .. }
            | ProviderEvent::UsageUpdate(_)
            | ProviderEvent::ReplayAttachmentProduced(_)
            | ProviderEvent::ContinuationUpdated(_)
            | ProviderEvent::RefusalDiagnostic { .. } => {}
        }
    }
    frames
}

fn encode_anthropic_messages_stream(
    events: &[ProviderEvent],
    requested_model: &str,
    response_id: &str,
    redactor: &GatewayRedactor,
) -> Vec<String> {
    let msg_id = format!("msg_{response_id}");
    let mut frames = vec![format!(
        "event: message_start\ndata: {}\n\n",
        json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": requested_model,
                "content": [],
                "stop_reason": Value::Null,
            }
        })
    )];
    let mut block_index: usize = 0;
    let mut text_block_open = false;

    for event in events {
        match event {
            ProviderEvent::TextDelta { delta } => {
                if !text_block_open {
                    frames.push(format!(
                        "event: content_block_start\ndata: {}\n\n",
                        json!({
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": { "type": "text", "text": "" },
                        })
                    ));
                    text_block_open = true;
                }
                frames.push(format!(
                    "event: content_block_delta\ndata: {}\n\n",
                    json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": { "type": "text_delta", "text": redactor.scrub_str(delta) },
                    })
                ));
            }
            ProviderEvent::ReasoningDelta { delta } => {
                frames.push(format!(
                    "event: content_block_delta\ndata: {}\n\n",
                    json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": { "type": "thinking_delta", "thinking": redactor.scrub_str(delta) },
                    })
                ));
            }
            ProviderEvent::ToolCallProposed(spec) => {
                if text_block_open {
                    frames.push(format!(
                        "event: content_block_stop\ndata: {}\n\n",
                        json!({ "type": "content_block_stop", "index": block_index })
                    ));
                    block_index = block_index.saturating_add(1);
                    text_block_open = false;
                }
                let args = redactor.scrub_str(&spec.arguments_json.to_string());
                frames.push(format!(
                    "event: content_block_start\ndata: {}\n\n",
                    json!({
                        "type": "content_block_start",
                        "index": block_index,
                        "content_block": {
                            "type": "tool_use",
                            "id": call_wire_id(spec),
                            "name": spec.tool_name,
                            "input": {},
                        }
                    })
                ));
                frames.push(format!(
                    "event: content_block_delta\ndata: {}\n\n",
                    json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": { "type": "input_json_delta", "partial_json": args },
                    })
                ));
                frames.push(format!(
                    "event: content_block_stop\ndata: {}\n\n",
                    json!({ "type": "content_block_stop", "index": block_index })
                ));
                block_index = block_index.saturating_add(1);
            }
            ProviderEvent::Completed(turn) => {
                if text_block_open {
                    frames.push(format!(
                        "event: content_block_stop\ndata: {}\n\n",
                        json!({ "type": "content_block_stop", "index": block_index })
                    ));
                    text_block_open = false;
                }
                frames.push(format!(
                    "event: message_delta\ndata: {}\n\n",
                    json!({
                        "type": "message_delta",
                        "delta": { "stop_reason": anthropic_stop_reason(turn.finish_reason) },
                        "usage": { "output_tokens": turn.usage.output_tokens },
                    })
                ));
            }
            ProviderEvent::RequestAcknowledged { .. }
            | ProviderEvent::ToolCallArgumentsDelta { .. }
            | ProviderEvent::UsageUpdate(_)
            | ProviderEvent::ReplayAttachmentProduced(_)
            | ProviderEvent::ContinuationUpdated(_)
            | ProviderEvent::RefusalDiagnostic { .. } => {}
        }
    }
    frames.push("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_owned());
    frames
}

fn encode_pi_native_stream(
    events: &[ProviderEvent],
    redactor: &GatewayRedactor,
) -> Result<Vec<String>, AuthGatewayError> {
    let mut frames = vec![": keepalive\n\n".to_owned()];
    for event in events {
        let encoded = serde_json::to_string(event).map_err(|err| {
            AuthGatewayError::ProtocolTranslation(format!(
                "failed to encode pi-native event: {err}"
            ))
        })?;
        frames.push(format!("data: {}\n\n", redactor.scrub_str(&encoded)));
    }
    frames.push("data: [DONE]\n\n".to_owned());
    Ok(frames)
}
