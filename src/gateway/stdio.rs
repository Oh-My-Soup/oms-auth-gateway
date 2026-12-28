//! Newline-delimited JSON (`JSONL`) stdio transport serving [`AuthGatewayRouter`] for parent
//! processes running the auth gateway as a sidecar child (`oms auth-gateway stdio`, `CS-37`,
//! `CS-55`).
//!
//! Protocol contract:
//! - Emits an initial readiness line `{"ready":true,"version":"..."}`.
//! - Reads one JSON request object per line with strict pre-allocation line length capping
//!   (`max_line_bytes`), answering `413 payload_too_large` for oversized frames.
//! - Executes requests concurrently up to `max_in_flight`, answering in completion order with
//!   matched opaque `id` (string or integer).
//! - Drains all in-flight requests cleanly on EOF before returning.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt as _, AsyncWrite, AsyncWriteExt as _},
    sync::{Mutex, Semaphore},
    task::JoinSet,
};

use crate::{
    error::AuthGatewayError,
    gateway::{
        clients::AuthenticatedClient,
        router::{AuthGatewayRouter, GatewayRouterResponse},
    },
};

/// Default maximum byte length of one inbound JSONL stdio request line (4 MiB, `CS-37`).
pub const DEFAULT_STDIO_MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Default maximum concurrent in-flight stdio requests (`CS-37`).
pub const DEFAULT_STDIO_MAX_IN_FLIGHT: usize = 32;

/// Configuration for [`StdioGatewayTransport`].
#[derive(Debug, Clone)]
pub struct StdioTransportConfig {
    /// Version reported on the initial `{"ready": true, "version": "..."}` line.
    pub version: String,
    /// Hard byte cap enforced while reading each newline-delimited JSON line (`CS-37`).
    pub max_line_bytes: usize,
    /// Maximum concurrent in-flight requests (`CS-37`).
    pub max_in_flight: usize,
    /// Per-request execution timeout (`CS-37`).
    pub request_timeout: Duration,
}

impl Default for StdioTransportConfig {
    fn default() -> Self {
        Self {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            max_line_bytes: DEFAULT_STDIO_MAX_LINE_BYTES,
            max_in_flight: DEFAULT_STDIO_MAX_IN_FLIGHT,
            request_timeout: Duration::from_secs(60),
        }
    }
}

/// Decoded inbound JSONL stdio request frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StdioRequestFrame {
    /// Opaque request correlation ID (string or integer).
    pub id: Value,
    /// Optional HTTP method (defaults to `POST` when `body` is present, else `GET`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Absolute gateway route path (e.g. `"/v1/chat/completions"`).
    pub path: String,
    /// Optional JSON request body.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
    /// Optional non-secret request headers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
}

/// Encoded outbound JSONL stdio response frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StdioResponseFrame {
    /// Echoed request correlation ID (`null` when the inbound line lacked a usable `id`).
    pub id: Value,
    /// HTTP-equivalent status code.
    pub status: u16,
    /// JSON value, UTF-8 text/SSE string, or base64 binary string.
    pub body: Value,
    /// Set to `"base64"` only for binary responses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<String>,
}

/// Bounded JSONL stdio transport driving an [`AuthGatewayRouter`].
#[derive(Debug)]
pub struct StdioGatewayTransport {
    config: StdioTransportConfig,
    router: Arc<AuthGatewayRouter>,
}

impl StdioGatewayTransport {
    /// Construct a new [`StdioGatewayTransport`].
    pub const fn new(config: StdioTransportConfig, router: Arc<AuthGatewayRouter>) -> Self {
        Self { config, router }
    }

    /// Serve requests from `reader` and write JSON lines to `writer` until EOF and all in-flight
    /// requests complete.
    pub async fn serve<R, W>(
        &self,
        mut reader: R,
        writer: W,
        caller: AuthenticatedClient,
    ) -> Result<(), AuthGatewayError>
    where
        R: AsyncBufRead + Unpin,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        if self.config.max_line_bytes == 0 || self.config.max_in_flight == 0 {
            return Err(AuthGatewayError::InvalidArgument(
                "stdio transport max_line_bytes and max_in_flight must be > 0".to_owned(),
            ));
        }

        let shared_writer = Arc::new(Mutex::new(writer));
        write_json_line(
            &shared_writer,
            &json!({ "ready": true, "version": self.config.version }),
        )
        .await?;

        let permits = Arc::new(Semaphore::new(self.config.max_in_flight));
        let mut tasks = JoinSet::new();

        loop {
            reap_completed_tasks(&mut tasks)?;
            match read_bounded_line(&mut reader, self.config.max_line_bytes).await? {
                LineReadOutcome::Eof => break,
                LineReadOutcome::TooLong => {
                    let frame = StdioResponseFrame {
                        id: Value::Null,
                        status: 413,
                        body: json!({
                            "error": "payload_too_large",
                            "message": format!(
                                "stdio request line exceeds limit of {} bytes",
                                self.config.max_line_bytes
                            )
                        }),
                        encoding: None,
                    };
                    write_response_frame(&shared_writer, &frame).await?;
                }
                LineReadOutcome::Line(raw_bytes) => {
                    let Ok(text) = String::from_utf8(raw_bytes) else {
                        let frame = invalid_request_frame(Value::Null, "line is not valid UTF-8");
                        write_response_frame(&shared_writer, &frame).await?;
                        continue;
                    };
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let parsed = match parse_stdio_request(trimmed) {
                        Ok(req) => req,
                        Err(err_frame) => {
                            write_response_frame(&shared_writer, &err_frame).await?;
                            continue;
                        }
                    };

                    let permit = Arc::clone(&permits).acquire_owned().await.map_err(|_| {
                        AuthGatewayError::Io("stdio concurrency semaphore closed".to_owned())
                    })?;
                    reap_completed_tasks(&mut tasks)?;
                    let router = Arc::clone(&self.router);
                    let out_writer = Arc::clone(&shared_writer);
                    let req_caller = caller.clone();
                    let timeout = self.config.request_timeout;

                    tasks.spawn(async move {
                        let _permit = permit;
                        let method = parsed.method.unwrap_or_else(|| {
                            if parsed.body.is_some() {
                                "POST".to_owned()
                            } else {
                                "GET".to_owned()
                            }
                        });
                        let body_bytes = match &parsed.body {
                            Some(val) => serde_json::to_vec(val).unwrap_or_default(),
                            None => Vec::new(),
                        };
                        let route_output = tokio::time::timeout(
                            timeout,
                            router.route(
                                &method,
                                &parsed.path,
                                &parsed.headers,
                                &body_bytes,
                                &req_caller,
                            ),
                        )
                        .await;
                        let response_frame = match route_output {
                            Ok(resp) => encode_stdio_response(parsed.id, &resp),
                            Err(_) => StdioResponseFrame {
                                id: parsed.id,
                                status: 408,
                                body: json!({
                                    "error": {
                                        "type": "timeout_error",
                                        "message": format!(
                                            "stdio request timed out after {}ms",
                                            timeout.as_millis()
                                        )
                                    }
                                }),
                                encoding: None,
                            },
                        };
                        write_response_frame(&out_writer, &response_frame).await
                    });
                }
            }
        }

        while let Some(joined) = tasks.join_next().await {
            handle_joined_stdio_task(joined)?;
        }
        Ok(())
    }
}

fn reap_completed_tasks(
    tasks: &mut JoinSet<Result<(), AuthGatewayError>>,
) -> Result<(), AuthGatewayError> {
    while let Some(joined) = tasks.try_join_next() {
        handle_joined_stdio_task(joined)?;
    }
    Ok(())
}

fn handle_joined_stdio_task(
    joined: Result<Result<(), AuthGatewayError>, tokio::task::JoinError>,
) -> Result<(), AuthGatewayError> {
    match joined {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(err),
        Err(join_err) => Err(AuthGatewayError::Io(format!(
            "stdio worker task failed: {join_err}"
        ))),
    }
}

enum LineReadOutcome {
    Eof,
    TooLong,
    Line(Vec<u8>),
}

/// Read up to `max_bytes` until `\n` without allocating unbounded buffers for hostile input (`CS-37`).
async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<LineReadOutcome, AuthGatewayError> {
    let mut buffer = Vec::new();
    let mut exceeded = false;

    loop {
        let available = reader
            .fill_buf()
            .await
            .map_err(|err| AuthGatewayError::Io(format!("stdio read failed: {err}")))?;
        if available.is_empty() {
            if exceeded {
                return Ok(LineReadOutcome::TooLong);
            }
            if buffer.is_empty() {
                return Ok(LineReadOutcome::Eof);
            }
            return Ok(LineReadOutcome::Line(buffer));
        }

        let (chunk, found_newline, consumed) =
            match available.iter().position(|&byte| byte == b'\n') {
                Some(pos) => {
                    let to_copy = available.get(..pos).unwrap_or_default();
                    (to_copy, true, pos.saturating_add(1))
                }
                None => (available, false, available.len()),
            };

        if !exceeded {
            if buffer.len().saturating_add(chunk.len()) > max_bytes {
                exceeded = true;
                buffer.clear();
            } else {
                buffer.extend_from_slice(chunk);
            }
        }
        reader.consume(consumed);

        if found_newline {
            if exceeded {
                return Ok(LineReadOutcome::TooLong);
            }
            if buffer.last() == Some(&b'\r') {
                buffer.pop();
            }
            return Ok(LineReadOutcome::Line(buffer));
        }
    }
}

fn parse_stdio_request(text: &str) -> Result<StdioRequestFrame, StdioResponseFrame> {
    let value: Value = serde_json::from_str(text)
        .map_err(|err| invalid_request_frame(Value::Null, &format!("Invalid JSON: {err}")))?;
    let Some(obj) = value.as_object() else {
        return Err(invalid_request_frame(
            Value::Null,
            "A stdio request must be a JSON object",
        ));
    };
    let id = match obj.get("id") {
        Some(val @ (Value::String(_) | Value::Number(_))) => val.clone(),
        _ => {
            return Err(invalid_request_frame(
                Value::Null,
                "`id` must be a string or a number",
            ));
        }
    };
    let Some(path) = obj.get("path").and_then(Value::as_str) else {
        return Err(invalid_request_frame(
            id,
            "`path` must be an absolute path such as /v1/chat/completions",
        ));
    };
    if !path.starts_with('/') {
        return Err(invalid_request_frame(id, "`path` must start with `/`"));
    }
    let method = match obj.get("method") {
        None => None,
        Some(Value::String(raw)) => Some(raw.clone()),
        Some(_) => {
            return Err(invalid_request_frame(id, "`method` must be a string"));
        }
    };
    let headers = match obj.get("headers") {
        None => BTreeMap::new(),
        Some(Value::Object(map)) => {
            let mut out = BTreeMap::new();
            for (key, val) in map {
                if let Some(str_val) = val.as_str() {
                    out.insert(key.to_ascii_lowercase(), str_val.to_owned());
                }
            }
            out
        }
        Some(_) => {
            return Err(invalid_request_frame(id, "`headers` must be a JSON object"));
        }
    };
    Ok(StdioRequestFrame {
        id,
        method,
        path: path.to_owned(),
        body: obj.get("body").cloned(),
        headers,
    })
}

fn encode_stdio_response(id: Value, resp: &GatewayRouterResponse) -> StdioResponseFrame {
    let status = resp.status.as_u16();
    if resp.body.is_empty() {
        return StdioResponseFrame {
            id,
            status,
            body: Value::Null,
            encoding: None,
        };
    }
    if resp.content_type.contains("json") {
        if let Ok(parsed) = serde_json::from_slice::<Value>(&resp.body) {
            return StdioResponseFrame {
                id,
                status,
                body: parsed,
                encoding: None,
            };
        }
    }
    if resp.content_type.starts_with("text/") {
        let text = String::from_utf8_lossy(&resp.body).into_owned();
        return StdioResponseFrame {
            id,
            status,
            body: Value::String(text),
            encoding: None,
        };
    }
    let encoded = base64::engine::general_purpose::STANDARD.encode(&resp.body);
    StdioResponseFrame {
        id,
        status,
        body: Value::String(encoded),
        encoding: Some("base64".to_owned()),
    }
}

fn invalid_request_frame(id: Value, message: &str) -> StdioResponseFrame {
    StdioResponseFrame {
        id,
        status: 400,
        body: json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
            }
        }),
        encoding: None,
    }
}

async fn write_response_frame<W: AsyncWrite + Unpin>(
    writer: &Arc<Mutex<W>>,
    frame: &StdioResponseFrame,
) -> Result<(), AuthGatewayError> {
    let value = serde_json::to_value(frame).map_err(|err| {
        AuthGatewayError::ProtocolTranslation(format!("failed to serialize stdio response: {err}"))
    })?;
    write_json_line(writer, &value).await
}

async fn write_json_line<W: AsyncWrite + Unpin>(
    writer: &Arc<Mutex<W>>,
    value: &Value,
) -> Result<(), AuthGatewayError> {
    let mut line = serde_json::to_vec(value).map_err(|err| {
        AuthGatewayError::ProtocolTranslation(format!("failed to encode stdio JSON line: {err}"))
    })?;
    line.push(b'\n');
    let mut guard = writer.lock().await;
    guard
        .write_all(&line)
        .await
        .map_err(|err| AuthGatewayError::Io(format!("stdio write failed: {err}")))?;
    guard
        .flush()
        .await
        .map_err(|err| AuthGatewayError::Io(format!("stdio flush failed: {err}")))?;
    Ok(())
}
