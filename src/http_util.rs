//! Shared bounded HTTP server primitives (`ChannelBody`, bounded request reading, constant-time
//! hashed bearer authentication, and redacted JSON responses) shared by broker and gateway servers
//! (`CS-37`, `CS-54`, `CS-85`).

use std::{
    convert::Infallible,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};

use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, Response, StatusCode, header};
use http_body::{Body, Frame};
use http_body_util::{BodyExt as _, Full, Limited};
use hyper::body::Incoming;
use sha2::{Digest as _, Sha256};
#[cfg(feature = "broker")]
use subtle::{Choice, ConstantTimeEq as _};
use tokio::sync::mpsc;

use crate::{error::AuthGatewayError, redaction::GatewayRedactor, secret::SecretText};

/// Unified HTTP response body supporting both buffered payloads and bounded streaming SSE frames.
pub(crate) enum GatewayHttpBody {
    Full(Full<Bytes>),
    Stream(mpsc::Receiver<Bytes>),
}

impl GatewayHttpBody {
    pub(crate) fn from_bytes(bytes: impl Into<Bytes>) -> Self {
        Self::Full(Full::new(bytes.into()))
    }

    pub(crate) fn from_stream(rx: mpsc::Receiver<Bytes>) -> Self {
        Self::Stream(rx)
    }
}

impl Body for GatewayHttpBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match &mut *self {
            Self::Full(full) => Pin::new(full).poll_frame(cx),
            Self::Stream(rx) => match Pin::new(rx).poll_recv(cx) {
                Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(Frame::data(chunk)))),
                Poll::Ready(None) => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            },
        }
    }
}

/// Hash a bearer token with SHA-256 for storage and constant-time comparison (`CS-54`).
pub(crate) fn sha256_token(token: &str) -> [u8; 32] {
    let digest = Sha256::digest(token.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Hash a slice of [`SecretText`] bearer tokens into SHA-256 digests so servers never keep raw
/// operator bearer tokens in lookup tables.
pub(crate) fn hash_bearer_tokens(tokens: &[SecretText]) -> Vec<[u8; 32]> {
    tokens
        .iter()
        .map(|token| sha256_token(token.expose_secret()))
        .collect()
}

/// Extract the trimmed bearer token from an HTTP `Authorization: Bearer <token>` header.
pub(crate) fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed.split_once(char::is_whitespace)?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = rest.trim();
    if token.is_empty() { None } else { Some(token) }
}

/// Verify `presented` against every hashed digest in `allowed_hashes` in constant time without
/// short-circuiting on the first match (`CS-54`).
#[cfg(feature = "broker")]
pub(crate) fn verify_bearer_hashes_ct(presented: &str, allowed_hashes: &[[u8; 32]]) -> bool {
    if allowed_hashes.is_empty() {
        return false;
    }
    let presented_hash = sha256_token(presented);
    let mut matched = Choice::from(0u8);
    for expected in allowed_hashes {
        matched |= presented_hash.ct_eq(expected);
    }
    bool::from(matched)
}

/// Read an incoming Hyper request body up to `max_bytes` within `timeout` (`CS-37`).
pub(crate) async fn read_bounded_body(
    body: Incoming,
    max_bytes: usize,
    timeout: Duration,
) -> Result<Vec<u8>, AuthGatewayError> {
    let limited = Limited::new(body, max_bytes);
    let collected = tokio::time::timeout(timeout, limited.collect())
        .await
        .map_err(|_| {
            AuthGatewayError::Timeout(format!(
                "HTTP request body read timed out after {}ms",
                timeout.as_millis()
            ))
        })?
        .map_err(|err| {
            if err
                .downcast_ref::<http_body_util::LengthLimitError>()
                .is_some()
            {
                AuthGatewayError::PayloadTooLarge {
                    limit_bytes: max_bytes,
                }
            } else {
                AuthGatewayError::InvalidArgument(format!(
                    "failed reading HTTP request body: {err}"
                ))
            }
        })?;
    Ok(collected.to_bytes().to_vec())
}

/// Construct a JSON response with `Content-Type: application/json`, `X-Content-Type-Options: nosniff`,
/// and `Cache-Control: no-store`.
pub(crate) fn json_response(
    status: StatusCode,
    payload: &serde_json::Value,
    extra_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let bytes = serde_json::to_vec(payload)
        .unwrap_or_else(|_| b"{\"error\":\"serialization_failed\"}".to_vec());
    bytes_response(
        status,
        "application/json; charset=utf-8",
        bytes,
        extra_headers,
    )
}

/// Construct a redacted JSON error response whose message has been scrubbed through
/// `oms-redaction-kernel` (`CS-55`).
pub(crate) fn redacted_error_response(
    status: StatusCode,
    message: &str,
    redactor: &GatewayRedactor,
    extra_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let safe_msg = redactor.scrub_diagnostic_str(message);
    let body = serde_json::json!({ "error": safe_msg });
    json_response(status, &body, extra_headers)
}

/// Construct a response from pre-encoded bytes.
pub(crate) fn bytes_response(
    status: StatusCode,
    content_type: &str,
    bytes: Vec<u8>,
    extra_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let mut builder = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CACHE_CONTROL, "no-store")
        .header(
            HeaderName::from_static("x-content-type-options"),
            HeaderValue::from_static("nosniff"),
        );
    for (name, val) in extra_headers {
        builder = builder.header(name, val);
    }
    builder
        .body(GatewayHttpBody::from_bytes(bytes))
        .unwrap_or_else(|_| Response::new(GatewayHttpBody::from_bytes(Vec::new())))
}

/// Construct an empty-body response (e.g. `304 Not Modified` or `204 No Content`).
pub(crate) fn empty_response(
    status: StatusCode,
    extra_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let mut builder = Response::builder().status(status);
    for (name, val) in extra_headers {
        builder = builder.header(name, val);
    }
    builder
        .body(GatewayHttpBody::from_bytes(Vec::new()))
        .unwrap_or_else(|_| Response::new(GatewayHttpBody::from_bytes(Vec::new())))
}

/// Parse an `ETag` or `If-None-Match` generation header (`"N"`, `W/"N"`, or bare `N`).
#[cfg(feature = "broker")]
pub(crate) fn parse_generation_tag(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    let without_weak = trimmed.strip_prefix("W/").unwrap_or(trimmed).trim();
    let unquoted = without_weak
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .unwrap_or(without_weak);
    unquoted.parse::<u64>().ok()
}

/// Extract a query parameter value from a URL query string.
#[cfg(feature = "broker")]
pub(crate) fn query_param(query: Option<&str>, key: &str) -> Option<String> {
    let raw = query?;
    for (pair_key, pair_val) in url::form_urlencoded::parse(raw.as_bytes()) {
        if pair_key == key {
            return Some(pair_val.into_owned());
        }
    }
    None
}
