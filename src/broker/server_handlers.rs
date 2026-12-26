//! Route handlers for [`crate::broker::AuthBrokerServer`].

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, Request, Response, StatusCode, header};
use hyper::body::Incoming;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::{broadcast, mpsc};

use crate::{
    broker::{
        refresh::RefreshRequest,
        server::{
            BrokerServerState, MAX_SNAPSHOT_LONG_POLL_MS, map_error_response,
            snapshot_etag_headers, version_headers,
        },
        wire::{
            BrokerWireSnapshot, BrokerWireSnapshotEntry, REMOTE_REFRESH_SENTINEL,
            SnapshotStreamEvent,
        },
    },
    error::AuthGatewayError,
    http_util::{
        GatewayHttpBody, bytes_response, empty_response, json_response, parse_generation_tag,
        query_param, read_bounded_body, redacted_error_response,
    },
    secret::{SecretText, StoredApiKeySecret, StoredOAuthSecret, StoredSecretPayload},
    store_port::{CredentialBlockRecord, DisableIfMatchesOutcome, ObservedUsageReport},
};

const STREAM_CHANNEL_CAPACITY: usize = 32;

#[derive(Clone, Copy)]
pub(super) enum CredentialAction {
    Refresh,
    Disable,
    DisableIfMatches,
    Block,
    Blocks,
}

pub(super) fn parse_credential_route(path: &str) -> Option<(u64, CredentialAction)> {
    let rest = path.strip_prefix("/v1/credential/")?;
    let (id_str, suffix) = rest.split_once('/')?;
    let id = id_str.parse::<u64>().ok()?;
    let action = match suffix {
        "refresh" => CredentialAction::Refresh,
        "disable" => CredentialAction::Disable,
        "disable-if-matches" => CredentialAction::DisableIfMatches,
        "block" => CredentialAction::Block,
        "blocks" => CredentialAction::Blocks,
        _ => return None,
    };
    Some((id, action))
}

async fn build_wire_snapshot(
    state: &BrokerServerState,
) -> Result<BrokerWireSnapshot, AuthGatewayError> {
    let generation = state.store.generation().await?;
    let creds = state.store.list_credentials().await?;
    let ids: Vec<u64> = creds.iter().map(|entry| entry.id).collect();
    let blocks = state.store.list_blocks(&ids).await?;
    Ok(BrokerWireSnapshot::from_stored(
        generation,
        state.clock.now_unix_ms(),
        state.refresher_schedule.clone(),
        &creds,
        &blocks,
    ))
}

pub(super) async fn handle_get_snapshot(
    state: &BrokerServerState,
    headers: &HeaderMap,
    query: Option<&str>,
) -> Response<GatewayHttpBody> {
    let base_headers = version_headers(&state.version);
    let client_gen = headers
        .get(header::IF_NONE_MATCH)
        .and_then(|val| val.to_str().ok())
        .and_then(parse_generation_tag);
    let wait_ms = query_param(query, "wait")
        .and_then(|val| val.parse::<u64>().ok())
        .unwrap_or(0)
        .min(MAX_SNAPSHOT_LONG_POLL_MS);

    let mut current_gen = match state.store.generation().await {
        Ok(gen_val) => gen_val,
        Err(err) => {
            return redacted_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err.to_string(),
                &state.redactor,
                &base_headers,
            );
        }
    };

    if client_gen == Some(current_gen) {
        if wait_ms == 0 {
            return empty_response(
                StatusCode::NOT_MODIFIED,
                &snapshot_etag_headers(&state.version, current_gen),
            );
        }
        let mut rx = state.gen_tx.subscribe();
        let deadline = tokio::time::sleep(Duration::from_millis(wait_ms));
        tokio::pin!(deadline);
        loop {
            tokio::select! {
                () = &mut deadline => break,
                changed = rx.recv() => {
                    if let Ok(next_gen) = changed {
                        if next_gen != current_gen {
                            current_gen = next_gen;
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        if let Ok(latest) = state.store.generation().await {
            current_gen = latest;
        }
        if client_gen == Some(current_gen) {
            return empty_response(
                StatusCode::NOT_MODIFIED,
                &snapshot_etag_headers(&state.version, current_gen),
            );
        }
    }

    match build_wire_snapshot(state).await {
        Ok(snapshot) => match snapshot.to_wire_json_bytes() {
            Ok(bytes) => bytes_response(
                StatusCode::OK,
                "application/json; charset=utf-8",
                bytes,
                &snapshot_etag_headers(&state.version, snapshot.generation),
            ),
            Err(err) => redacted_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err.to_string(),
                &state.redactor,
                &base_headers,
            ),
        },
        Err(err) => redacted_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &err.to_string(),
            &state.redactor,
            &base_headers,
        ),
    }
}

struct StreamSlotGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for StreamSlotGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(super) async fn handle_snapshot_stream(
    state: Arc<BrokerServerState>,
) -> Response<GatewayHttpBody> {
    let base_headers = version_headers(&state.version);
    let previous = state.active_streams.fetch_add(1, Ordering::AcqRel);
    if previous >= state.max_stream_subscribers {
        state.active_streams.fetch_sub(1, Ordering::AcqRel);
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "error": "maximum snapshot stream subscribers reached" }),
            &base_headers,
        );
    }
    let slot_guard = StreamSlotGuard {
        counter: Arc::clone(&state.active_streams),
    };

    let initial = match build_wire_snapshot(&state).await {
        Ok(snap) => snap,
        Err(err) => {
            drop(slot_guard);
            return redacted_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err.to_string(),
                &state.redactor,
                &base_headers,
            );
        }
    };
    let initial_frame = match SnapshotStreamEvent::Snapshot(initial).to_sse_frame() {
        Ok(frame) => frame,
        Err(err) => {
            drop(slot_guard);
            return redacted_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err.to_string(),
                &state.redactor,
                &base_headers,
            );
        }
    };

    let (tx, rx) = mpsc::channel::<Bytes>(STREAM_CHANNEL_CAPACITY);
    let mut gen_rx = state.gen_tx.subscribe();
    let keepalive_interval = state.stream_keepalive;
    let stream_state = Arc::clone(&state);

    tokio::spawn(async move {
        let _guard = slot_guard;
        if tx.send(Bytes::from(initial_frame)).await.is_err() {
            return;
        }
        let mut keepalive = tokio::time::interval(keepalive_interval);
        keepalive.tick().await;
        loop {
            tokio::select! {
                () = tx.closed() => break,
                _ = keepalive.tick() => {
                    if tx.send(Bytes::from_static(b": keepalive\n\n")).await.is_err() {
                        break;
                    }
                }
                recv = gen_rx.recv() => {
                    match recv {
                        Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {
                            if let Ok(next_snap) = build_wire_snapshot(&stream_state).await {
                                if let Ok(frame) = SnapshotStreamEvent::Snapshot(next_snap).to_sse_frame() {
                                    if tx.send(Bytes::from(frame)).await.is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
            }
        }
    });

    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(
            HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
    for (name, val) in base_headers {
        builder = builder.header(name, val);
    }
    builder
        .body(GatewayHttpBody::from_stream(rx))
        .unwrap_or_else(|_| Response::new(GatewayHttpBody::from_bytes(Vec::new())))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UploadCredentialBody {
    provider: String,
    #[serde(default)]
    identity_key: Option<String>,
    credential: UploadCredentialPayload,
}

#[derive(Deserialize)]
struct UploadOauthPayload {
    access: String,
    refresh: String,
    expires: u64,
    #[serde(default)]
    client_secret: Option<String>,
    #[serde(default)]
    dpop_private_key: Option<String>,
    #[serde(default)]
    token_url: Option<String>,
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default)]
    email: Option<String>,
    #[serde(default)]
    account_id: Option<String>,
    #[serde(default)]
    org_id: Option<String>,
    #[serde(default)]
    org_name: Option<String>,
    #[serde(default)]
    project_id: Option<String>,
    #[serde(default)]
    enterprise_url: Option<String>,
    #[serde(default)]
    api_endpoint: Option<String>,
    #[serde(default)]
    dpop_nonce: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum UploadCredentialPayload {
    ApiKey {
        key: String,
        #[serde(default)]
        source: Option<String>,
    },
    Oauth(Box<UploadOauthPayload>),
}

pub(super) async fn handle_upload_credential(
    state: &BrokerServerState,
    req: Request<Incoming>,
    base_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let raw = match read_bounded_body(req.into_body(), state.max_body_bytes, state.request_timeout)
        .await
    {
        Ok(bytes) => bytes,
        Err(err) => return map_error_response(&err, &state.redactor, base_headers),
    };
    let parsed: UploadCredentialBody = match serde_json::from_slice(&raw) {
        Ok(val) => val,
        Err(err) => {
            return redacted_error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid credential upload payload: {err}"),
                &state.redactor,
                base_headers,
            );
        }
    };

    let payload = match build_stored_secret(parsed.credential) {
        Ok(secret) => secret,
        Err(err) => return map_error_response(&err, &state.redactor, base_headers),
    };
    if let Err(err) = state.redactor.protect_payload(&payload) {
        return map_error_response(&err, &state.redactor, base_headers);
    }

    match state
        .store
        .upsert_credential(&parsed.provider, payload, parsed.identity_key)
        .await
    {
        Ok(entries) => {
            notify_generation(state).await;
            let mut wire_entries = Vec::with_capacity(entries.len());
            for row in &entries {
                let wire = BrokerWireSnapshotEntry::from_stored(row, Vec::new(), None);
                match wire.to_wire_json_value() {
                    Ok(val) => wire_entries.push(val),
                    Err(err) => return map_error_response(&err, &state.redactor, base_headers),
                }
            }
            json_response(
                StatusCode::OK,
                &json!({ "entries": wire_entries }),
                base_headers,
            )
        }
        Err(err) => map_error_response(&err, &state.redactor, base_headers),
    }
}

fn build_stored_secret(
    input: UploadCredentialPayload,
) -> Result<StoredSecretPayload, AuthGatewayError> {
    match input {
        UploadCredentialPayload::ApiKey { key, source } => {
            let mut secret = StoredApiKeySecret::new(SecretText::new(key)?);
            if let Some(src) = source {
                secret = secret.with_source(src);
            }
            secret.validate()?;
            Ok(StoredSecretPayload::ApiKey(secret))
        }
        UploadCredentialPayload::Oauth(boxed) => {
            let UploadOauthPayload {
                access,
                refresh,
                expires,
                client_secret,
                dpop_private_key,
                token_url,
                client_id,
                email,
                account_id,
                org_id,
                org_name,
                project_id,
                enterprise_url,
                api_endpoint,
                dpop_nonce,
            } = *boxed;
            if refresh == REMOTE_REFRESH_SENTINEL {
                return Err(AuthGatewayError::InvalidArgument(
                    "OAuth credential upload must supply a real refresh token, not the wire sentinel"
                        .to_owned(),
                ));
            }
            let mut oauth = StoredOAuthSecret::new(SecretText::new(access)?, expires)
                .with_refresh_token(SecretText::new(refresh)?);
            if let Some(secret) = client_secret {
                oauth = oauth.with_client_secret(SecretText::new(secret)?);
            }
            if let Some(dpop) = dpop_private_key {
                oauth = oauth.with_dpop_private_key(SecretText::new(dpop)?);
            }
            oauth.token_url = token_url;
            oauth.client_id = client_id;
            oauth.email = email;
            oauth.account_id = account_id;
            oauth.org_id = org_id;
            oauth.org_name = org_name;
            oauth.project_id = project_id;
            oauth.enterprise_url = enterprise_url;
            oauth.api_endpoint = api_endpoint;
            oauth.dpop_nonce = dpop_nonce;
            oauth.validate()?;
            Ok(StoredSecretPayload::OAuth(Box::new(oauth)))
        }
    }
}

pub(super) async fn handle_refresh_credential(
    state: &BrokerServerState,
    credential_id: u64,
    query: Option<&str>,
    base_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let Some(refresher) = &state.refresher else {
        return json_response(
            StatusCode::NOT_IMPLEMENTED,
            &json!({ "error": "OAuth refresh coordinator is not configured" }),
            base_headers,
        );
    };
    let reason = query_param(query, "reason");
    let force = reason.as_deref() == Some("auth-recovery")
        || query_param(query, "force").as_deref() == Some("true");
    let rejected_fp = query_param(query, "rejectedFingerprint");
    let request = RefreshRequest {
        credential_id,
        force,
        rejected_access_fingerprint: rejected_fp,
        reason,
    };

    match refresher.refresh(request).await {
        Ok(outcome) => {
            if outcome.refreshed {
                notify_generation(state).await;
            }
            let wire = BrokerWireSnapshotEntry::from_stored(&outcome.credential, Vec::new(), None);
            match wire.to_wire_json_value() {
                Ok(entry_json) => json_response(
                    StatusCode::OK,
                    &json!({ "entry": entry_json }),
                    base_headers,
                ),
                Err(err) => map_error_response(&err, &state.redactor, base_headers),
            }
        }
        Err(err) => map_error_response(&err, &state.redactor, base_headers),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DisableRequestBody {
    #[serde(default)]
    cause: Option<String>,
}

pub(super) async fn handle_disable_credential(
    state: &BrokerServerState,
    credential_id: u64,
    req: Request<Incoming>,
    base_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let raw = match read_bounded_body(req.into_body(), state.max_body_bytes, state.request_timeout)
        .await
    {
        Ok(bytes) => bytes,
        Err(err) => return map_error_response(&err, &state.redactor, base_headers),
    };
    let cause = if raw.is_empty() {
        "disabled via auth-broker".to_owned()
    } else {
        match serde_json::from_slice::<DisableRequestBody>(&raw) {
            Ok(body) => body
                .cause
                .filter(|val| !val.is_empty())
                .unwrap_or_else(|| "disabled via auth-broker".to_owned()),
            Err(err) => {
                return redacted_error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("invalid disable body: {err}"),
                    &state.redactor,
                    base_headers,
                );
            }
        }
    };

    match state.store.disable_credential(credential_id, &cause).await {
        Ok(true) => {
            notify_generation(state).await;
            json_response(StatusCode::OK, &json!({ "ok": true }), base_headers)
        }
        Ok(false) => json_response(
            StatusCode::NOT_FOUND,
            &json!({ "error": format!("No credential with id={credential_id}") }),
            base_headers,
        ),
        Err(err) => map_error_response(&err, &state.redactor, base_headers),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DisableIfMatchesBody {
    expected_fingerprint: String,
    #[serde(default)]
    cause: Option<String>,
}

pub(super) async fn handle_disable_if_matches(
    state: &BrokerServerState,
    credential_id: u64,
    req: Request<Incoming>,
    base_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let raw = match read_bounded_body(req.into_body(), state.max_body_bytes, state.request_timeout)
        .await
    {
        Ok(bytes) => bytes,
        Err(err) => return map_error_response(&err, &state.redactor, base_headers),
    };
    let body: DisableIfMatchesBody = match serde_json::from_slice(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            return redacted_error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid disable-if-matches body: {err}"),
                &state.redactor,
                base_headers,
            );
        }
    };
    let cause = body
        .cause
        .filter(|val| !val.is_empty())
        .unwrap_or_else(|| "disabled via auth-broker".to_owned());

    match state
        .store
        .disable_credential_if_matches(credential_id, &body.expected_fingerprint, &cause)
        .await
    {
        Ok(DisableIfMatchesOutcome::Disabled) => {
            notify_generation(state).await;
            json_response(StatusCode::OK, &json!({ "ok": true }), base_headers)
        }
        Ok(DisableIfMatchesOutcome::Mismatch) => json_response(
            StatusCode::CONFLICT,
            &json!({ "error": format!("Credential id={credential_id} no longer matches") }),
            base_headers,
        ),
        Ok(DisableIfMatchesOutcome::Missing) => json_response(
            StatusCode::NOT_FOUND,
            &json!({ "error": format!("No credential with id={credential_id}") }),
            base_headers,
        ),
        Err(err) => map_error_response(&err, &state.redactor, base_headers),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockUpsertBody {
    provider_key: String,
    block_scope: String,
    blocked_until_unix_ms: u64,
}

pub(super) async fn handle_upsert_block(
    state: &BrokerServerState,
    credential_id: u64,
    req: Request<Incoming>,
    base_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let raw = match read_bounded_body(req.into_body(), state.max_body_bytes, state.request_timeout)
        .await
    {
        Ok(bytes) => bytes,
        Err(err) => return map_error_response(&err, &state.redactor, base_headers),
    };
    let body: BlockUpsertBody = match serde_json::from_slice(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            return redacted_error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid credential block body: {err}"),
                &state.redactor,
                base_headers,
            );
        }
    };
    let record = CredentialBlockRecord {
        credential_id,
        provider_key: body.provider_key,
        block_scope: body.block_scope,
        blocked_until_unix_ms: body.blocked_until_unix_ms,
        updated_at_unix_ms: Some(state.clock.now_unix_ms()),
    };
    match state.store.upsert_block(record).await {
        Ok(()) => {
            notify_generation(state).await;
            json_response(StatusCode::OK, &json!({ "ok": true }), base_headers)
        }
        Err(err) => map_error_response(&err, &state.redactor, base_headers),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockDeleteBody {
    provider_key: String,
    block_scope: String,
}

pub(super) async fn handle_delete_block(
    state: &BrokerServerState,
    credential_id: u64,
    req: Request<Incoming>,
    base_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let raw = match read_bounded_body(req.into_body(), state.max_body_bytes, state.request_timeout)
        .await
    {
        Ok(bytes) => bytes,
        Err(err) => return map_error_response(&err, &state.redactor, base_headers),
    };
    let body: BlockDeleteBody = match serde_json::from_slice(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            return redacted_error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid credential block delete body: {err}"),
                &state.redactor,
                base_headers,
            );
        }
    };
    match state
        .store
        .delete_block(credential_id, &body.provider_key, &body.block_scope)
        .await
    {
        Ok(()) => {
            notify_generation(state).await;
            json_response(StatusCode::OK, &json!({ "ok": true }), base_headers)
        }
        Err(err) => map_error_response(&err, &state.redactor, base_headers),
    }
}

pub(super) async fn handle_delete_all_blocks(
    state: &BrokerServerState,
    credential_id: u64,
    base_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    match state.store.delete_all_blocks(credential_id).await {
        Ok(()) => {
            notify_generation(state).await;
            json_response(StatusCode::OK, &json!({ "ok": true }), base_headers)
        }
        Err(err) => map_error_response(&err, &state.redactor, base_headers),
    }
}

pub(super) async fn handle_observed_usage(
    state: &BrokerServerState,
    req: Request<Incoming>,
    base_headers: &[(HeaderName, HeaderValue)],
) -> Response<GatewayHttpBody> {
    let raw = match read_bounded_body(req.into_body(), state.max_body_bytes, state.request_timeout)
        .await
    {
        Ok(bytes) => bytes,
        Err(err) => return map_error_response(&err, &state.redactor, base_headers),
    };
    let report: ObservedUsageReport = match serde_json::from_slice(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            return redacted_error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid observed usage report: {err}"),
                &state.redactor,
                base_headers,
            );
        }
    };
    match state.store.record_observed_usage(report).await {
        Ok(()) => json_response(StatusCode::OK, &json!({ "ok": true }), base_headers),
        Err(err) => map_error_response(&err, &state.redactor, base_headers),
    }
}

async fn notify_generation(state: &BrokerServerState) {
    if let Ok(gen_val) = state.store.generation().await {
        if state.gen_tx.send(gen_val).is_err() {
            // No long-poll or stream listeners attached.
        }
    }
}
