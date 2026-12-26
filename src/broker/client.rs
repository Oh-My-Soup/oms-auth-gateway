//! Remote HTTP auth-broker client backed by DNS-pinned `HttpCredentialBroker::execute_http_pinned`,
//! `RedirectPolicy::DenyAll`, opaque `SecretHandleId` bearer authentication, and strict wire
//! snapshot validation (`RFC-0001 R19`, `B5`, `CS-34`, `CS-54`, `CS-55`).

use std::collections::BTreeMap;

use oms_contracts::SecretHandleId;
use oms_provider_support::sse::{MAX_SSE_BODY_BYTES, read_sse_body};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    broker::wire::{
        BrokerWireSnapshot, BrokerWireSnapshotEntry, SnapshotStreamEvent,
        validate_no_forbidden_secret_keys,
    },
    error::AuthGatewayError,
    http_util::parse_generation_tag,
    pinned_http::{DEFAULT_PINNED_HTTP_TIMEOUT_MS, PinnedHttpForwarder, PinnedHttpRequest},
    secret::{SecretText, StoredSecretPayload},
    store_port::{
        ClientUsageAggregate, CredentialBlockRecord, DisableIfMatchesOutcome,
        DisabledCredentialTombstone, ObservedUsageReport,
    },
};

/// Maximum SSE frames parsed from a single snapshot stream body (`CS-37`).
const MAX_SNAPSHOT_STREAM_EVENTS: usize = 4_096;

/// Configuration for [`RemoteAuthBrokerClient`].
#[derive(Debug, Clone)]
pub struct RemoteAuthBrokerClientConfig {
    /// Broker base URL (e.g. `"http://127.0.0.1:8765"` or `"https://broker.example:8765"`).
    pub base_url: String,
    /// Optional opaque [`SecretHandleId`] registered in the `HttpCredentialBroker` holding the
    /// broker bearer token (injected strictly at the transport boundary).
    pub bearer_secret_handle: Option<SecretHandleId>,
    /// Per-request timeout in milliseconds.
    pub timeout_ms: u64,
}

impl RemoteAuthBrokerClientConfig {
    /// Construct a client config with default timeout.
    pub fn new(base_url: impl Into<String>, bearer_secret_handle: Option<SecretHandleId>) -> Self {
        Self {
            base_url: base_url.into(),
            bearer_secret_handle,
            timeout_ms: DEFAULT_PINNED_HTTP_TIMEOUT_MS,
        }
    }
}

/// Optional conditional-fetch and long-poll parameters for `GET /v1/snapshot`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SnapshotFetchOptions {
    /// Send `If-None-Match: "<gen>"` so the broker returns `304 Not Modified` when unchanged.
    pub if_generation_gt: Option<u64>,
    /// Optional long-poll duration in milliseconds (`?wait=<ms>`).
    pub wait_ms: Option<u64>,
}

/// Result of `GET /v1/snapshot`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotFetchResult {
    /// Broker returned an updated redacted snapshot (`200 OK`).
    Updated {
        /// Validated wire snapshot (guaranteed free of refresh/client/`DPoP` secrets).
        snapshot: BrokerWireSnapshot,
        /// Snapshot generation reported in `ETag` or body.
        generation: u64,
    },
    /// Broker confirmed the caller's generation is still current (`304 Not Modified`).
    NotModified {
        /// Confirmed current generation.
        generation: u64,
    },
}

/// Liveness response returned by `GET /v1/healthz`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct BrokerHealthzResponse {
    /// Whether the broker reports healthy.
    pub ok: bool,
    /// Optional broker version string.
    #[serde(default)]
    pub version: Option<String>,
}

#[derive(Deserialize)]
struct DisabledListResponse {
    disabled: Vec<DisabledCredentialTombstone>,
}

#[derive(Deserialize)]
struct UsageClientsResponse {
    clients: Vec<ClientUsageAggregate>,
}

/// Pinned HTTP client communicating with an [`crate::broker::AuthBrokerServer`].
#[derive(Debug, Clone)]
pub struct RemoteAuthBrokerClient {
    base_url: String,
    bearer_secret_handle: Option<SecretHandleId>,
    timeout_ms: u64,
    forwarder: PinnedHttpForwarder,
}

impl RemoteAuthBrokerClient {
    /// Create a new [`RemoteAuthBrokerClient`] backed by `forwarder`.
    ///
    /// Validates `config.base_url` against `forwarder.origin_policy()` immediately (fail closed).
    pub fn new(
        config: RemoteAuthBrokerClientConfig,
        forwarder: PinnedHttpForwarder,
    ) -> Result<Self, AuthGatewayError> {
        let trimmed = config.base_url.trim_end_matches('/').to_owned();
        let _validated = forwarder.origin_policy().validate_url(&trimmed)?;
        Ok(Self {
            base_url: trimmed,
            bearer_secret_handle: config.bearer_secret_handle,
            timeout_ms: if config.timeout_ms == 0 {
                DEFAULT_PINNED_HTTP_TIMEOUT_MS
            } else {
                config.timeout_ms
            },
            forwarder,
        })
    }

    /// Borrow the normalized broker base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Check broker liveness via `GET /v1/healthz` (unauthenticated).
    pub async fn healthz(&self) -> Result<BrokerHealthzResponse, AuthGatewayError> {
        let resp = self
            .send_request(
                "GET",
                "/v1/healthz",
                false,
                BTreeMap::new(),
                Vec::new(),
                None,
            )
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        serde_json::from_slice(&resp.body).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("malformed /v1/healthz JSON: {err}"))
        })
    }

    /// Fetch the current redacted [`BrokerWireSnapshot`] via `GET /v1/snapshot`.
    pub async fn fetch_snapshot(
        &self,
        options: SnapshotFetchOptions,
    ) -> Result<SnapshotFetchResult, AuthGatewayError> {
        let path = match options.wait_ms {
            Some(wait_ms) => format!("/v1/snapshot?wait={wait_ms}"),
            None => "/v1/snapshot".to_owned(),
        };
        let mut headers = BTreeMap::new();
        headers.insert("accept".to_owned(), "application/json".to_owned());
        if let Some(gen_val) = options.if_generation_gt {
            headers.insert("if-none-match".to_owned(), format!("\"{gen_val}\""));
        }
        let timeout_override = options
            .wait_ms
            .map(|wait| self.timeout_ms.max(wait.saturating_add(2_000)));
        let resp = self
            .send_request("GET", &path, true, headers, Vec::new(), timeout_override)
            .await?;

        let etag_gen = resp
            .headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case("etag"))
            .and_then(|(_, val)| parse_generation_tag(val));

        if resp.status == 304 {
            let generation = etag_gen.or(options.if_generation_gt).unwrap_or(0);
            return Ok(SnapshotFetchResult::NotModified { generation });
        }
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        let snapshot = BrokerWireSnapshot::from_wire_json_bytes(&resp.body)?;
        let generation = etag_gen.unwrap_or(snapshot.generation);
        Ok(SnapshotFetchResult::Updated {
            snapshot,
            generation,
        })
    }

    /// Request an explicit server-side OAuth refresh via `POST /v1/credential/:id/refresh`.
    pub async fn refresh_credential(
        &self,
        credential_id: u64,
        reason: Option<&str>,
    ) -> Result<BrokerWireSnapshotEntry, AuthGatewayError> {
        let mut path = format!("/v1/credential/{credential_id}/refresh");
        if let Some(tag) = reason {
            let mut serializer = url::form_urlencoded::Serializer::new(String::new());
            serializer.append_pair("reason", tag);
            path.push('?');
            path.push_str(&serializer.finish());
        }
        let resp = self
            .send_request("POST", &path, true, BTreeMap::new(), Vec::new(), None)
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        let parsed: Value = serde_json::from_slice(&resp.body).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("malformed refresh response JSON: {err}"))
        })?;
        validate_no_forbidden_secret_keys(&parsed)?;
        let entry_val = parsed.get("entry").ok_or_else(|| {
            AuthGatewayError::InvalidArgument("refresh response missing `entry`".to_owned())
        })?;
        BrokerWireSnapshotEntry::from_wire_json_value(entry_val)
    }

    /// Upload a credential to the canonical broker store via `POST /v1/credential`.
    pub async fn upload_credential(
        &self,
        provider: &str,
        secret: &StoredSecretPayload,
        identity_key: Option<&str>,
    ) -> Result<Vec<BrokerWireSnapshotEntry>, AuthGatewayError> {
        let cred_json = match secret {
            StoredSecretPayload::ApiKey(api_key) => json!({
                "type": "api_key",
                "key": api_key.api_key.expose_secret(),
                "source": api_key.source,
            }),
            StoredSecretPayload::OAuth(oauth) => {
                let refresh = oauth.refresh_token.as_ref().ok_or_else(|| {
                    AuthGatewayError::InvalidArgument(
                        "uploading an OAuth credential requires a broker-side refresh token"
                            .to_owned(),
                    )
                })?;
                json!({
                    "type": "oauth",
                    "access": oauth.access_token.expose_secret(),
                    "refresh": refresh.expose_secret(),
                    "expires": oauth.expires_at_unix_ms,
                    "client_secret": oauth.client_secret.as_ref().map(SecretText::expose_secret),
                    "dpop_private_key": oauth.dpop_private_key.as_ref().map(SecretText::expose_secret),
                    "token_url": oauth.token_url,
                    "client_id": oauth.client_id,
                    "email": oauth.email,
                    "account_id": oauth.account_id,
                    "org_id": oauth.org_id,
                    "org_name": oauth.org_name,
                    "project_id": oauth.project_id,
                    "enterprise_url": oauth.enterprise_url,
                    "api_endpoint": oauth.api_endpoint,
                    "dpop_nonce": oauth.dpop_nonce,
                })
            }
        };
        let payload = json!({
            "provider": provider,
            "identity_key": identity_key,
            "credential": cred_json,
        });
        let body = serde_json::to_vec(&payload).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to encode credential upload: {err}"))
        })?;
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        let resp = self
            .send_request("POST", "/v1/credential", true, headers, body, None)
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        let parsed: Value = serde_json::from_slice(&resp.body).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("malformed upload response JSON: {err}"))
        })?;
        validate_no_forbidden_secret_keys(&parsed)?;
        let arr = parsed
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                AuthGatewayError::InvalidArgument("upload response missing `entries`".to_owned())
            })?;
        let mut entries = Vec::with_capacity(arr.len());
        for item in arr {
            entries.push(BrokerWireSnapshotEntry::from_wire_json_value(item)?);
        }
        Ok(entries)
    }

    /// Unconditionally disable credential `credential_id` via `POST /v1/credential/:id/disable`.
    pub async fn disable_credential(
        &self,
        credential_id: u64,
        cause: &str,
    ) -> Result<(), AuthGatewayError> {
        let body = serde_json::to_vec(&json!({ "cause": cause })).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to encode disable body: {err}"))
        })?;
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        let resp = self
            .send_request(
                "POST",
                &format!("/v1/credential/{credential_id}/disable"),
                true,
                headers,
                body,
                None,
            )
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        Ok(())
    }

    /// Compare-and-set disable via `POST /v1/credential/:id/disable-if-matches`.
    pub async fn disable_credential_if_matches(
        &self,
        credential_id: u64,
        expected_fingerprint: &str,
        cause: &str,
    ) -> Result<DisableIfMatchesOutcome, AuthGatewayError> {
        let body = serde_json::to_vec(&json!({
            "expected_fingerprint": expected_fingerprint,
            "cause": cause,
        }))
        .map_err(|err| {
            AuthGatewayError::InvalidArgument(format!(
                "failed to encode disable-if-matches body: {err}"
            ))
        })?;
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        let resp = self
            .send_request(
                "POST",
                &format!("/v1/credential/{credential_id}/disable-if-matches"),
                true,
                headers,
                body,
                None,
            )
            .await?;
        match resp.status {
            200 => Ok(DisableIfMatchesOutcome::Disabled),
            409 => Ok(DisableIfMatchesOutcome::Mismatch),
            404 => Ok(DisableIfMatchesOutcome::Missing),
            other => Err(self.http_error(other, &resp.body)),
        }
    }

    /// List disabled credential tombstones via `GET /v1/credentials/disabled`.
    pub async fn list_disabled_credentials(
        &self,
        provider: Option<&str>,
    ) -> Result<Vec<DisabledCredentialTombstone>, AuthGatewayError> {
        let mut path = "/v1/credentials/disabled".to_owned();
        if let Some(prov) = provider {
            let mut serializer = url::form_urlencoded::Serializer::new(String::new());
            serializer.append_pair("provider", prov);
            path.push('?');
            path.push_str(&serializer.finish());
        }
        let resp = self
            .send_request("GET", &path, true, BTreeMap::new(), Vec::new(), None)
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        let parsed: DisabledListResponse = serde_json::from_slice(&resp.body).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("malformed disabled list JSON: {err}"))
        })?;
        Ok(parsed.disabled)
    }

    /// Upsert a credential cooldown block via `POST /v1/credential/:id/block`.
    pub async fn upsert_credential_block(
        &self,
        block: &CredentialBlockRecord,
    ) -> Result<(), AuthGatewayError> {
        let body = serde_json::to_vec(&json!({
            "provider_key": block.provider_key,
            "block_scope": block.block_scope,
            "blocked_until_unix_ms": block.blocked_until_unix_ms,
        }))
        .map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to encode block upsert: {err}"))
        })?;
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        let resp = self
            .send_request(
                "POST",
                &format!("/v1/credential/{}/block", block.credential_id),
                true,
                headers,
                body,
                None,
            )
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        Ok(())
    }

    /// Delete one credential cooldown block via `DELETE /v1/credential/:id/block`.
    pub async fn delete_credential_block(
        &self,
        credential_id: u64,
        provider_key: &str,
        block_scope: &str,
    ) -> Result<(), AuthGatewayError> {
        let body = serde_json::to_vec(&json!({
            "provider_key": provider_key,
            "block_scope": block_scope,
        }))
        .map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to encode block delete: {err}"))
        })?;
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        let resp = self
            .send_request(
                "DELETE",
                &format!("/v1/credential/{credential_id}/block"),
                true,
                headers,
                body,
                None,
            )
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        Ok(())
    }

    /// Delete all cooldown blocks for `credential_id` via `DELETE /v1/credential/:id/blocks`.
    pub async fn delete_credential_blocks(
        &self,
        credential_id: u64,
    ) -> Result<(), AuthGatewayError> {
        let resp = self
            .send_request(
                "DELETE",
                &format!("/v1/credential/{credential_id}/blocks"),
                true,
                BTreeMap::new(),
                Vec::new(),
                None,
            )
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        Ok(())
    }

    /// Submit observed client usage via `POST /v1/usage/observed`.
    pub async fn report_observed_usage(
        &self,
        report: &ObservedUsageReport,
    ) -> Result<(), AuthGatewayError> {
        let body = serde_json::to_vec(report).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("failed to encode usage report: {err}"))
        })?;
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        let resp = self
            .send_request("POST", "/v1/usage/observed", true, headers, body, None)
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        Ok(())
    }

    /// Fetch per-client observed usage aggregates via `GET /v1/usage/clients`.
    pub async fn fetch_client_usage_summary(
        &self,
        since_unix_ms: u64,
    ) -> Result<Vec<ClientUsageAggregate>, AuthGatewayError> {
        let resp = self
            .send_request(
                "GET",
                &format!("/v1/usage/clients?sinceMs={since_unix_ms}"),
                true,
                BTreeMap::new(),
                Vec::new(),
                None,
            )
            .await?;
        if resp.status != 200 {
            return Err(self.http_error(resp.status, &resp.body));
        }
        let parsed: UsageClientsResponse = serde_json::from_slice(&resp.body).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("malformed usage summary JSON: {err}"))
        })?;
        Ok(parsed.clients)
    }

    /// Parse a bounded SSE snapshot stream payload (`GET /v1/snapshot/stream`) using
    /// `oms_provider_support::sse::read_sse_body`, enforcing strict forbidden-key validation and
    /// verifying that the stream starts with a full `snapshot` event.
    pub fn parse_snapshot_sse_body(
        body: &[u8],
    ) -> Result<Vec<SnapshotStreamEvent>, AuthGatewayError> {
        let frames = read_sse_body(body).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("SSE snapshot stream framing error: {err}"))
        })?;
        let mut events = Vec::new();
        for frame_res in frames {
            let frame = frame_res.map_err(|err| {
                AuthGatewayError::InvalidArgument(format!("SSE snapshot frame error: {err}"))
            })?;
            if events.len() >= MAX_SNAPSHOT_STREAM_EVENTS {
                return Err(AuthGatewayError::PayloadTooLarge {
                    limit_bytes: MAX_SSE_BODY_BYTES,
                });
            }
            let event = SnapshotStreamEvent::from_json_str(&frame.data)?;
            if events.is_empty() && !matches!(event, SnapshotStreamEvent::Snapshot(_)) {
                return Err(AuthGatewayError::InvalidArgument(
                    "auth-broker snapshot stream must begin with a `snapshot` frame".to_owned(),
                ));
            }
            events.push(event);
        }
        Ok(events)
    }

    async fn send_request(
        &self,
        method: &str,
        path: &str,
        require_auth: bool,
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
        timeout_override_ms: Option<u64>,
    ) -> Result<oms_contracts::HttpBrokerResponse, AuthGatewayError> {
        let secret_handle = if require_auth {
            self.bearer_secret_handle.clone()
        } else {
            None
        };
        let credential_header = secret_handle.as_ref().map(|_| "authorization".to_owned());
        let credential_prefix = secret_handle.as_ref().map(|_| "Bearer ".to_owned());
        self.forwarder
            .send(PinnedHttpRequest {
                method: method.to_owned(),
                url: format!("{}{path}", self.base_url),
                headers,
                body,
                secret_handle,
                credential_header,
                credential_prefix,
                credential_scope: None,
                timeout_ms: timeout_override_ms.unwrap_or(self.timeout_ms),
            })
            .await
    }

    fn http_error(&self, status: u16, body: &[u8]) -> AuthGatewayError {
        let excerpt = self.forwarder.scrubbed_excerpt(body, 256);
        match status {
            401 => AuthGatewayError::Unauthorized(excerpt),
            403 => AuthGatewayError::Forbidden(excerpt),
            404 => AuthGatewayError::RouteNotFound {
                method: "HTTP".to_owned(),
                path: excerpt,
            },
            409 => AuthGatewayError::CredentialConflict(excerpt),
            413 => AuthGatewayError::PayloadTooLarge {
                limit_bytes: MAX_SSE_BODY_BYTES,
            },
            429 => AuthGatewayError::RefreshCooldownActive {
                credential_id: 0,
                retry_after_ms: 0,
            },
            _ => AuthGatewayError::UpstreamHttp {
                status: Some(status),
                message: excerpt,
            },
        }
    }
}
