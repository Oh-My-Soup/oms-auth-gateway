//! Sequential per-credential gateway health checker (`oms auth-gateway check [--strict]` and
//! `GET /v1/credentials/check`) with bounded probe timeouts, DNS-pinned brokered HTTP probing,
//! and mandatory `oms-redaction-kernel` scrubbing (`RFC-0001 R19`, `CS-37`, `CS-55`).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::SecretHandleId;
use oms_sdk::Clock;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    error::AuthGatewayError,
    pinned_http::{PinnedHttpForwarder, PinnedHttpRequest},
    redaction::GatewayRedactor,
    secret::StoredSecretPayload,
    store_port::{BrokerStorePort, StoredBrokerCredential},
};

/// Default per-credential health probe timeout (15 seconds, `CS-37`).
pub const DEFAULT_HEALTH_PROBE_TIMEOUT_MS: u64 = 15_000;

/// Maximum chat models walked per credential during `--strict` completion probes (`CS-37`).
pub const STRICT_PROBE_MAX_CANDIDATES: usize = 4;

/// Health check depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthCheckMode {
    /// Checks credential expiry, active cooldown blocks, and optional lightweight status probe.
    Standard,
    /// Additionally exercises each credential sequentially against a cheap chat probe endpoint
    /// (up to [`STRICT_PROBE_MAX_CANDIDATES`] candidate models) to detect silent 401s.
    Strict,
}

/// Configuration for [`GatewayHealthChecker`].
#[derive(Debug, Clone)]
pub struct HealthCheckConfig {
    /// Standard or strict completion-probing check mode.
    pub mode: HealthCheckMode,
    /// Per-attempt timeout (`CS-37`).
    pub per_probe_timeout: Duration,
    /// Maximum models tried per credential in `Strict` mode.
    pub max_strict_candidates: usize,
    /// Providers excluded from health checks (e.g. disabled providers).
    pub excluded_providers: BTreeSet<String>,
    /// Ordered cheapest candidate probe model IDs per provider for `Strict` mode.
    pub strict_probe_candidates: BTreeMap<String, Vec<String>>,
}

impl Default for HealthCheckConfig {
    fn default() -> Self {
        Self {
            mode: HealthCheckMode::Standard,
            per_probe_timeout: Duration::from_millis(DEFAULT_HEALTH_PROBE_TIMEOUT_MS),
            max_strict_candidates: STRICT_PROBE_MAX_CANDIDATES,
            excluded_providers: BTreeSet::new(),
            strict_probe_candidates: BTreeMap::new(),
        }
    }
}

/// Result returned by a single [`GatewayProbePort`] attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeOutcome {
    /// `Some(true)` = healthy, `Some(false)` = unhealthy, `None` = skipped/unsupported.
    pub ok: Option<bool>,
    /// Optional model ID exercised during strict probe.
    pub model_id: Option<String>,
    /// Optional latency in milliseconds.
    pub latency_ms: Option<u64>,
    /// Optional diagnostic reason (scrubbed through `oms-redaction-kernel` before publication).
    pub reason: Option<String>,
    /// `true` when the failure indicates a stale/missing model rather than a broken credential.
    pub retryable_model_error: bool,
}

/// Port executing per-credential health probes against upstream providers.
#[async_trait]
pub trait GatewayProbePort: Send + Sync {
    /// Probe `credential` (for `model_id` in strict mode).
    async fn probe(
        &self,
        credential: &StoredBrokerCredential,
        mode: HealthCheckMode,
        model_id: Option<&str>,
    ) -> Result<ProbeOutcome, AuthGatewayError>;
}

/// Default [`GatewayProbePort`] forwarding health probes strictly through [`PinnedHttpForwarder`]
/// (`execute_http_pinned` + `RedirectPolicy::DenyAll` + `oms-redaction-kernel` scrubbing).
#[derive(Debug, Clone)]
pub struct PinnedGatewayProbe {
    forwarder: PinnedHttpForwarder,
    /// Map of provider ID -> `(probe_url, secret_handle_id)`.
    provider_probe_targets: BTreeMap<String, (String, SecretHandleId)>,
}

impl PinnedGatewayProbe {
    /// Create a new [`PinnedGatewayProbe`].
    pub fn new(
        forwarder: PinnedHttpForwarder,
        provider_probe_targets: BTreeMap<String, (String, SecretHandleId)>,
    ) -> Self {
        Self {
            forwarder,
            provider_probe_targets,
        }
    }
}

#[async_trait]
impl GatewayProbePort for PinnedGatewayProbe {
    async fn probe(
        &self,
        credential: &StoredBrokerCredential,
        mode: HealthCheckMode,
        model_id: Option<&str>,
    ) -> Result<ProbeOutcome, AuthGatewayError> {
        let Some((url, handle)) = self.provider_probe_targets.get(&credential.provider) else {
            return Ok(ProbeOutcome {
                ok: None,
                model_id: model_id.map(str::to_owned),
                latency_ms: None,
                reason: Some(format!(
                    "no probe target configured for provider `{}`",
                    credential.provider
                )),
                retryable_model_error: false,
            });
        };

        let (method, body, headers) = match mode {
            HealthCheckMode::Standard => ("GET".to_owned(), Vec::new(), BTreeMap::new()),
            HealthCheckMode::Strict => {
                let model = model_id.unwrap_or("default");
                let payload = json!({
                    "model": model,
                    "max_tokens": 16,
                    "messages": [{ "role": "user", "content": "ping" }],
                });
                let bytes = serde_json::to_vec(&payload).map_err(|err| {
                    AuthGatewayError::ProtocolTranslation(format!(
                        "failed to encode strict probe body: {err}"
                    ))
                })?;
                let mut hdrs = BTreeMap::new();
                hdrs.insert("content-type".to_owned(), "application/json".to_owned());
                ("POST".to_owned(), bytes, hdrs)
            }
        };

        let resp = self
            .forwarder
            .send(PinnedHttpRequest {
                method,
                url: url.clone(),
                headers,
                body,
                secret_handle: Some(handle.clone()),
                credential_header: Some("authorization".to_owned()),
                credential_prefix: Some("Bearer ".to_owned()),
                credential_scope: None,
                timeout_ms: DEFAULT_HEALTH_PROBE_TIMEOUT_MS,
            })
            .await?;

        if (200..=299).contains(&resp.status) {
            return Ok(ProbeOutcome {
                ok: Some(true),
                model_id: model_id.map(str::to_owned),
                latency_ms: None,
                reason: None,
                retryable_model_error: false,
            });
        }
        let excerpt = self.forwarder.scrubbed_excerpt(&resp.body, 200);
        let retryable = resp.status == 404 || is_retryable_model_error(&excerpt);
        Ok(ProbeOutcome {
            ok: Some(false),
            model_id: model_id.map(str::to_owned),
            latency_ms: None,
            reason: Some(format!("HTTP {}: {excerpt}", resp.status)),
            retryable_model_error: retryable,
        })
    }
}

/// Health classification for one broker credential row (never carries raw secret bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CredentialHealthStatus {
    /// Credential is active, unblocked, unexpired, and passed configured probes.
    Healthy,
    /// Credential is currently blocked by an active rate-limit/policy cooldown.
    Blocked,
    /// OAuth access token is expired (and requires broker refresh).
    Expired,
    /// Probe failed (e.g. HTTP 401/403 or upstream error).
    Unhealthy,
    /// Probe was skipped because no probe model/endpoint applied.
    Skipped,
}

/// One credential's sanitized health report entry (zero secret material).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialHealthEntry {
    /// Broker credential ID.
    pub credential_id: u64,
    /// Provider ID.
    pub provider: String,
    /// Optional non-secret identity key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity_key: Option<String>,
    /// Computed health status.
    pub status: CredentialHealthStatus,
    /// Optional model ID exercised during strict probe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Optional probe latency in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    /// Optional scrubbed diagnostic reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Aggregate health report emitted by [`GatewayHealthChecker`] and `GET /v1/credentials/check`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayHealthReport {
    /// Generation timestamp in Unix epoch milliseconds.
    pub generated_at_unix_ms: u64,
    /// Health check mode used (`standard` or `strict`).
    pub mode: HealthCheckMode,
    /// `true` when zero credentials reported `Unhealthy` or `Expired`.
    pub all_healthy: bool,
    /// Per-credential sanitized health results in deterministic order.
    pub credentials: Vec<CredentialHealthEntry>,
}

/// Sequential gateway credential health checker (`oms auth-gateway check [--strict]`).
pub struct GatewayHealthChecker {
    store: Arc<dyn BrokerStorePort>,
    probe: Option<Arc<dyn GatewayProbePort>>,
    clock: Arc<dyn Clock>,
    redactor: GatewayRedactor,
}

impl std::fmt::Debug for GatewayHealthChecker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GatewayHealthChecker")
            .field("has_probe", &self.probe.is_some())
            .field("redactor", &self.redactor)
            .finish_non_exhaustive()
    }
}

impl GatewayHealthChecker {
    /// Construct a new [`GatewayHealthChecker`].
    pub fn new(
        store: Arc<dyn BrokerStorePort>,
        probe: Option<Arc<dyn GatewayProbePort>>,
        clock: Arc<dyn Clock>,
        redactor: GatewayRedactor,
    ) -> Self {
        Self {
            store,
            probe,
            clock,
            redactor,
        }
    }

    /// Execute a sequential health check across all stored credentials (one at a time to avoid
    /// triggering multi-account per-IP 429 storms).
    pub async fn check(
        &self,
        config: &HealthCheckConfig,
    ) -> Result<GatewayHealthReport, AuthGatewayError> {
        let now_ms = self.clock.now_unix_ms();
        let credentials = self.store.list_credentials().await?;
        let ids: Vec<u64> = credentials.iter().map(|cred| cred.id).collect();
        let blocks = self.store.list_blocks(&ids).await?;

        let mut results = Vec::with_capacity(credentials.len());
        for cred in &credentials {
            if config.excluded_providers.contains(&cred.provider) {
                continue;
            }
            let entry = self.check_one(cred, &blocks, now_ms, config).await;
            results.push(entry);
        }

        let all_healthy = results.iter().all(|entry| {
            !matches!(
                entry.status,
                CredentialHealthStatus::Unhealthy | CredentialHealthStatus::Expired
            )
        });

        Ok(GatewayHealthReport {
            generated_at_unix_ms: self.clock.now_unix_ms(),
            mode: config.mode,
            all_healthy,
            credentials: results,
        })
    }

    async fn check_one(
        &self,
        cred: &StoredBrokerCredential,
        blocks: &[crate::store_port::CredentialBlockRecord],
        now_ms: u64,
        config: &HealthCheckConfig,
    ) -> CredentialHealthEntry {
        // 1. Check active cooldown blocks first.
        if let Some(active_block) = blocks
            .iter()
            .find(|blk| blk.credential_id == cred.id && blk.blocked_until_unix_ms > now_ms)
        {
            return CredentialHealthEntry {
                credential_id: cred.id,
                provider: cred.provider.clone(),
                identity_key: cred.identity_key.clone(),
                status: CredentialHealthStatus::Blocked,
                model_id: None,
                latency_ms: None,
                reason: Some(format!(
                    "blocked on scope `{}` until {}",
                    active_block.block_scope, active_block.blocked_until_unix_ms
                )),
            };
        }

        // 2. Check OAuth access-token expiration.
        if let StoredSecretPayload::OAuth(oauth) = &cred.secret {
            if oauth.expires_at_unix_ms <= now_ms {
                return CredentialHealthEntry {
                    credential_id: cred.id,
                    provider: cred.provider.clone(),
                    identity_key: cred.identity_key.clone(),
                    status: CredentialHealthStatus::Expired,
                    model_id: None,
                    latency_ms: None,
                    reason: Some("OAuth access token expired".to_owned()),
                };
            }
        }

        // 3. Optional probe execution (standard or strict model-walking probe).
        let Some(probe) = &self.probe else {
            return CredentialHealthEntry {
                credential_id: cred.id,
                provider: cred.provider.clone(),
                identity_key: cred.identity_key.clone(),
                status: CredentialHealthStatus::Healthy,
                model_id: None,
                latency_ms: None,
                reason: None,
            };
        };

        match config.mode {
            HealthCheckMode::Standard => {
                self.run_single_probe(
                    probe.as_ref(),
                    cred,
                    HealthCheckMode::Standard,
                    None,
                    config,
                )
                .await
            }
            HealthCheckMode::Strict => {
                let candidates = config
                    .strict_probe_candidates
                    .get(&cred.provider)
                    .map_or(&[][..], Vec::as_slice);
                let max_candidates = config
                    .max_strict_candidates
                    .clamp(1, STRICT_PROBE_MAX_CANDIDATES);
                if candidates.is_empty() {
                    return self
                        .run_single_probe(
                            probe.as_ref(),
                            cred,
                            HealthCheckMode::Strict,
                            None,
                            config,
                        )
                        .await;
                }
                let mut last_entry: Option<CredentialHealthEntry> = None;
                for model_id in candidates.iter().take(max_candidates) {
                    let started_ms = self.clock.now_unix_ms();
                    let outcome = tokio::time::timeout(
                        config.per_probe_timeout,
                        probe.probe(cred, HealthCheckMode::Strict, Some(model_id.as_str())),
                    )
                    .await;
                    let latency = self.clock.now_unix_ms().saturating_sub(started_ms);
                    match outcome {
                        Ok(Ok(probe_res)) => {
                            let scrubbed_reason = probe_res
                                .reason
                                .as_deref()
                                .map(|msg| self.redactor.scrub_str(msg));
                            if probe_res.ok == Some(true) {
                                return CredentialHealthEntry {
                                    credential_id: cred.id,
                                    provider: cred.provider.clone(),
                                    identity_key: cred.identity_key.clone(),
                                    status: CredentialHealthStatus::Healthy,
                                    model_id: probe_res.model_id.or_else(|| Some(model_id.clone())),
                                    latency_ms: probe_res.latency_ms.or(Some(latency)),
                                    reason: scrubbed_reason,
                                };
                            }
                            let status = if probe_res.ok.is_none() {
                                CredentialHealthStatus::Skipped
                            } else {
                                CredentialHealthStatus::Unhealthy
                            };
                            let entry = CredentialHealthEntry {
                                credential_id: cred.id,
                                provider: cred.provider.clone(),
                                identity_key: cred.identity_key.clone(),
                                status,
                                model_id: probe_res.model_id.or_else(|| Some(model_id.clone())),
                                latency_ms: probe_res.latency_ms.or(Some(latency)),
                                reason: scrubbed_reason,
                            };
                            if !probe_res.retryable_model_error {
                                return entry;
                            }
                            last_entry = Some(entry);
                        }
                        Ok(Err(err)) => {
                            return CredentialHealthEntry {
                                credential_id: cred.id,
                                provider: cred.provider.clone(),
                                identity_key: cred.identity_key.clone(),
                                status: CredentialHealthStatus::Unhealthy,
                                model_id: Some(model_id.clone()),
                                latency_ms: Some(latency),
                                reason: Some(self.redactor.scrub_str(&err.to_string())),
                            };
                        }
                        Err(_) => {
                            return CredentialHealthEntry {
                                credential_id: cred.id,
                                provider: cred.provider.clone(),
                                identity_key: cred.identity_key.clone(),
                                status: CredentialHealthStatus::Unhealthy,
                                model_id: Some(model_id.clone()),
                                latency_ms: Some(latency),
                                reason: Some(format!(
                                    "strict health probe timed out after {}ms",
                                    config.per_probe_timeout.as_millis()
                                )),
                            };
                        }
                    }
                }
                last_entry.unwrap_or_else(|| CredentialHealthEntry {
                    credential_id: cred.id,
                    provider: cred.provider.clone(),
                    identity_key: cred.identity_key.clone(),
                    status: CredentialHealthStatus::Skipped,
                    model_id: None,
                    latency_ms: None,
                    reason: Some("no strict probe candidates succeeded".to_owned()),
                })
            }
        }
    }

    async fn run_single_probe(
        &self,
        probe: &dyn GatewayProbePort,
        cred: &StoredBrokerCredential,
        mode: HealthCheckMode,
        model_id: Option<&str>,
        config: &HealthCheckConfig,
    ) -> CredentialHealthEntry {
        let started_ms = self.clock.now_unix_ms();
        let outcome =
            tokio::time::timeout(config.per_probe_timeout, probe.probe(cred, mode, model_id)).await;
        let latency = self.clock.now_unix_ms().saturating_sub(started_ms);
        match outcome {
            Ok(Ok(res)) => {
                let status = match res.ok {
                    Some(true) => CredentialHealthStatus::Healthy,
                    Some(false) => CredentialHealthStatus::Unhealthy,
                    None => CredentialHealthStatus::Skipped,
                };
                CredentialHealthEntry {
                    credential_id: cred.id,
                    provider: cred.provider.clone(),
                    identity_key: cred.identity_key.clone(),
                    status,
                    model_id: res.model_id.or_else(|| model_id.map(str::to_owned)),
                    latency_ms: res.latency_ms.or(Some(latency)),
                    reason: res
                        .reason
                        .as_deref()
                        .map(|msg| self.redactor.scrub_str(msg)),
                }
            }
            Ok(Err(err)) => CredentialHealthEntry {
                credential_id: cred.id,
                provider: cred.provider.clone(),
                identity_key: cred.identity_key.clone(),
                status: CredentialHealthStatus::Unhealthy,
                model_id: model_id.map(str::to_owned),
                latency_ms: Some(latency),
                reason: Some(self.redactor.scrub_str(&err.to_string())),
            },
            Err(_) => CredentialHealthEntry {
                credential_id: cred.id,
                provider: cred.provider.clone(),
                identity_key: cred.identity_key.clone(),
                status: CredentialHealthStatus::Unhealthy,
                model_id: model_id.map(str::to_owned),
                latency_ms: Some(latency),
                reason: Some(format!(
                    "health probe timed out after {}ms",
                    config.per_probe_timeout.as_millis()
                )),
            },
        }
    }
}

fn is_retryable_model_error(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    lower.contains("not_found")
        || lower.contains("not found")
        || lower.contains("invalid_model")
        || lower.contains("invalid model")
        || lower.contains("deprecated")
        || lower.contains("decommissioned")
        || lower.contains("no longer supported")
}
