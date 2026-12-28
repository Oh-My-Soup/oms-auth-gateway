//! Per-credential single-flight OAuth refresh coordinator with cooldown and refresh-count
//! enforcement strictly rechecked under the flight lock (`RFC-0001 R19`, `CS-34`, `CS-36`, `CS-37`).
//!
//! Concurrent callers requesting a refresh for the same credential ID coalesce behind a single
//! in-flight upstream token exchange. Both per-credential cooldown windows and sliding-window
//! refresh counts are checked and updated strictly while holding the credential's flight lock so
//! neither concurrent races nor coalesced follower retries can bypass refresh rate limits.

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::SecretHandleId;
use oms_sdk::Clock;
use serde_json::Value;
use tokio::sync::watch;

use crate::{
    error::AuthGatewayError,
    pinned_http::{PinnedHttpForwarder, PinnedHttpRequest},
    redaction::GatewayRedactor,
    secret::{SecretText, StoredOAuthSecret, StoredSecretPayload},
    store_port::{BrokerStorePort, StoredBrokerCredential, bearer_fingerprint},
};

/// Default proactive refresh lead window before token expiry (5 minutes).
pub const DEFAULT_REFRESH_SKEW_MS: u64 = 5 * 60 * 1_000;

/// Default minimum cooldown between completed refreshes of the same credential (5 seconds).
pub const DEFAULT_REFRESH_COOLDOWN_MS: u64 = 5_000;

/// Default cooldown applied after a failed upstream refresh attempt (10 seconds).
pub const DEFAULT_FAILURE_COOLDOWN_MS: u64 = 10_000;

/// Default maximum refreshes permitted per credential within [`DEFAULT_RATE_WINDOW_MS`].
pub const DEFAULT_MAX_REFRESHES: u32 = 12;

/// Default sliding window duration for refresh count caps (1 hour).
pub const DEFAULT_RATE_WINDOW_MS: u64 = 60 * 60 * 1_000;

/// Default timeout for a single upstream OAuth refresh HTTP exchange (30 seconds).
pub const DEFAULT_REFRESH_TIMEOUT_MS: u64 = 30_000;

/// Hard maximum timeout permitted for any single upstream refresh exchange (120 seconds, `CS-37`).
pub const HARD_MAX_REFRESH_TIMEOUT_MS: u64 = 120_000;

/// Policy governing proactive refresh skew, per-credential cooldowns, sliding-window refresh count
/// limits, and hard timeouts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefreshPolicy {
    /// Refresh tokens expiring within this many milliseconds.
    pub refresh_skew_ms: u64,
    /// Minimum cooldown in milliseconds after a successful refresh before another exchange may run.
    pub cooldown_ms: u64,
    /// Minimum cooldown in milliseconds after a failed refresh before retrying.
    pub failure_cooldown_ms: u64,
    /// Maximum number of upstream refresh exchanges allowed per credential within `rate_window_ms`.
    pub max_refreshes_per_window: u32,
    /// Duration of the refresh rate-limit window in milliseconds.
    pub rate_window_ms: u64,
    /// Timeout for one upstream refresh HTTP exchange (clamped to [`HARD_MAX_REFRESH_TIMEOUT_MS`]).
    pub refresh_timeout: Duration,
}

impl Default for RefreshPolicy {
    fn default() -> Self {
        Self {
            refresh_skew_ms: DEFAULT_REFRESH_SKEW_MS,
            cooldown_ms: DEFAULT_REFRESH_COOLDOWN_MS,
            failure_cooldown_ms: DEFAULT_FAILURE_COOLDOWN_MS,
            max_refreshes_per_window: DEFAULT_MAX_REFRESHES,
            rate_window_ms: DEFAULT_RATE_WINDOW_MS,
            refresh_timeout: Duration::from_millis(DEFAULT_REFRESH_TIMEOUT_MS),
        }
    }
}

/// Parameters for a single refresh request submitted to [`SingleFlightRefreshCoordinator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefreshRequest {
    /// Target credential ID.
    pub credential_id: u64,
    /// Force a refresh even if the access token appears unexpired (e.g. after upstream HTTP 401).
    pub force: bool,
    /// Optional SHA-256 fingerprint of the access token that upstream rejected.
    ///
    /// When set, if the store already holds a different non-expiring access token, the coordinator
    /// adopts the newer stored token without burning an upstream refresh exchange.
    pub rejected_access_fingerprint: Option<String>,
    /// Optional operator/diagnostic reason (e.g. `"auth-recovery"` or `"usage-probe"`).
    pub reason: Option<String>,
}

impl RefreshRequest {
    /// Create a proactive (non-forced) refresh request for `credential_id`.
    pub const fn proactive(credential_id: u64) -> Self {
        Self {
            credential_id,
            force: false,
            rejected_access_fingerprint: None,
            reason: None,
        }
    }

    /// Create a forced refresh request (for example, during HTTP 401 recovery).
    pub fn forced(
        credential_id: u64,
        rejected_access_fingerprint: Option<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            credential_id,
            force: true,
            rejected_access_fingerprint,
            reason: Some(reason.into()),
        }
    }
}

/// Outcome of a coordinated refresh call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefreshOutcome {
    /// Latest broker credential row after the check or refresh.
    pub credential: StoredBrokerCredential,
    /// `true` if an upstream refresh exchange ran (either as leader or coalesced follower).
    pub refreshed: bool,
    /// `true` if this caller coalesced onto an already-running single-flight exchange.
    pub coalesced: bool,
}

/// Port executing the actual upstream OAuth `grant_type=refresh_token` exchange.
#[async_trait]
pub trait OAuthRefreshExecutor: Send + Sync {
    /// Exchange the broker-private refresh token carried by `current` for updated OAuth tokens.
    async fn refresh_oauth(
        &self,
        provider: &str,
        credential_id: u64,
        current: &StoredOAuthSecret,
        now_unix_ms: u64,
    ) -> Result<StoredOAuthSecret, AuthGatewayError>;
}

/// Production [`OAuthRefreshExecutor`] routing refresh token exchanges strictly through
/// [`PinnedHttpForwarder`] (`execute_http_pinned` + `RedirectPolicy::DenyAll` + redaction).
#[derive(Debug, Clone)]
pub struct BrokeredOAuthRefreshExecutor {
    forwarder: PinnedHttpForwarder,
    /// Optional static per-provider token URLs when a credential row does not carry `token_url`.
    provider_token_urls: BTreeMap<String, String>,
    /// Optional broker secret handle per provider for client authentication (never raw secrets).
    provider_client_secret_handles: BTreeMap<String, SecretHandleId>,
}

impl BrokeredOAuthRefreshExecutor {
    /// Create a new [`BrokeredOAuthRefreshExecutor`].
    pub fn new(
        forwarder: PinnedHttpForwarder,
        provider_token_urls: BTreeMap<String, String>,
        provider_client_secret_handles: BTreeMap<String, SecretHandleId>,
    ) -> Self {
        Self {
            forwarder,
            provider_token_urls,
            provider_client_secret_handles,
        }
    }
}

#[async_trait]
impl OAuthRefreshExecutor for BrokeredOAuthRefreshExecutor {
    async fn refresh_oauth(
        &self,
        provider: &str,
        credential_id: u64,
        current: &StoredOAuthSecret,
        now_unix_ms: u64,
    ) -> Result<StoredOAuthSecret, AuthGatewayError> {
        let Some(refresh_token) = &current.refresh_token else {
            return Err(AuthGatewayError::RefreshFailed {
                credential_id,
                message: format!(
                    "credential {credential_id} for `{provider}` has no refresh token"
                ),
            });
        };
        let token_url = current
            .token_url
            .as_deref()
            .or_else(|| self.provider_token_urls.get(provider).map(String::as_str))
            .ok_or_else(|| AuthGatewayError::RefreshFailed {
                credential_id,
                message: format!("no OAuth refresh token endpoint configured for `{provider}`"),
            })?;

        let mut form_pairs: Vec<(&str, &str)> = vec![
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token.expose_secret()),
        ];
        if let Some(client_id) = current.client_id.as_deref() {
            form_pairs.push(("client_id", client_id));
        }
        let scopes_joined = if current.scopes.is_empty() {
            None
        } else {
            Some(current.scopes.join(" "))
        };
        if let Some(scope_str) = scopes_joined.as_deref() {
            form_pairs.push(("scope", scope_str));
        }

        let body_str = {
            let mut serializer = url::form_urlencoded::Serializer::new(String::new());
            for (key, val) in form_pairs {
                serializer.append_pair(key, val);
            }
            serializer.finish()
        };

        let mut headers = BTreeMap::new();
        headers.insert(
            "content-type".to_owned(),
            "application/x-www-form-urlencoded".to_owned(),
        );
        headers.insert("accept".to_owned(), "application/json".to_owned());

        let secret_handle = self.provider_client_secret_handles.get(provider).cloned();
        let response = self
            .forwarder
            .send(PinnedHttpRequest {
                method: "POST".to_owned(),
                url: token_url.to_owned(),
                headers,
                body: body_str.into_bytes(),
                secret_handle,
                credential_header: None,
                credential_prefix: None,
                credential_scope: None,
                timeout_ms: DEFAULT_REFRESH_TIMEOUT_MS,
            })
            .await?;

        let parsed_body: Value = serde_json::from_slice(&response.body).unwrap_or(Value::Null);
        if !(200..=299).contains(&response.status) {
            let error_code = parsed_body
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("");
            let error_desc = parsed_body
                .get("error_description")
                .and_then(Value::as_str)
                .unwrap_or("");
            let scrubbed_desc = self.forwarder.redactor().scrub_str(error_desc);
            if matches!(
                error_code,
                "invalid_grant" | "invalid_client" | "unauthorized_client"
            ) {
                let reason = if scrubbed_desc.is_empty() {
                    error_code.to_owned()
                } else {
                    format!("{error_code}: {scrubbed_desc}")
                };
                return Err(AuthGatewayError::RefreshGrantRevoked {
                    provider: provider.to_owned(),
                    reason,
                });
            }
            let excerpt = self.forwarder.scrubbed_excerpt(&response.body, 256);
            return Err(AuthGatewayError::RefreshFailed {
                credential_id,
                message: format!(
                    "OAuth refresh HTTP {} for `{provider}`: {excerpt}",
                    response.status
                ),
            });
        }

        let access_raw = parsed_body
            .get("access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| AuthGatewayError::RefreshFailed {
                credential_id,
                message: "OAuth refresh response omitted `access_token`".to_owned(),
            })?;
        let new_access = SecretText::new(access_raw.to_owned())?;
        let new_refresh = match parsed_body.get("refresh_token").and_then(Value::as_str) {
            Some(rot) if !rot.is_empty() => Some(SecretText::new(rot.to_owned())?),
            _ => current.refresh_token.clone(),
        };
        let expires_in_secs = parsed_body
            .get("expires_in")
            .and_then(Value::as_u64)
            .unwrap_or(3_600);
        let expires_at_unix_ms = now_unix_ms.saturating_add(expires_in_secs.saturating_mul(1_000));

        let mut merged = current.clone();
        merged.access_token = new_access;
        merged.refresh_token = new_refresh;
        merged.expires_at_unix_ms = expires_at_unix_ms;
        Ok(merged)
    }
}

#[derive(Clone)]
enum FlightBroadcast {
    Success {
        credential: Box<StoredBrokerCredential>,
        refreshed: bool,
    },
    CooldownActive {
        credential_id: u64,
        retry_after_ms: u64,
    },
    LimitExceeded {
        credential_id: u64,
        max_refreshes: u32,
    },
    GrantRevoked {
        provider: String,
        reason: String,
    },
    NotFound(u64),
    Failed {
        credential_id: u64,
        message: String,
    },
}

impl FlightBroadcast {
    fn from_error(credential_id: u64, error: &AuthGatewayError) -> Self {
        match error {
            AuthGatewayError::RefreshCooldownActive {
                credential_id,
                retry_after_ms,
            } => Self::CooldownActive {
                credential_id: *credential_id,
                retry_after_ms: *retry_after_ms,
            },
            AuthGatewayError::RefreshLimitExceeded {
                credential_id,
                max_refreshes,
            } => Self::LimitExceeded {
                credential_id: *credential_id,
                max_refreshes: *max_refreshes,
            },
            AuthGatewayError::RefreshGrantRevoked { provider, reason } => Self::GrantRevoked {
                provider: provider.clone(),
                reason: reason.clone(),
            },
            AuthGatewayError::CredentialNotFound(id) => Self::NotFound(*id),
            other => Self::Failed {
                credential_id,
                message: other.to_string(),
            },
        }
    }

    fn into_result(self) -> Result<(StoredBrokerCredential, bool), AuthGatewayError> {
        match self {
            Self::Success {
                credential,
                refreshed,
            } => Ok((*credential, refreshed)),
            Self::CooldownActive {
                credential_id,
                retry_after_ms,
            } => Err(AuthGatewayError::RefreshCooldownActive {
                credential_id,
                retry_after_ms,
            }),
            Self::LimitExceeded {
                credential_id,
                max_refreshes,
            } => Err(AuthGatewayError::RefreshLimitExceeded {
                credential_id,
                max_refreshes,
            }),
            Self::GrantRevoked { provider, reason } => {
                Err(AuthGatewayError::RefreshGrantRevoked { provider, reason })
            }
            Self::NotFound(id) => Err(AuthGatewayError::CredentialNotFound(id)),
            Self::Failed {
                credential_id,
                message,
            } => Err(AuthGatewayError::RefreshFailed {
                credential_id,
                message,
            }),
        }
    }
}

struct ActiveFlightSlot {
    sender: watch::Sender<Option<FlightBroadcast>>,
}

struct CredentialFlightState {
    active: Option<Arc<ActiveFlightSlot>>,
    cooldown_until_unix_ms: u64,
    window_started_unix_ms: u64,
    refreshes_in_window: u32,
}

impl CredentialFlightState {
    const fn new(now_unix_ms: u64) -> Self {
        Self {
            active: None,
            cooldown_until_unix_ms: 0,
            window_started_unix_ms: now_unix_ms,
            refreshes_in_window: 0,
        }
    }

    fn roll_window_if_expired(&mut self, now_unix_ms: u64, window_ms: u64) {
        if window_ms == 0 || now_unix_ms.saturating_sub(self.window_started_unix_ms) >= window_ms {
            self.window_started_unix_ms = now_unix_ms;
            self.refreshes_in_window = 0;
        }
    }

    fn check_limits(
        &mut self,
        credential_id: u64,
        now_unix_ms: u64,
        policy: &RefreshPolicy,
    ) -> Result<(), AuthGatewayError> {
        self.roll_window_if_expired(now_unix_ms, policy.rate_window_ms);
        if self.cooldown_until_unix_ms > now_unix_ms {
            let retry_after_ms = self.cooldown_until_unix_ms.saturating_sub(now_unix_ms);
            return Err(AuthGatewayError::RefreshCooldownActive {
                credential_id,
                retry_after_ms,
            });
        }
        if self.refreshes_in_window >= policy.max_refreshes_per_window {
            return Err(AuthGatewayError::RefreshLimitExceeded {
                credential_id,
                max_refreshes: policy.max_refreshes_per_window,
            });
        }
        Ok(())
    }
}

struct FlightReleaseGuard {
    flights: Arc<Mutex<HashMap<u64, CredentialFlightState>>>,
    credential_id: u64,
    slot: Arc<ActiveFlightSlot>,
    published: bool,
}

impl FlightReleaseGuard {
    fn publish(mut self, broadcast: FlightBroadcast, cooldown_until_unix_ms: Option<u64>) {
        self.published = true;
        {
            let mut guard = self.flights.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(state) = guard.get_mut(&self.credential_id) {
                if let Some(until) = cooldown_until_unix_ms {
                    state.cooldown_until_unix_ms = state.cooldown_until_unix_ms.max(until);
                }
                if state
                    .active
                    .as_ref()
                    .is_some_and(|existing| Arc::ptr_eq(existing, &self.slot))
                {
                    state.active = None;
                }
            }
        }
        if self.slot.sender.send(Some(broadcast)).is_err() {
            // No followers waiting; nothing further to deliver.
        }
    }
}

impl Drop for FlightReleaseGuard {
    fn drop(&mut self) {
        if !self.published {
            let mut guard = self.flights.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(state) = guard.get_mut(&self.credential_id) {
                if state
                    .active
                    .as_ref()
                    .is_some_and(|existing| Arc::ptr_eq(existing, &self.slot))
                {
                    state.active = None;
                }
            }
            if self
                .slot
                .sender
                .send(Some(FlightBroadcast::Failed {
                    credential_id: self.credential_id,
                    message: "in-flight OAuth refresh was cancelled".to_owned(),
                }))
                .is_err()
            {
                // No followers listening.
            }
        }
    }
}

enum FlightAcquisition {
    Leader(Arc<ActiveFlightSlot>),
    Follower(watch::Receiver<Option<FlightBroadcast>>),
}

/// Snapshot of a credential's current refresh rate-limit counters (for diagnostics and tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefreshFlightMetrics {
    /// Refreshes recorded in the active sliding window.
    pub refreshes_in_window: u32,
    /// Timestamp in Unix epoch milliseconds when the active cooldown expires (`0` if none).
    pub cooldown_until_unix_ms: u64,
}

/// Single-flight OAuth refresh coordinator enforcing per-credential coalescing, cooldown windows,
/// and sliding-window refresh count limits under the flight lock.
pub struct SingleFlightRefreshCoordinator {
    store: Arc<dyn BrokerStorePort>,
    executor: Arc<dyn OAuthRefreshExecutor>,
    clock: Arc<dyn Clock>,
    policy: RefreshPolicy,
    redactor: GatewayRedactor,
    flights: Arc<Mutex<HashMap<u64, CredentialFlightState>>>,
}

impl fmt::Debug for SingleFlightRefreshCoordinator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SingleFlightRefreshCoordinator")
            .field("policy", &self.policy)
            .field("redactor", &self.redactor)
            .finish_non_exhaustive()
    }
}

impl SingleFlightRefreshCoordinator {
    /// Create a new [`SingleFlightRefreshCoordinator`].
    pub fn new(
        store: Arc<dyn BrokerStorePort>,
        executor: Arc<dyn OAuthRefreshExecutor>,
        clock: Arc<dyn Clock>,
        policy: RefreshPolicy,
        redactor: GatewayRedactor,
    ) -> Self {
        Self {
            store,
            executor,
            clock,
            policy,
            redactor,
            flights: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Borrow the active [`RefreshPolicy`].
    pub const fn policy(&self) -> &RefreshPolicy {
        &self.policy
    }

    /// Read current rate-limit metrics for `credential_id`.
    pub fn metrics(&self, credential_id: u64) -> RefreshFlightMetrics {
        let now_ms = self.clock.now_unix_ms();
        let mut guard = self.flights.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(state) = guard.get_mut(&credential_id) else {
            return RefreshFlightMetrics {
                refreshes_in_window: 0,
                cooldown_until_unix_ms: 0,
            };
        };
        state.roll_window_if_expired(now_ms, self.policy.rate_window_ms);
        RefreshFlightMetrics {
            refreshes_in_window: state.refreshes_in_window,
            cooldown_until_unix_ms: state.cooldown_until_unix_ms,
        }
    }

    /// Ensure `request.credential_id` is fresh, coalescing concurrent callers and strictly
    /// rechecking cooldown and refresh count under the flight lock before every upstream exchange.
    pub async fn refresh(
        &self,
        request: RefreshRequest,
    ) -> Result<RefreshOutcome, AuthGatewayError> {
        let mut attempts: u8 = 0;
        loop {
            attempts = attempts.saturating_add(1);
            if attempts > 3 {
                return Err(AuthGatewayError::RefreshFailed {
                    credential_id: request.credential_id,
                    message: "exceeded maximum single-flight retry iterations".to_owned(),
                });
            }

            let initial = self
                .store
                .get_credential(request.credential_id)
                .await?
                .ok_or(AuthGatewayError::CredentialNotFound(request.credential_id))?;

            let StoredSecretPayload::OAuth(ref initial_oauth) = initial.secret else {
                return Ok(RefreshOutcome {
                    credential: initial,
                    refreshed: false,
                    coalesced: false,
                });
            };

            let now_ms = self.clock.now_unix_ms();
            let initial_fp = bearer_fingerprint(&initial.secret);
            let is_rejected = request.force
                && request
                    .rejected_access_fingerprint
                    .as_deref()
                    .is_none_or(|rejected| rejected == initial_fp);

            if !is_rejected && !initial_oauth.needs_refresh(now_ms, self.policy.refresh_skew_ms) {
                return Ok(RefreshOutcome {
                    credential: initial,
                    refreshed: false,
                    coalesced: false,
                });
            }

            // Acquire flight slot AND check cooldown + refresh count strictly under the flight lock.
            let acquisition = {
                let mut guard = self.flights.lock().unwrap_or_else(PoisonError::into_inner);
                let state = guard
                    .entry(request.credential_id)
                    .or_insert_with(|| CredentialFlightState::new(now_ms));
                if let Some(existing) = &state.active {
                    FlightAcquisition::Follower(existing.sender.subscribe())
                } else {
                    state.check_limits(request.credential_id, now_ms, &self.policy)?;
                    let (sender, _rx) = watch::channel(None);
                    let slot = Arc::new(ActiveFlightSlot { sender });
                    state.active = Some(Arc::clone(&slot));
                    FlightAcquisition::Leader(slot)
                }
            };

            match acquisition {
                FlightAcquisition::Follower(mut receiver) => {
                    let outcome_msg = receiver
                        .wait_for(Option::is_some)
                        .await
                        .map_err(|_| AuthGatewayError::RefreshFailed {
                            credential_id: request.credential_id,
                            message: "single-flight refresh leader dropped before completion"
                                .to_owned(),
                        })?
                        .clone()
                        .ok_or_else(|| AuthGatewayError::RefreshFailed {
                            credential_id: request.credential_id,
                            message: "single-flight refresh completed with empty broadcast"
                                .to_owned(),
                        })?;
                    let (credential, refreshed) = outcome_msg.into_result()?;
                    // If the caller specifically asked to replace a rejected access token and the
                    // coalesced leader left that same token in place, loop so this caller re-enters
                    // the flight lock and rechecks cooldown & refresh count before trying again.
                    if request.force
                        && request
                            .rejected_access_fingerprint
                            .as_deref()
                            .is_some_and(|rejected| {
                                rejected == bearer_fingerprint(&credential.secret)
                            })
                    {
                        continue;
                    }
                    return Ok(RefreshOutcome {
                        credential,
                        refreshed,
                        coalesced: true,
                    });
                }
                FlightAcquisition::Leader(slot) => {
                    let release_guard = FlightReleaseGuard {
                        flights: Arc::clone(&self.flights),
                        credential_id: request.credential_id,
                        slot,
                        published: false,
                    };
                    return self.run_leader_exchange(&request, release_guard).await;
                }
            }
        }
    }

    async fn run_leader_exchange(
        &self,
        request: &RefreshRequest,
        release_guard: FlightReleaseGuard,
    ) -> Result<RefreshOutcome, AuthGatewayError> {
        // Reload under the exclusive flight slot to observe any rotation committed right before
        // we acquired the slot.
        let current = match self.store.get_credential(request.credential_id).await {
            Ok(Some(row)) => row,
            Ok(None) => {
                let err = AuthGatewayError::CredentialNotFound(request.credential_id);
                release_guard.publish(
                    FlightBroadcast::from_error(request.credential_id, &err),
                    None,
                );
                return Err(err);
            }
            Err(err) => {
                release_guard.publish(
                    FlightBroadcast::from_error(request.credential_id, &err),
                    None,
                );
                return Err(err);
            }
        };

        let StoredSecretPayload::OAuth(ref current_oauth) = current.secret else {
            release_guard.publish(
                FlightBroadcast::Success {
                    credential: Box::new(current.clone()),
                    refreshed: false,
                },
                None,
            );
            return Ok(RefreshOutcome {
                credential: current,
                refreshed: false,
                coalesced: false,
            });
        };

        let expected_fp = bearer_fingerprint(&current.secret);
        let now_before_io = self.clock.now_unix_ms();
        let still_rejected = request.force
            && request
                .rejected_access_fingerprint
                .as_deref()
                .is_none_or(|rejected| rejected == expected_fp);
        if !still_rejected
            && !current_oauth.needs_refresh(now_before_io, self.policy.refresh_skew_ms)
        {
            release_guard.publish(
                FlightBroadcast::Success {
                    credential: Box::new(current.clone()),
                    refreshed: false,
                },
                None,
            );
            return Ok(RefreshOutcome {
                credential: current,
                refreshed: false,
                coalesced: false,
            });
        }

        // Recheck cooldown & refresh count STRICTLY under the flight lock right before committing
        // to the upstream exchange, and atomically increment the refresh counter.
        let gate_check = {
            let mut guard = self.flights.lock().unwrap_or_else(PoisonError::into_inner);
            let state = guard
                .entry(request.credential_id)
                .or_insert_with(|| CredentialFlightState::new(now_before_io));
            state
                .check_limits(request.credential_id, now_before_io, &self.policy)
                .and_then(|()| {
                    state.refreshes_in_window = state.refreshes_in_window.checked_add(1).ok_or(
                        AuthGatewayError::RefreshLimitExceeded {
                            credential_id: request.credential_id,
                            max_refreshes: self.policy.max_refreshes_per_window,
                        },
                    )?;
                    Ok(())
                })
        };
        if let Err(err) = gate_check {
            release_guard.publish(
                FlightBroadcast::from_error(request.credential_id, &err),
                None,
            );
            return Err(err);
        }

        let effective_timeout = self
            .policy
            .refresh_timeout
            .min(Duration::from_millis(HARD_MAX_REFRESH_TIMEOUT_MS));
        let exchange = tokio::time::timeout(
            effective_timeout,
            self.executor.refresh_oauth(
                &current.provider,
                request.credential_id,
                current_oauth,
                now_before_io,
            ),
        )
        .await;

        let refreshed_oauth = match exchange {
            Ok(Ok(oauth)) => oauth,
            Ok(Err(err)) => {
                let finish_ms = self.clock.now_unix_ms();
                let cooldown_until = finish_ms.saturating_add(self.policy.failure_cooldown_ms);
                if let AuthGatewayError::RefreshGrantRevoked { ref reason, .. } = err {
                    let disable_cause = format!("OAuth grant revoked during refresh: {reason}");
                    if self
                        .store
                        .disable_credential_if_matches(
                            request.credential_id,
                            &expected_fp,
                            &disable_cause,
                        )
                        .await
                        .is_err()
                    {
                        // Store failure during best-effort CAS disable must not mask revocation.
                    }
                }
                release_guard.publish(
                    FlightBroadcast::from_error(request.credential_id, &err),
                    Some(cooldown_until),
                );
                return Err(err);
            }
            Err(_) => {
                let finish_ms = self.clock.now_unix_ms();
                let cooldown_until = finish_ms.saturating_add(self.policy.failure_cooldown_ms);
                let err = AuthGatewayError::RefreshFailed {
                    credential_id: request.credential_id,
                    message: format!(
                        "upstream OAuth refresh timed out after {}ms",
                        effective_timeout.as_millis()
                    ),
                };
                release_guard.publish(
                    FlightBroadcast::from_error(request.credential_id, &err),
                    Some(cooldown_until),
                );
                return Err(err);
            }
        };

        let payload_to_protect = StoredSecretPayload::OAuth(Box::new(refreshed_oauth.clone()));
        if let Err(err) = self.redactor.protect_payload(&payload_to_protect) {
            let finish_ms = self.clock.now_unix_ms();
            let cooldown_until = finish_ms.saturating_add(self.policy.failure_cooldown_ms);
            release_guard.publish(
                FlightBroadcast::from_error(request.credential_id, &err),
                Some(cooldown_until),
            );
            return Err(err);
        }

        let stored = match self
            .store
            .compare_and_swap_oauth(request.credential_id, &expected_fp, refreshed_oauth)
            .await
        {
            Ok(updated) => updated,
            Err(AuthGatewayError::CredentialConflict(_)) => {
                // Another writer updated the row concurrently; serve the newer row from store.
                match self.store.get_credential(request.credential_id).await {
                    Ok(Some(latest)) => latest,
                    Ok(None) => {
                        let err = AuthGatewayError::CredentialNotFound(request.credential_id);
                        release_guard.publish(
                            FlightBroadcast::from_error(request.credential_id, &err),
                            None,
                        );
                        return Err(err);
                    }
                    Err(err) => {
                        release_guard.publish(
                            FlightBroadcast::from_error(request.credential_id, &err),
                            None,
                        );
                        return Err(err);
                    }
                }
            }
            Err(err) => {
                let finish_ms = self.clock.now_unix_ms();
                let cooldown_until = finish_ms.saturating_add(self.policy.failure_cooldown_ms);
                release_guard.publish(
                    FlightBroadcast::from_error(request.credential_id, &err),
                    Some(cooldown_until),
                );
                return Err(err);
            }
        };

        let finish_ms = self.clock.now_unix_ms();
        let cooldown_until = finish_ms.saturating_add(self.policy.cooldown_ms);
        release_guard.publish(
            FlightBroadcast::Success {
                credential: Box::new(stored.clone()),
                refreshed: true,
            },
            Some(cooldown_until),
        );
        Ok(RefreshOutcome {
            credential: stored,
            refreshed: true,
            coalesced: false,
        })
    }
}
