//! Decoupled broker credential store port (`CS-29`).
//!
//! [`BrokerStorePort`] decouples `oms-auth-gateway` completely from `oms-auth` so this repository
//! has zero compile-time dependency on `oms-auth`. `oms-next` implements [`BrokerStorePort`] over
//! `oms-auth` when wiring the full stack; [`InMemoryBrokerStore`] provides a thread-safe
//! standalone implementation for embedded use and deterministic testing.

use std::{
    collections::BTreeMap,
    sync::{Arc, PoisonError, RwLock},
};

use async_trait::async_trait;
use oms_sdk::{Clock, SystemClock};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::{
    error::AuthGatewayError,
    secret::{StoredOAuthSecret, StoredSecretPayload},
};

/// Maximum credentials held in a single store snapshot (`CS-37`).
pub const MAX_STORE_CREDENTIALS: usize = 4_096;

/// Maximum active cooldown blocks permitted per store (`CS-37`).
pub const MAX_STORE_BLOCKS: usize = 16_384;

/// Maximum observed-usage entries accepted in a single client report (`CS-37`).
pub const MAX_OBSERVED_USAGE_ENTRIES: usize = 1_024;

/// Active credential row owned by the backing [`BrokerStorePort`].
///
/// Redacts its `secret` field automatically in `Debug` because [`StoredSecretPayload`] redacts
/// itself as `"<redacted>"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredBrokerCredential {
    /// Stable monotonic credential identifier.
    pub id: u64,
    /// Provider identifier (e.g. `"anthropic"`, `"openai-codex"`).
    pub provider: String,
    /// Optional stable account identity key (e.g. `"email:alice@example.com"`).
    pub identity_key: Option<String>,
    /// Broker-owned secret payload (contains refresh/client/DPoP secrets when OAuth).
    pub secret: StoredSecretPayload,
}

/// Rate-limit or policy cooldown block associated with a credential row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialBlockRecord {
    /// Target credential row identifier.
    pub credential_id: u64,
    /// Provider key (e.g. `"openai-codex:oauth"`).
    pub provider_key: String,
    /// Scope within the provider (e.g. `"shared"`, `"chat"`, `"spark"`).
    pub block_scope: String,
    /// Block expiration timestamp in Unix epoch milliseconds.
    pub blocked_until_unix_ms: u64,
    /// Last update timestamp in Unix epoch milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at_unix_ms: Option<u64>,
}

/// Tombstone describing an auto-disabled or manually-disabled credential (zero token material).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisabledCredentialTombstone {
    /// Credential identifier.
    pub id: u64,
    /// Provider identifier.
    pub provider: String,
    /// Credential type (`"oauth"` or `"api_key"`).
    pub kind: String,
    /// Optional account email.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    /// Optional provider account ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_id: Option<String>,
    /// Human-readable cause for disabling the credential.
    pub cause: String,
    /// Timestamp when the credential was disabled in Unix epoch milliseconds.
    pub disabled_at_unix_ms: u64,
}

/// Outcome of a compare-and-swap conditional credential disable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisableIfMatchesOutcome {
    /// Row matched the expected wire fingerprint and was disabled.
    Disabled,
    /// Row existed but had already rotated to a newer wire representation (`409 Conflict`).
    Mismatch,
    /// No active credential existed with the requested ID (`404 Not Found`).
    Missing,
}

/// Single observed-usage bucket reported by a broker or gateway client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedUsageEntry {
    /// Observation timestamp in Unix epoch milliseconds.
    pub at_unix_ms: u64,
    /// Provider identifier.
    pub provider: String,
    /// Model identifier.
    pub model: String,
    /// Number of requests in this batch.
    pub requests: u64,
    /// Input tokens consumed.
    pub input_tokens: u64,
    /// Output tokens produced.
    pub output_tokens: u64,
    /// Cached input read tokens.
    #[serde(default)]
    pub cache_read_tokens: u64,
    /// Cached input write tokens.
    #[serde(default)]
    pub cache_write_tokens: u64,
}

/// Batched observed-usage report sent by one client installation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedUsageReport {
    /// Client installation identifier.
    pub install_id: String,
    /// Optional client hostname.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
    /// Optional client application label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    /// Observed usage entries.
    pub entries: Vec<ObservedUsageEntry>,
}

/// Aggregated per-client, per-provider observed usage summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientUsageAggregate {
    /// Client installation identifier.
    pub install_id: String,
    /// Provider identifier.
    pub provider: String,
    /// Total requests observed since query threshold.
    pub requests: u64,
    /// Total input tokens observed.
    pub input_tokens: u64,
    /// Total output tokens observed.
    pub output_tokens: u64,
    /// Last observation timestamp in Unix epoch milliseconds.
    pub last_seen_unix_ms: u64,
}

/// Compute a deterministic, non-reversible SHA-256 fingerprint of a secret's active bearer token
/// for compare-and-swap refresh and conditional disable matching.
pub fn bearer_fingerprint(secret: &StoredSecretPayload) -> String {
    let digest = Sha256::digest(secret.outbound_bearer_secret().expose_secret().as_bytes());
    hex::encode(digest)
}

/// Storage port decoupling `oms-auth-gateway` from `oms-auth` (`CS-29`).
#[async_trait]
pub trait BrokerStorePort: Send + Sync {
    /// Current monotonic store generation bumped on every credential mutation.
    async fn generation(&self) -> Result<u64, AuthGatewayError>;

    /// List all active credentials held by the broker store.
    async fn list_credentials(&self) -> Result<Vec<StoredBrokerCredential>, AuthGatewayError>;

    /// Fetch a single active credential by ID.
    async fn get_credential(
        &self,
        id: u64,
    ) -> Result<Option<StoredBrokerCredential>, AuthGatewayError>;

    /// Insert or replace a credential for `provider`, returning all active credentials for that
    /// provider after the upsert.
    async fn upsert_credential(
        &self,
        provider: &str,
        secret: StoredSecretPayload,
        identity_key: Option<String>,
    ) -> Result<Vec<StoredBrokerCredential>, AuthGatewayError>;

    /// Atomically replace an OAuth row's tokens only if its current access-token fingerprint still
    /// matches `expected_access_fingerprint`.
    async fn compare_and_swap_oauth(
        &self,
        id: u64,
        expected_access_fingerprint: &str,
        updated: StoredOAuthSecret,
    ) -> Result<StoredBrokerCredential, AuthGatewayError>;

    /// Unconditionally disable credential `id` and record a tombstone with `cause`.
    async fn disable_credential(&self, id: u64, cause: &str) -> Result<bool, AuthGatewayError>;

    /// Disable credential `id` only if its active bearer fingerprint matches
    /// `expected_bearer_fingerprint`.
    async fn disable_credential_if_matches(
        &self,
        id: u64,
        expected_bearer_fingerprint: &str,
        cause: &str,
    ) -> Result<DisableIfMatchesOutcome, AuthGatewayError>;

    /// List disabled credential tombstones (optionally filtered by provider).
    async fn list_disabled(
        &self,
        provider: Option<&str>,
    ) -> Result<Vec<DisabledCredentialTombstone>, AuthGatewayError>;

    /// List active cooldown blocks for the requested credential IDs.
    async fn list_blocks(
        &self,
        credential_ids: &[u64],
    ) -> Result<Vec<CredentialBlockRecord>, AuthGatewayError>;

    /// Insert or update a credential cooldown block.
    async fn upsert_block(&self, block: CredentialBlockRecord) -> Result<(), AuthGatewayError>;

    /// Delete one specific `(provider_key, block_scope)` cooldown block for `credential_id`.
    async fn delete_block(
        &self,
        credential_id: u64,
        provider_key: &str,
        block_scope: &str,
    ) -> Result<(), AuthGatewayError>;

    /// Delete every cooldown block associated with `credential_id`.
    async fn delete_all_blocks(&self, credential_id: u64) -> Result<(), AuthGatewayError>;

    /// Persist a batch of observed client usage entries.
    async fn record_observed_usage(
        &self,
        report: ObservedUsageReport,
    ) -> Result<(), AuthGatewayError>;

    /// Aggregate observed usage across clients since `since_unix_ms`.
    async fn list_usage_summary(
        &self,
        since_unix_ms: u64,
    ) -> Result<Vec<ClientUsageAggregate>, AuthGatewayError>;
}

#[derive(Default)]
struct InMemoryStoreState {
    generation: u64,
    next_id: u64,
    credentials: BTreeMap<u64, StoredBrokerCredential>,
    disabled: Vec<DisabledCredentialTombstone>,
    blocks: BTreeMap<(u64, String, String), CredentialBlockRecord>,
    usage_reports: Vec<ObservedUsageReport>,
}

/// Thread-safe in-memory [`BrokerStorePort`] implementation for standalone operation and tests.
#[derive(Clone)]
pub struct InMemoryBrokerStore {
    state: Arc<RwLock<InMemoryStoreState>>,
    clock: Arc<dyn Clock>,
}

impl Default for InMemoryBrokerStore {
    fn default() -> Self {
        Self::new(Arc::new(SystemClock))
    }
}

impl std::fmt::Debug for InMemoryBrokerStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.state.read().unwrap_or_else(PoisonError::into_inner);
        formatter
            .debug_struct("InMemoryBrokerStore")
            .field("generation", &guard.generation)
            .field("credential_count", &guard.credentials.len())
            .field("disabled_count", &guard.disabled.len())
            .field("block_count", &guard.blocks.len())
            .finish_non_exhaustive()
    }
}

impl InMemoryBrokerStore {
    /// Construct a new empty [`InMemoryBrokerStore`] using `clock`.
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self {
            state: Arc::new(RwLock::new(InMemoryStoreState {
                generation: 0,
                next_id: 1,
                credentials: BTreeMap::new(),
                disabled: Vec::new(),
                blocks: BTreeMap::new(),
                usage_reports: Vec::new(),
            })),
            clock,
        }
    }

    fn bump_generation(state: &mut InMemoryStoreState) -> Result<(), AuthGatewayError> {
        state.generation = state.generation.checked_add(1).ok_or_else(|| {
            AuthGatewayError::Store("broker store generation counter overflow".to_owned())
        })?;
        Ok(())
    }

    fn build_tombstone(
        cred: &StoredBrokerCredential,
        cause: &str,
        disabled_at_unix_ms: u64,
    ) -> DisabledCredentialTombstone {
        match &cred.secret {
            StoredSecretPayload::ApiKey(_) => DisabledCredentialTombstone {
                id: cred.id,
                provider: cred.provider.clone(),
                kind: "api_key".to_owned(),
                email: None,
                account_id: None,
                cause: cause.to_owned(),
                disabled_at_unix_ms,
            },
            StoredSecretPayload::OAuth(oauth) => DisabledCredentialTombstone {
                id: cred.id,
                provider: cred.provider.clone(),
                kind: "oauth".to_owned(),
                email: oauth.email.clone(),
                account_id: oauth.account_id.clone(),
                cause: cause.to_owned(),
                disabled_at_unix_ms,
            },
        }
    }
}

#[async_trait]
impl BrokerStorePort for InMemoryBrokerStore {
    async fn generation(&self) -> Result<u64, AuthGatewayError> {
        let guard = self.state.read().unwrap_or_else(PoisonError::into_inner);
        Ok(guard.generation)
    }

    async fn list_credentials(&self) -> Result<Vec<StoredBrokerCredential>, AuthGatewayError> {
        let guard = self.state.read().unwrap_or_else(PoisonError::into_inner);
        Ok(guard.credentials.values().cloned().collect())
    }

    async fn get_credential(
        &self,
        id: u64,
    ) -> Result<Option<StoredBrokerCredential>, AuthGatewayError> {
        let guard = self.state.read().unwrap_or_else(PoisonError::into_inner);
        Ok(guard.credentials.get(&id).cloned())
    }

    async fn upsert_credential(
        &self,
        provider: &str,
        secret: StoredSecretPayload,
        identity_key: Option<String>,
    ) -> Result<Vec<StoredBrokerCredential>, AuthGatewayError> {
        if provider.is_empty() || provider.len() > 128 {
            return Err(AuthGatewayError::InvalidArgument(
                "provider identifier must be 1..=128 bytes".to_owned(),
            ));
        }
        secret.validate()?;

        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let existing_id = guard
            .credentials
            .values()
            .find(|existing| {
                if existing.provider != provider {
                    return false;
                }
                match (&existing.secret, &secret) {
                    (StoredSecretPayload::ApiKey(_), StoredSecretPayload::ApiKey(_)) => true,
                    (StoredSecretPayload::OAuth(_), StoredSecretPayload::OAuth(_)) => {
                        identity_key.is_some() && existing.identity_key == identity_key
                    }
                    (StoredSecretPayload::ApiKey(_), StoredSecretPayload::OAuth(_))
                    | (StoredSecretPayload::OAuth(_), StoredSecretPayload::ApiKey(_)) => false,
                }
            })
            .map(|existing| existing.id);

        let target_id = if let Some(found_id) = existing_id {
            found_id
        } else {
            if guard.credentials.len() >= MAX_STORE_CREDENTIALS {
                return Err(AuthGatewayError::Store(format!(
                    "credential store limit of {MAX_STORE_CREDENTIALS} entries reached"
                )));
            }
            let allocated = guard.next_id;
            guard.next_id = guard.next_id.checked_add(1).ok_or_else(|| {
                AuthGatewayError::Store("credential id counter overflow".to_owned())
            })?;
            allocated
        };

        let row = StoredBrokerCredential {
            id: target_id,
            provider: provider.to_owned(),
            identity_key,
            secret,
        };
        guard.credentials.insert(target_id, row);
        Self::bump_generation(&mut guard)?;

        let provider_rows = guard
            .credentials
            .values()
            .filter(|entry| entry.provider == provider)
            .cloned()
            .collect();
        Ok(provider_rows)
    }

    async fn compare_and_swap_oauth(
        &self,
        id: u64,
        expected_access_fingerprint: &str,
        updated: StoredOAuthSecret,
    ) -> Result<StoredBrokerCredential, AuthGatewayError> {
        updated.validate()?;
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let current = guard
            .credentials
            .get(&id)
            .ok_or(AuthGatewayError::CredentialNotFound(id))?;
        let current_fp = bearer_fingerprint(&current.secret);
        if current_fp != expected_access_fingerprint {
            return Err(AuthGatewayError::CredentialConflict(format!(
                "credential {id} rotated concurrently during OAuth refresh"
            )));
        }
        let next_row = StoredBrokerCredential {
            id: current.id,
            provider: current.provider.clone(),
            identity_key: current.identity_key.clone(),
            secret: StoredSecretPayload::OAuth(Box::new(updated)),
        };
        guard.credentials.insert(id, next_row.clone());
        Self::bump_generation(&mut guard)?;
        Ok(next_row)
    }

    async fn disable_credential(&self, id: u64, cause: &str) -> Result<bool, AuthGatewayError> {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let Some(removed) = guard.credentials.remove(&id) else {
            return Ok(false);
        };
        guard.blocks.retain(|(cred_id, _, _), _| *cred_id != id);
        let tombstone = Self::build_tombstone(&removed, cause, self.clock.now_unix_ms());
        guard.disabled.push(tombstone);
        Self::bump_generation(&mut guard)?;
        Ok(true)
    }

    async fn disable_credential_if_matches(
        &self,
        id: u64,
        expected_bearer_fingerprint: &str,
        cause: &str,
    ) -> Result<DisableIfMatchesOutcome, AuthGatewayError> {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let Some(existing) = guard.credentials.get(&id) else {
            return Ok(DisableIfMatchesOutcome::Missing);
        };
        if bearer_fingerprint(&existing.secret) != expected_bearer_fingerprint {
            return Ok(DisableIfMatchesOutcome::Mismatch);
        }
        if let Some(removed) = guard.credentials.remove(&id) {
            guard.blocks.retain(|(cred_id, _, _), _| *cred_id != id);
            let tombstone = Self::build_tombstone(&removed, cause, self.clock.now_unix_ms());
            guard.disabled.push(tombstone);
            Self::bump_generation(&mut guard)?;
        }
        Ok(DisableIfMatchesOutcome::Disabled)
    }

    async fn list_disabled(
        &self,
        provider: Option<&str>,
    ) -> Result<Vec<DisabledCredentialTombstone>, AuthGatewayError> {
        let guard = self.state.read().unwrap_or_else(PoisonError::into_inner);
        let items = guard
            .disabled
            .iter()
            .filter(|item| provider.is_none_or(|target| item.provider == target))
            .cloned()
            .collect();
        Ok(items)
    }

    async fn list_blocks(
        &self,
        credential_ids: &[u64],
    ) -> Result<Vec<CredentialBlockRecord>, AuthGatewayError> {
        let guard = self.state.read().unwrap_or_else(PoisonError::into_inner);
        let mut matched: Vec<CredentialBlockRecord> = guard
            .blocks
            .values()
            .filter(|block| credential_ids.contains(&block.credential_id))
            .cloned()
            .collect();
        matched.sort_by(|left, right| {
            left.provider_key
                .cmp(&right.provider_key)
                .then_with(|| left.block_scope.cmp(&right.block_scope))
                .then_with(|| left.blocked_until_unix_ms.cmp(&right.blocked_until_unix_ms))
                .then_with(|| left.updated_at_unix_ms.cmp(&right.updated_at_unix_ms))
        });
        Ok(matched)
    }

    async fn upsert_block(&self, mut block: CredentialBlockRecord) -> Result<(), AuthGatewayError> {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if !guard.credentials.contains_key(&block.credential_id) {
            return Err(AuthGatewayError::CredentialNotFound(block.credential_id));
        }
        let key = (
            block.credential_id,
            block.provider_key.clone(),
            block.block_scope.clone(),
        );
        if !guard.blocks.contains_key(&key) && guard.blocks.len() >= MAX_STORE_BLOCKS {
            return Err(AuthGatewayError::Store(format!(
                "credential block limit of {MAX_STORE_BLOCKS} reached"
            )));
        }
        block.updated_at_unix_ms = Some(self.clock.now_unix_ms());
        guard.blocks.insert(key, block);
        Self::bump_generation(&mut guard)?;
        Ok(())
    }

    async fn delete_block(
        &self,
        credential_id: u64,
        provider_key: &str,
        block_scope: &str,
    ) -> Result<(), AuthGatewayError> {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if !guard.credentials.contains_key(&credential_id) {
            return Err(AuthGatewayError::CredentialNotFound(credential_id));
        }
        guard.blocks.remove(&(
            credential_id,
            provider_key.to_owned(),
            block_scope.to_owned(),
        ));
        Self::bump_generation(&mut guard)?;
        Ok(())
    }

    async fn delete_all_blocks(&self, credential_id: u64) -> Result<(), AuthGatewayError> {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if !guard.credentials.contains_key(&credential_id) {
            return Err(AuthGatewayError::CredentialNotFound(credential_id));
        }
        guard
            .blocks
            .retain(|(cred_id, _, _), _| *cred_id != credential_id);
        Self::bump_generation(&mut guard)?;
        Ok(())
    }

    async fn record_observed_usage(
        &self,
        report: ObservedUsageReport,
    ) -> Result<(), AuthGatewayError> {
        if report.entries.len() > MAX_OBSERVED_USAGE_ENTRIES {
            return Err(AuthGatewayError::InvalidArgument(format!(
                "observed usage entry count {} exceeds limit {MAX_OBSERVED_USAGE_ENTRIES}",
                report.entries.len()
            )));
        }
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if guard.usage_reports.len() >= MAX_OBSERVED_USAGE_ENTRIES {
            guard.usage_reports.remove(0);
        }
        guard.usage_reports.push(report);
        Ok(())
    }

    async fn list_usage_summary(
        &self,
        since_unix_ms: u64,
    ) -> Result<Vec<ClientUsageAggregate>, AuthGatewayError> {
        let guard = self.state.read().unwrap_or_else(PoisonError::into_inner);
        let mut grouped: BTreeMap<(String, String), ClientUsageAggregate> = BTreeMap::new();
        for report in &guard.usage_reports {
            for entry in &report.entries {
                if entry.at_unix_ms < since_unix_ms {
                    continue;
                }
                let key = (report.install_id.clone(), entry.provider.clone());
                let agg = grouped.entry(key).or_insert_with(|| ClientUsageAggregate {
                    install_id: report.install_id.clone(),
                    provider: entry.provider.clone(),
                    requests: 0,
                    input_tokens: 0,
                    output_tokens: 0,
                    last_seen_unix_ms: 0,
                });
                agg.requests = agg.requests.saturating_add(entry.requests);
                agg.input_tokens = agg.input_tokens.saturating_add(entry.input_tokens);
                agg.output_tokens = agg.output_tokens.saturating_add(entry.output_tokens);
                agg.last_seen_unix_ms = agg.last_seen_unix_ms.max(entry.at_unix_ms);
            }
        }
        Ok(grouped.into_values().collect())
    }
}
