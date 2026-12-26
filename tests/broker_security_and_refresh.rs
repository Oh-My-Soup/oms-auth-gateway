//! Integration tests for auth-broker wire redaction, single-flight refresh locking, SSH `--via`
//! pinning & injection blocking, `CLIProxyAPI` import, and broker HTTP server/client workflows.

#![cfg(feature = "broker")]

use std::{
    collections::BTreeMap,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_auth_gateway::{
    AuthGatewayError, BindConfig, BrokerStorePort, DnsPinResolver, GatewayRedactor,
    InMemoryBrokerStore, OriginPolicy, PinnedHttpForwarder, SecretBytes, SecretText,
    StoredApiKeySecret, StoredOAuthSecret, StoredSecretPayload, bearer_fingerprint,
    broker::{
        AuthBrokerServer, AuthBrokerServerConfig, BrokerWireSnapshot, CliProxyApiImporter,
        CliProxyImportOptions, CredentialBlockRecord, DisableIfMatchesOutcome,
        EncryptedSnapshotCache, OAuthRefreshExecutor, ObservedUsageEntry, ObservedUsageReport,
        ParsedSshDestination, PresentedSshHostKey, REMOTE_REFRESH_SENTINEL, RefreshPolicy,
        RefreshRequest, RefresherScheduleSnapshot, RemoteAuthBrokerClient,
        RemoteAuthBrokerClientConfig, SingleFlightRefreshCoordinator, SnapshotFetchOptions,
        SnapshotFetchResult, SnapshotStreamEvent, SshKnownHostsPinStore, SshTunnelConfig,
        SshViaOAuthTunnel, WireCredential, parse_rfc3339_unix_ms,
        validate_no_forbidden_secret_keys,
    },
};
use oms_contracts::SecretHandleId;
use oms_sdk::{FixedClock, HttpCredentialBroker};
use oms_security_runtime::{BrokerSecretEntry, LiveEpochFence, ScopedHttpCredentialBroker};
use tempfile::TempDir;
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::TcpStream,
    sync::Notify,
};

struct FixedDnsResolver {
    addrs: Vec<SocketAddr>,
}

#[async_trait]
impl DnsPinResolver for FixedDnsResolver {
    async fn resolve(&self, _host: &str, _port: u16) -> Result<Vec<SocketAddr>, AuthGatewayError> {
        Ok(self.addrs.clone())
    }
}

struct ControlledRefreshExecutor {
    calls: Arc<AtomicUsize>,
    gate: Option<Arc<Notify>>,
    next_access_prefix: String,
    revoke_on_call: bool,
}

#[async_trait]
impl OAuthRefreshExecutor for ControlledRefreshExecutor {
    async fn refresh_oauth(
        &self,
        provider: &str,
        _credential_id: u64,
        current: &StoredOAuthSecret,
        now_unix_ms: u64,
    ) -> Result<StoredOAuthSecret, AuthGatewayError> {
        let count = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(gate) = &self.gate {
            gate.notified().await;
        }
        if self.revoke_on_call {
            return Err(AuthGatewayError::RefreshGrantRevoked {
                provider: provider.to_owned(),
                reason: "invalid_grant: token revoked".to_owned(),
            });
        }
        let mut updated = current.clone();
        updated.access_token = SecretText::new(format!("{}-{count}", self.next_access_prefix))?;
        updated.refresh_token = Some(SecretText::new(format!("rt-rotated-secret-value-{count}"))?);
        updated.expires_at_unix_ms = now_unix_ms.saturating_add(3_600_000);
        Ok(updated)
    }
}

fn make_ed25519_key(seed_byte: u8) -> PresentedSshHostKey {
    let alg = b"ssh-ed25519";
    let mut blob = Vec::new();
    blob.extend_from_slice(&u32::try_from(alg.len()).unwrap().to_be_bytes());
    blob.extend_from_slice(alg);
    blob.extend_from_slice(&32u32.to_be_bytes());
    blob.extend_from_slice(&[seed_byte; 32]);
    PresentedSshHostKey::from_wire_blob("ssh-ed25519", blob).unwrap()
}

fn build_loopback_forwarder(
    origin: &str,
    addr: SocketAddr,
    secret_handle: Option<(&str, &str)>,
) -> PinnedHttpForwarder {
    let fence = LiveEpochFence::initial();
    let broker = ScopedHttpCredentialBroker::new(fence.clone()).unwrap();
    if let Some((handle_id, secret_val)) = secret_handle {
        let entry = BrokerSecretEntry::new(
            SecretHandleId::new(handle_id).unwrap(),
            secret_val,
            vec![origin.to_owned()],
            vec!["/v1".to_owned()],
        )
        .unwrap();
        broker.register_secret(entry).unwrap();
    }
    let broker_arc: Arc<dyn HttpCredentialBroker> = Arc::new(broker);
    let resolver: Arc<dyn DnsPinResolver> = Arc::new(FixedDnsResolver { addrs: vec![addr] });
    let epochs = Arc::new(fence);
    let policy = OriginPolicy::loopback_origin(origin).unwrap();
    PinnedHttpForwarder::new(broker_arc, resolver, epochs, policy, GatewayRedactor::new())
}

#[test]
fn wire_snapshot_strips_broker_private_secrets_and_rejects_leaked_payloads() {
    let access = SecretText::new("access-token-visible-on-wire-0001").unwrap();
    let refresh = SecretText::new("rt-private-refresh-secret-9999").unwrap();
    let client_secret = SecretText::new("cs-private-client-secret-8888").unwrap();
    let dpop_key = SecretText::new("dpop-private-jwk-secret-7777").unwrap();

    let oauth = StoredOAuthSecret::new(access, 2_000_000)
        .with_refresh_token(refresh)
        .with_client_secret(client_secret)
        .with_dpop_private_key(dpop_key)
        .with_email("alice@example.com");

    // Verify Debug redacts all secret structs.
    assert_eq!(format!("{oauth:?}"), "<redacted>");
    let payload = StoredSecretPayload::OAuth(Box::new(oauth));
    assert_eq!(format!("{payload:?}"), "<redacted>");
    let api = StoredApiKeySecret::new(SecretText::new("sk-test-api-secret-5555").unwrap());
    assert_eq!(format!("{api:?}"), "<redacted>");
    let bytes = SecretBytes::new(b"secret-raw-bytes".to_vec());
    assert_eq!(format!("{bytes:?}"), "<redacted>");

    let stored = oms_auth_gateway::StoredBrokerCredential {
        id: 1,
        provider: "anthropic".to_owned(),
        identity_key: Some("email:alice@example.com".to_owned()),
        secret: payload,
    };

    let snapshot = BrokerWireSnapshot::from_stored(
        7,
        1_000_000,
        RefresherScheduleSnapshot {
            enabled: true,
            interval_ms: 60_000,
            skew_ms: 300_000,
            next_sweep_in_ms: 10_000,
        },
        &[stored],
        &[],
    );

    // Wire Debug output must redact access tokens.
    let debug_text = format!("{snapshot:?}");
    assert!(!debug_text.contains("access-token-visible-on-wire-0001"));
    assert!(!debug_text.contains("rt-private-refresh-secret-9999"));

    let wire_bytes = snapshot.to_wire_json_bytes().unwrap();
    let wire_text = String::from_utf8(wire_bytes.clone()).unwrap();
    assert!(!wire_text.contains("rt-private-refresh-secret-9999"));
    assert!(!wire_text.contains("cs-private-client-secret-8888"));
    assert!(!wire_text.contains("dpop-private-jwk-secret-7777"));
    assert!(!wire_text.contains("refresh_token"));
    assert!(!wire_text.contains("client_secret"));
    assert!(!wire_text.contains("dpop_private_key"));
    assert!(wire_text.contains(REMOTE_REFRESH_SENTINEL));

    // Clean round-trip succeeds.
    let parsed = BrokerWireSnapshot::from_wire_json_bytes(&wire_bytes).unwrap();
    assert_eq!(parsed.generation, 7);
    assert_eq!(parsed.credentials.len(), 1);
    match &parsed.credentials[0].credential {
        WireCredential::OAuth(wire_oauth) => {
            assert_eq!(wire_oauth.refresh, REMOTE_REFRESH_SENTINEL);
            assert_eq!(
                wire_oauth.access.expose_secret(),
                "access-token-visible-on-wire-0001"
            );
        }
        WireCredential::ApiKey(_) => panic!("expected OAuth credential"),
    }

    // Any wire payload containing refresh_token, client_secret, dpop_private_key, or a real
    // refresh value must be rejected fail-closed.
    for leaked_json in [
        serde_json::json!({
            "generation": 1,
            "generated_at_unix_ms": 1,
            "server_now_unix_ms": 1,
            "refresher": { "enabled": false, "interval_ms": 0, "skew_ms": 0, "next_sweep_in_ms": 0 },
            "credentials": [{
                "id": 1,
                "provider": "anthropic",
                "identity_key": null,
                "rotates_in_ms": null,
                "credential": {
                    "type": "oauth",
                    "access": "tok",
                    "refresh": "<broker-managed>",
                    "refresh_token": "leaked-rt",
                    "expires": 100
                }
            }]
        }),
        serde_json::json!({ "client_secret": "leaked-cs" }),
        serde_json::json!({ "dpop_private_key": "leaked-dpop" }),
        serde_json::json!({ "type": "oauth", "refresh": "raw-refresh-token-leaked" }),
    ] {
        let err = validate_no_forbidden_secret_keys(&leaked_json).unwrap_err();
        assert!(matches!(err, AuthGatewayError::InvalidArgument(_)));
    }
}

#[tokio::test]
async fn single_flight_refresh_coalesces_and_rechecks_cooldown_and_count_under_lock() {
    let clock = Arc::new(FixedClock::new(100_000));
    let store = Arc::new(InMemoryBrokerStore::new(clock.clone()));
    let oauth = StoredOAuthSecret::new(
        SecretText::new("access-initial-expired-0001").unwrap(),
        100_000, // already expired at 100_000
    )
    .with_refresh_token(SecretText::new("refresh-initial-secret-0001").unwrap());
    let rows = store
        .upsert_credential(
            "openai-codex",
            StoredSecretPayload::OAuth(Box::new(oauth)),
            Some("email:bob@example.com".to_owned()),
        )
        .await
        .unwrap();
    let cred_id = rows[0].id;

    let calls = Arc::new(AtomicUsize::new(0));
    let gate = Arc::new(Notify::new());
    let executor = Arc::new(ControlledRefreshExecutor {
        calls: Arc::clone(&calls),
        gate: Some(Arc::clone(&gate)),
        next_access_prefix: "access-refreshed".to_owned(),
        revoke_on_call: false,
    });

    let policy = RefreshPolicy {
        refresh_skew_ms: 5_000,
        cooldown_ms: 10_000,
        failure_cooldown_ms: 15_000,
        max_refreshes_per_window: 2,
        rate_window_ms: 60_000,
        refresh_timeout: Duration::from_secs(5),
    };
    let coordinator = Arc::new(SingleFlightRefreshCoordinator::new(
        store.clone(),
        executor,
        clock.clone(),
        policy,
        GatewayRedactor::new(),
    ));

    // Spawn 8 concurrent refresh requests against the same credential; only 1 upstream call runs.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let coord = Arc::clone(&coordinator);
        handles.push(tokio::spawn(async move {
            coord.refresh(RefreshRequest::proactive(cred_id)).await
        }));
    }

    // Wait until the single leader enters the executor, then release it.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while calls.load(Ordering::SeqCst) == 0 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    gate.notify_waiters();

    let mut leader_count = 0usize;
    let mut coalesced_count = 0usize;
    for handle in handles {
        let outcome = handle.await.unwrap().unwrap();
        assert!(outcome.refreshed);
        if outcome.coalesced {
            coalesced_count += 1;
        } else {
            leader_count += 1;
        }
        assert_eq!(
            outcome
                .credential
                .secret
                .outbound_bearer_secret()
                .expose_secret(),
            "access-refreshed-1"
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(leader_count, 1);
    assert_eq!(coalesced_count, 7);
    assert_eq!(coordinator.metrics(cred_id).refreshes_in_window, 1);

    // Immediate forced refresh during active cooldown must be rejected under the flight lock.
    let err = coordinator
        .refresh(RefreshRequest::forced(cred_id, None, "auth-recovery"))
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        AuthGatewayError::RefreshCooldownActive {
            credential_id,
            retry_after_ms,
        } if credential_id == cred_id && retry_after_ms == 10_000
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Advance past cooldown (still inside rate window): second refresh succeeds.
    clock.advance_ms(10_000);
    let second_coord = Arc::new(SingleFlightRefreshCoordinator::new(
        store.clone(),
        Arc::new(ControlledRefreshExecutor {
            calls: Arc::clone(&calls),
            gate: None,
            next_access_prefix: "access-refreshed".to_owned(),
            revoke_on_call: false,
        }),
        clock.clone(),
        RefreshPolicy {
            refresh_skew_ms: 5_000,
            cooldown_ms: 10_000,
            failure_cooldown_ms: 15_000,
            max_refreshes_per_window: 2,
            rate_window_ms: 60_000,
            refresh_timeout: Duration::from_secs(5),
        },
        GatewayRedactor::new(),
    ));
    // Trigger 2 forced refreshes across cooldown to hit max_refreshes_per_window = 2.
    let first = second_coord
        .refresh(RefreshRequest::forced(cred_id, None, "recovery-1"))
        .await
        .unwrap();
    assert!(first.refreshed);
    clock.advance_ms(10_000);
    let second = second_coord
        .refresh(RefreshRequest::forced(cred_id, None, "recovery-2"))
        .await
        .unwrap();
    assert!(second.refreshed);

    // Third refresh after cooldown inside the same rate window must fail with RefreshLimitExceeded.
    clock.advance_ms(10_000);
    let limit_err = second_coord
        .refresh(RefreshRequest::forced(cred_id, None, "recovery-3"))
        .await
        .unwrap_err();
    assert!(matches!(
        limit_err,
        AuthGatewayError::RefreshLimitExceeded {
            credential_id,
            max_refreshes: 2,
        } if credential_id == cred_id
    ));

    // Advancing past the 60s sliding window resets the counter and allows refresh again.
    clock.advance_ms(60_000);
    let after_window = second_coord
        .refresh(RefreshRequest::forced(cred_id, None, "recovery-4"))
        .await
        .unwrap();
    assert!(after_window.refreshed);
}

#[tokio::test]
async fn single_flight_refresh_revocation_cas_disables_credential() {
    let clock = Arc::new(FixedClock::new(500_000));
    let store = Arc::new(InMemoryBrokerStore::new(clock.clone()));
    let oauth = StoredOAuthSecret::new(SecretText::new("access-revoked-0001").unwrap(), 400_000)
        .with_refresh_token(SecretText::new("refresh-revoked-0001").unwrap());
    let rows = store
        .upsert_credential(
            "anthropic",
            StoredSecretPayload::OAuth(Box::new(oauth)),
            Some("email:revoked@example.com".to_owned()),
        )
        .await
        .unwrap();
    let cred_id = rows[0].id;

    let coordinator = SingleFlightRefreshCoordinator::new(
        store.clone(),
        Arc::new(ControlledRefreshExecutor {
            calls: Arc::new(AtomicUsize::new(0)),
            gate: None,
            next_access_prefix: "unused".to_owned(),
            revoke_on_call: true,
        }),
        clock,
        RefreshPolicy::default(),
        GatewayRedactor::new(),
    );

    let err = coordinator
        .refresh(RefreshRequest::proactive(cred_id))
        .await
        .unwrap_err();
    assert!(matches!(err, AuthGatewayError::RefreshGrantRevoked { .. }));
    assert!(store.get_credential(cred_id).await.unwrap().is_none());
    let tombstones = store.list_disabled(Some("anthropic")).await.unwrap();
    assert_eq!(tombstones.len(), 1);
    assert!(tombstones[0].cause.contains("invalid_grant"));
}

#[tokio::test]
async fn auth_broker_server_and_pinned_remote_client_enforce_auth_limits_and_redaction() {
    // Non-loopback bind denied fail-closed by default.
    assert!(matches!(
        BindConfig::parse("0.0.0.0:8765", false),
        Err(AuthGatewayError::BindPolicyDenied(_))
    ));
    // Non-loopback bind without bearer auth denied even with opt-in.
    let opted_in = BindConfig::parse("0.0.0.0:8765", true).unwrap();
    assert!(matches!(
        opted_in.validate(false),
        Err(AuthGatewayError::BindPolicyDenied(_))
    ));

    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let store = Arc::new(InMemoryBrokerStore::new(clock.clone()));
    let redactor = GatewayRedactor::new();
    let refresh_calls = Arc::new(AtomicUsize::new(0));
    let coordinator = Arc::new(SingleFlightRefreshCoordinator::new(
        store.clone(),
        Arc::new(ControlledRefreshExecutor {
            calls: Arc::clone(&refresh_calls),
            gate: None,
            next_access_prefix: "broker-refreshed-access".to_owned(),
            revoke_on_call: false,
        }),
        clock.clone(),
        RefreshPolicy {
            cooldown_ms: 5_000,
            ..RefreshPolicy::default()
        },
        redactor.clone(),
    ));

    let broker_bearer = "oms-broker-test-bearer-token-0123456789";
    let config = AuthBrokerServerConfig {
        bind: BindConfig::loopback_ephemeral(),
        bearer_tokens: vec![SecretText::new(broker_bearer).unwrap()],
        version: "0.1.0-test".to_owned(),
        max_body_bytes: 2048,
        ..AuthBrokerServerConfig::default()
    };
    let handle = AuthBrokerServer::new(config, store.clone(), Some(coordinator), redactor)
        .with_clock(clock.clone())
        .start()
        .await
        .unwrap();

    let origin = handle.url();
    let addr = handle.local_addr();

    // Unauthenticated client can call healthz but is rejected with 401 on snapshot.
    let unauth_client = RemoteAuthBrokerClient::new(
        RemoteAuthBrokerClientConfig::new(&origin, None),
        build_loopback_forwarder(&origin, addr, None),
    )
    .unwrap();
    let health = unauth_client.healthz().await.unwrap();
    assert!(health.ok);
    assert_eq!(health.version.as_deref(), Some("0.1.0-test"));
    let unauth_err = unauth_client
        .fetch_snapshot(SnapshotFetchOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(unauth_err, AuthGatewayError::Unauthorized(_)));

    // Authenticated pinned client performs full broker lifecycle.
    let auth_client = RemoteAuthBrokerClient::new(
        RemoteAuthBrokerClientConfig::new(
            &origin,
            Some(SecretHandleId::new("broker-bearer").unwrap()),
        ),
        build_loopback_forwarder(&origin, addr, Some(("broker-bearer", broker_bearer))),
    )
    .unwrap();

    let oauth = StoredOAuthSecret::new(
        SecretText::new("access-token-initial-0001").unwrap(),
        1_700_000_000_000,
    )
    .with_refresh_token(SecretText::new("rt-never-returned-0001").unwrap())
    .with_client_secret(SecretText::new("cs-never-returned-0001").unwrap())
    .with_dpop_private_key(SecretText::new("dpop-never-returned-0001").unwrap())
    .with_email("dev@example.com");

    let uploaded = auth_client
        .upload_credential(
            "anthropic",
            &StoredSecretPayload::OAuth(Box::new(oauth)),
            Some("email:dev@example.com"),
        )
        .await
        .unwrap();
    assert_eq!(uploaded.len(), 1);
    let cred_id = uploaded[0].id;

    // Fetch snapshot (200), then conditional fetch (304).
    let snap_res = auth_client
        .fetch_snapshot(SnapshotFetchOptions::default())
        .await
        .unwrap();
    let (snapshot, gen1) = match snap_res {
        SnapshotFetchResult::Updated {
            snapshot,
            generation,
        } => (snapshot, generation),
        SnapshotFetchResult::NotModified { .. } => panic!("expected updated snapshot"),
    };
    assert_eq!(snapshot.credentials.len(), 1);
    let not_mod = auth_client
        .fetch_snapshot(SnapshotFetchOptions {
            if_generation_gt: Some(gen1),
            wait_ms: None,
        })
        .await
        .unwrap();
    assert_eq!(
        not_mod,
        SnapshotFetchResult::NotModified { generation: gen1 }
    );

    // Refresh via HTTP endpoint: returns redacted wire entry only.
    let refreshed = auth_client
        .refresh_credential(cred_id, Some("auth-recovery"))
        .await
        .unwrap();
    match &refreshed.credential {
        WireCredential::OAuth(wire) => {
            assert_eq!(wire.refresh, REMOTE_REFRESH_SENTINEL);
            assert_eq!(wire.access.expose_secret(), "broker-refreshed-access-1");
        }
        WireCredential::ApiKey(_) => panic!("expected OAuth"),
    }

    // Block upsert / delete / delete_all round-trip.
    auth_client
        .upsert_credential_block(&CredentialBlockRecord {
            credential_id: cred_id,
            provider_key: "anthropic:oauth".to_owned(),
            block_scope: "shared".to_owned(),
            blocked_until_unix_ms: 1_700_000_600_000,
            updated_at_unix_ms: None,
        })
        .await
        .unwrap();
    auth_client
        .delete_credential_block(cred_id, "anthropic:oauth", "shared")
        .await
        .unwrap();
    auth_client.delete_credential_blocks(cred_id).await.unwrap();

    // Observed usage report and summary.
    auth_client
        .report_observed_usage(&ObservedUsageReport {
            install_id: "inst-1".to_owned(),
            hostname: Some("workstation".to_owned()),
            app: Some("oms".to_owned()),
            entries: vec![ObservedUsageEntry {
                at_unix_ms: 1_700_000_000_500,
                provider: "anthropic".to_owned(),
                model: "claude-sonnet-4".to_owned(),
                requests: 3,
                input_tokens: 1_200,
                output_tokens: 450,
                cache_read_tokens: 0,
                cache_write_tokens: 0,
            }],
        })
        .await
        .unwrap();
    let summaries = auth_client.fetch_client_usage_summary(0).await.unwrap();
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].requests, 3);
    assert_eq!(summaries[0].input_tokens, 1_200);

    // CAS disable rejects wrong fingerprint (409), succeeds on matching fingerprint (200).
    let mismatch = auth_client
        .disable_credential_if_matches(cred_id, "wrong-fingerprint", "stale")
        .await
        .unwrap();
    assert_eq!(mismatch, DisableIfMatchesOutcome::Mismatch);

    let current_row = store.get_credential(cred_id).await.unwrap().unwrap();
    let current_fp = bearer_fingerprint(&current_row.secret);
    let disabled = auth_client
        .disable_credential_if_matches(cred_id, &current_fp, "operator-retired")
        .await
        .unwrap();
    assert_eq!(disabled, DisableIfMatchesOutcome::Disabled);
    let tombstones = auth_client
        .list_disabled_credentials(Some("anthropic"))
        .await
        .unwrap();
    assert_eq!(tombstones.len(), 1);
    assert_eq!(tombstones[0].cause, "operator-retired");

    // Oversized body (> 2048 bytes) rejected with 413 Payload Too Large.
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let huge_body = "x".repeat(4096);
    let raw_req = format!(
        "POST /v1/credential HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {broker_bearer}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{huge_body}",
        huge_body.len()
    );
    stream.write_all(raw_req.as_bytes()).await.unwrap();
    let mut raw_resp = Vec::new();
    stream.read_to_end(&mut raw_resp).await.unwrap();
    let resp_text = String::from_utf8_lossy(&raw_resp);
    assert!(resp_text.starts_with("HTTP/1.1 413 "), "got: {resp_text}");

    // Verify SSE snapshot stream frame encoding/decoding.
    let sse_frame = SnapshotStreamEvent::Snapshot(snapshot.clone())
        .to_sse_frame()
        .unwrap();
    let parsed_events =
        RemoteAuthBrokerClient::parse_snapshot_sse_body(sse_frame.as_bytes()).unwrap();
    assert_eq!(parsed_events.len(), 1);
    assert!(matches!(
        &parsed_events[0],
        SnapshotStreamEvent::Snapshot(snap) if snap.generation == gen1
    ));

    handle.shutdown().await;
}

#[test]
fn encrypted_snapshot_cache_roundtrips_detects_tampering_and_expires_on_ttl() {
    let dir = TempDir::new().unwrap();
    let cache_path = dir.path().join("snapshot.cache");
    let clock = Arc::new(FixedClock::new(1_000_000));
    let cache = EncryptedSnapshotCache::new(clock.clone());
    let token = SecretText::new("cache-bearer-token-0123456789").unwrap();
    let wrong_token = SecretText::new("wrong-bearer-token-0123456789").unwrap();

    let stored = oms_auth_gateway::StoredBrokerCredential {
        id: 42,
        provider: "openai-codex".to_owned(),
        identity_key: None,
        secret: StoredSecretPayload::OAuth(Box::new(
            StoredOAuthSecret::new(SecretText::new("access-cached-0001").unwrap(), 1_600_000)
                .with_refresh_token(SecretText::new("refresh-never-cached").unwrap()),
        )),
    };
    let snapshot = BrokerWireSnapshot::from_stored(
        3,
        1_000_000,
        RefresherScheduleSnapshot {
            enabled: true,
            interval_ms: 60_000,
            skew_ms: 300_000,
            next_sweep_in_ms: 50_000,
        },
        &[stored],
        &[],
    );
    let initial_rotates = snapshot.credentials[0].rotates_in_ms.unwrap();
    cache
        .write(&cache_path, "http://127.0.0.1:8765", &token, &snapshot)
        .unwrap();

    // Advance 5_000ms and read back: decrypts and rebases rotates_in_ms.
    clock.advance_ms(5_000);
    let loaded = cache
        .read(&cache_path, "http://127.0.0.1:8765", &token, 60_000)
        .unwrap()
        .unwrap();
    assert_eq!(loaded.generation, 3);
    assert_eq!(
        loaded.credentials[0].rotates_in_ms.unwrap(),
        initial_rotates.saturating_sub(5_000)
    );

    // Wrong URL (AAD mismatch) or wrong bearer token fails closed to None.
    assert!(
        cache
            .read(&cache_path, "http://127.0.0.1:9999", &token, 60_000)
            .unwrap()
            .is_none()
    );
    assert!(
        cache
            .read(&cache_path, "http://127.0.0.1:8765", &wrong_token, 60_000)
            .unwrap()
            .is_none()
    );

    // Past TTL expires to None.
    clock.advance_ms(60_000);
    assert!(
        cache
            .read(&cache_path, "http://127.0.0.1:8765", &token, 60_000)
            .unwrap()
            .is_none()
    );
}

#[test]
fn ssh_via_oauth_tunnel_enforces_sha256_pinning_and_blocks_option_injection() {
    let dir = TempDir::new().unwrap();
    let known_hosts_path = dir.path().join("known_hosts");
    let valid_key = make_ed25519_key(0x42);
    let rogue_key = make_ed25519_key(0x99);
    let revoked_key = make_ed25519_key(0x13);

    let known_hosts_text = format!(
        "{}\n@revoked broker.internal {} {}\n",
        valid_key.to_known_hosts_line("broker.internal", 22),
        revoked_key.algorithm,
        base64::Engine::encode(
            &base64::engine::general_purpose::STANDARD,
            &revoked_key.wire_blob
        )
    );
    std::fs::write(&known_hosts_path, &known_hosts_text).unwrap();

    let store = SshKnownHostsPinStore::parse_known_hosts(&known_hosts_text).unwrap();
    let verified = store
        .verify_host_key("broker.internal", 22, &valid_key)
        .unwrap();
    assert_eq!(verified.sha256_fingerprint, valid_key.sha256_fingerprint);

    // Zero TOFU: unknown host fails closed.
    assert!(matches!(
        store.verify_host_key("unpinned.internal", 22, &valid_key),
        Err(AuthGatewayError::UnknownHostKey { .. })
    ));
    // Wrong key fails closed with HostKeyMismatch.
    assert!(matches!(
        store.verify_host_key("broker.internal", 22, &rogue_key),
        Err(AuthGatewayError::HostKeyMismatch { .. })
    ));
    // Revoked key fails closed with RevokedHostKey.
    assert!(matches!(
        store.verify_host_key("broker.internal", 22, &revoked_key),
        Err(AuthGatewayError::RevokedHostKey { .. })
    ));

    // Option injection & ProxyCommand injection blocked across destinations and hosts.
    for malicious in [
        "-oProxyCommand=id",
        "alice@-oProxyCommand=sh",
        "-F/tmp/evil",
        "alice@broker.internal;id",
        "alice@broker.internal ProxyCommand=id",
        "alice:password@broker.internal",
    ] {
        assert!(
            matches!(
                ParsedSshDestination::parse(malicious),
                Err(AuthGatewayError::OptionInjectionBlocked(_))
            ),
            "expected injection block for `{malicious}`"
        );
    }

    // Tunnel construction fails closed when target host is not pinned.
    let unpinned_err = SshViaOAuthTunnel::new(SshTunnelConfig {
        via: "ops@unpinned.internal".to_owned(),
        provider: "anthropic".to_owned(),
        callback_port: 14_555,
        known_hosts_path: known_hosts_path.clone(),
        known_hosts: store.clone(),
        remote_binary: "oms".to_owned(),
    })
    .unwrap_err();
    assert!(matches!(
        unpinned_err,
        AuthGatewayError::UnknownHostKey { .. }
    ));

    // Valid pinned tunnel emits hardened argv with `--` terminator, GlobalKnownHostsFile=/dev/null,
    // and loopback forward.
    let tunnel = SshViaOAuthTunnel::new(SshTunnelConfig {
        via: "ops@broker.internal".to_owned(),
        provider: "anthropic".to_owned(),
        callback_port: 14_555,
        known_hosts_path: known_hosts_path.clone(),
        known_hosts: store.clone(),
        remote_binary: "oms".to_owned(),
    })
    .unwrap();
    let argv = tunnel.build_ssh_argv();
    let expected_null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    assert!(argv.contains(&format!("GlobalKnownHostsFile={expected_null}")));
    assert!(argv.contains(&"StrictHostKeyChecking=yes".to_owned()));
    assert!(argv.contains(&"ProxyCommand=none".to_owned()));
    assert!(argv.contains(&"PermitLocalCommand=no".to_owned()));
    assert!(argv.contains(&"ClearAllForwardings=yes".to_owned()));
    assert!(argv.contains(&"ExitOnForwardFailure=yes".to_owned()));
    assert!(argv.contains(&"127.0.0.1:14555:127.0.0.1:14555".to_owned()));
    let sep_idx = argv.iter().position(|arg| arg == "--").unwrap();
    assert_eq!(argv[sep_idx + 1], "ops@broker.internal");

    // known_hosts paths containing OpenSSH token/quoting metacharacters fail closed.
    for bad_name in ["hosts%h", "hosts=evil", "hosts\"quote", "hosts'quote"] {
        let bad_path = dir.path().join(bad_name);
        let err = SshViaOAuthTunnel::new(SshTunnelConfig {
            via: "ops@broker.internal".to_owned(),
            provider: "anthropic".to_owned(),
            callback_port: 14_555,
            known_hosts_path: bad_path,
            known_hosts: store.clone(),
            remote_binary: "oms".to_owned(),
        })
        .unwrap_err();
        assert!(
            matches!(err, AuthGatewayError::OptionInjectionBlocked(_)),
            "expected injection block for known_hosts name `{bad_name}`, got {err:?}"
        );
    }

    // Post-canonicalize validation blocks a clean symlink targeting a path with whitespace or `%`.
    #[cfg(unix)]
    {
        for target_name in ["real path.hosts", "real%token.hosts"] {
            let target_path = dir.path().join(target_name);
            std::fs::write(&target_path, &known_hosts_text).unwrap();
            let link_name = if target_name.contains('%') {
                "clean_pct_link"
            } else {
                "clean_space_link"
            };
            let link_path = dir.path().join(link_name);
            std::os::unix::fs::symlink(&target_path, &link_path).unwrap();
            let err = SshViaOAuthTunnel::new(SshTunnelConfig {
                via: "ops@broker.internal".to_owned(),
                provider: "anthropic".to_owned(),
                callback_port: 14_555,
                known_hosts_path: link_path,
                known_hosts: store.clone(),
                remote_binary: "oms".to_owned(),
            })
            .unwrap_err();
            assert!(
                matches!(err, AuthGatewayError::OptionInjectionBlocked(_)),
                "expected post-canonicalize block for symlink -> `{target_name}`, got {err:?}"
            );
        }
    }
}

#[tokio::test]
async fn cliproxy_api_importer_imports_valid_entries_and_skips_malformed_or_disabled() {
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("claude-alice.json"),
        serde_json::json!({
            "type": "claude",
            "access_token": "sk-ant-oat01-import-access-0001",
            "refresh_token": "sk-ant-ort01-import-refresh-0001",
            "expired": "2027-01-15T12:30:45.250Z",
            "email": "alice@example.com"
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("codex-bob.json"),
        serde_json::json!({
            "type": "codex",
            "access_token": "codex-access-disabled-0002",
            "refresh_token": "codex-refresh-disabled-0002",
            "expired": "2027-01-15T14:30:45+02:00",
            "email": "bob@example.com",
            "disabled": true
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(dir.path().join("corrupt.json"), "{not-valid-json").unwrap();

    let importer = CliProxyApiImporter::new();
    let plan = importer
        .plan_directory(dir.path(), &CliProxyImportOptions::default())
        .unwrap();
    assert_eq!(plan.entries.len(), 1);
    assert_eq!(plan.skipped.len(), 2);
    assert_eq!(plan.entries[0].provider, "anthropic");
    assert_eq!(plan.entries[0].email.as_deref(), Some("alice@example.com"));
    assert_eq!(
        plan.entries[0].expires_at_unix_ms,
        parse_rfc3339_unix_ms("2027-01-15T12:30:45.250Z").unwrap()
    );
    // Offset +02:00 equals 12:30:45Z.
    assert_eq!(
        parse_rfc3339_unix_ms("2027-01-15T14:30:45+02:00").unwrap(),
        parse_rfc3339_unix_ms("2027-01-15T12:30:45Z").unwrap()
    );
    // Debug must redact imported secret material.
    let plan_debug = format!("{plan:?}");
    assert!(!plan_debug.contains("sk-ant-oat01-import-access-0001"));
    assert!(!plan_debug.contains("sk-ant-ort01-import-refresh-0001"));

    let store = InMemoryBrokerStore::default();
    let report = importer.import_into_store(&store, &plan).await.unwrap();
    assert_eq!(report.imported_count, 1);
    assert_eq!(report.skipped_count, 2);
    assert_eq!(report.providers, vec!["anthropic".to_owned()]);
    assert_eq!(store.list_credentials().await.unwrap().len(), 1);

    // Enabling include_disabled imports the disabled codex entry as well.
    let plan_with_disabled = importer
        .plan_directory(
            dir.path(),
            &CliProxyImportOptions {
                provider_override: None,
                include_disabled: true,
            },
        )
        .unwrap();
    assert_eq!(plan_with_disabled.entries.len(), 2);
    let mut providers: Vec<String> = plan_with_disabled
        .entries
        .iter()
        .map(|entry| entry.provider.clone())
        .collect();
    providers.sort();
    assert_eq!(providers, vec!["anthropic", "openai-codex"]);
    let _unused: BTreeMap<String, String> = BTreeMap::new();
}
