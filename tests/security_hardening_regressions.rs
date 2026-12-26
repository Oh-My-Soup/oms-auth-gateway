//! Regression tests for auth-gateway CORS isolation, post-turn `TokenUsage` quota enforcement,
//! DNS timeout / post-response redirect / IPv6 SSRF hardening, non-UTF-8 secret redaction, and
//! bounded stdio task reaping.

#![cfg(feature = "gateway")]

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use oms_auth_gateway::{
    AuthGatewayError, BindConfig, DnsPinResolver, GatewayRedactor, InMemoryBrokerStore,
    OriginPolicy, PinnedHttpForwarder, PinnedHttpRequest, SecretText,
    gateway::{
        AuthGatewayRouter, AuthGatewayServer, AuthGatewayServerConfig, AuthenticatedClient,
        CanonicalGatewayRequest, ClientQuota, GatewayClientRegistry, GatewayModelDescriptor,
        GatewayProtocol, GatewayUpstreamOutcome, GatewayUpstreamPort, ProviderScope, RouteScope,
        ScopedClientToken, StdioGatewayTransport, StdioTransportConfig,
    },
};
use oms_contracts::{
    ContentBlock, HttpBrokerRequest, HttpBrokerResponse, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, TokenUsage,
};
use oms_sdk::{FixedClock, HttpCredentialBroker, SdkError};
use oms_security_runtime::{LiveEpochFence, ScopedHttpCredentialBroker};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _, BufReader},
    net::TcpStream,
};

struct FixedUsageUpstream {
    input_tokens: u64,
    output_tokens: u64,
}

#[async_trait]
impl GatewayUpstreamPort for FixedUsageUpstream {
    async fn dispatch(
        &self,
        request: CanonicalGatewayRequest,
        _model: &GatewayModelDescriptor,
        _credential: Option<&oms_auth_gateway::StoredBrokerCredential>,
    ) -> Result<GatewayUpstreamOutcome, AuthGatewayError> {
        let turn = ProviderTurnResult {
            response_id: Some("resp-quota-1".to_owned()),
            assistant_content: vec![ContentBlock::Text {
                text: "ok".to_owned(),
            }],
            tool_calls: Vec::new(),
            finish_reason: ProviderFinishReason::Stop,
            usage: TokenUsage {
                input_tokens: self.input_tokens,
                output_tokens: self.output_tokens,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
            },
            replay_attachments: Vec::new(),
            continuation: None,
        };
        if request.stream {
            Ok(GatewayUpstreamOutcome::Stream(vec![
                ProviderEvent::TextDelta {
                    delta: "ok".to_owned(),
                },
                ProviderEvent::Completed(turn),
            ]))
        } else {
            Ok(GatewayUpstreamOutcome::Buffered(Box::new(turn)))
        }
    }
}

struct StallingDnsResolver;

#[async_trait]
impl DnsPinResolver for StallingDnsResolver {
    async fn resolve(&self, _host: &str, _port: u16) -> Result<Vec<SocketAddr>, AuthGatewayError> {
        tokio::time::sleep(Duration::from_secs(30)).await;
        Ok(Vec::new())
    }
}

struct StaticDnsResolver {
    addrs: Vec<SocketAddr>,
}

#[async_trait]
impl DnsPinResolver for StaticDnsResolver {
    async fn resolve(&self, _host: &str, _port: u16) -> Result<Vec<SocketAddr>, AuthGatewayError> {
        Ok(self.addrs.clone())
    }
}

struct SyntheticPinnedBroker {
    status: u16,
    redirect_count: u8,
}

#[async_trait]
impl HttpCredentialBroker for SyntheticPinnedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::CapabilityDenied(
            "unpinned execute_http must not be called".to_owned(),
        ))
    }

    async fn execute_http_pinned(
        &self,
        req: HttpBrokerRequest,
        _pinned_addrs: &[SocketAddr],
    ) -> Result<HttpBrokerResponse, SdkError> {
        Ok(HttpBrokerResponse {
            status: self.status,
            headers: BTreeMap::new(),
            body: Vec::new(),
            final_url: req.url,
            redirect_count: self.redirect_count,
        })
    }
}

fn sample_model() -> Vec<GatewayModelDescriptor> {
    vec![GatewayModelDescriptor {
        provider: "anthropic".to_owned(),
        model_id: "claude-sonnet-4".to_owned(),
        display_name: "Claude Sonnet 4".to_owned(),
        native_protocol: GatewayProtocol::AnthropicMessages,
        context_length: Some(200_000),
        max_output_tokens: Some(8_192),
        supports_tools: true,
    }]
}

async fn send_raw_http_full(addr: SocketAddr, raw_req: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(raw_req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    let text = String::from_utf8_lossy(&buf).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    (status, head.to_owned(), body.to_owned())
}

#[tokio::test]
async fn auth_gateway_server_omits_wildcard_cors_by_default_and_enforces_explicit_origin_allowlist()
{
    let store = Arc::new(InMemoryBrokerStore::default());
    let unauth_registry = Arc::new(GatewayClientRegistry::new(&[], None).unwrap());
    let unauth_router = Arc::new(AuthGatewayRouter::new(
        store.clone(),
        Arc::new(FixedUsageUpstream {
            input_tokens: 10,
            output_tokens: 5,
        }),
        unauth_registry,
        sample_model(),
        GatewayRedactor::new(),
    ));

    // 1. Unauthenticated localhost gateway rejects any CORS allow-list fail-closed.
    let unauth_cors_err = AuthGatewayServer::new(
        AuthGatewayServerConfig {
            bind: BindConfig::loopback_ephemeral(),
            allowed_cors_origins: vec!["https://console.example.com".to_owned()],
            ..AuthGatewayServerConfig::default()
        },
        unauth_router.clone(),
    )
    .start()
    .await
    .unwrap_err();
    assert!(matches!(
        unauth_cors_err,
        AuthGatewayError::BindPolicyDenied(_)
    ));

    // 2. Unauthenticated localhost gateway emits ZERO Access-Control-* headers and blocks OPTIONS.
    let handle = AuthGatewayServer::new(
        AuthGatewayServerConfig {
            bind: BindConfig::loopback_ephemeral(),
            ..AuthGatewayServerConfig::default()
        },
        unauth_router,
    )
    .start()
    .await
    .unwrap();
    let addr = handle.local_addr();

    let (opt_status, opt_head, _) = send_raw_http_full(
        addr,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(opt_status, 403);
    assert!(!opt_head.to_ascii_lowercase().contains("access-control-"));

    let (get_status, get_head, _) = send_raw_http_full(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(get_status, 200);
    assert!(!get_head.to_ascii_lowercase().contains("access-control-"));
    handle.shutdown().await;

    // 3. Authenticated gateway rejects wildcard "*" and enforces explicit trusted origin allowlist.
    let admin = SecretText::new("gw-cors-admin-token-0123456789").unwrap();
    let auth_registry = Arc::new(GatewayClientRegistry::new(&[admin], None).unwrap());
    let auth_router = Arc::new(AuthGatewayRouter::new(
        store,
        Arc::new(FixedUsageUpstream {
            input_tokens: 10,
            output_tokens: 5,
        }),
        auth_registry,
        sample_model(),
        GatewayRedactor::new(),
    ));

    let wildcard_err = AuthGatewayServer::new(
        AuthGatewayServerConfig {
            bind: BindConfig::loopback_ephemeral(),
            allowed_cors_origins: vec!["*".to_owned()],
            ..AuthGatewayServerConfig::default()
        },
        auth_router.clone(),
    )
    .start()
    .await
    .unwrap_err();
    assert!(matches!(
        wildcard_err,
        AuthGatewayError::BindPolicyDenied(_)
    ));

    let auth_handle = AuthGatewayServer::new(
        AuthGatewayServerConfig {
            bind: BindConfig::loopback_ephemeral(),
            allowed_cors_origins: vec!["https://console.example.com".to_owned()],
            ..AuthGatewayServerConfig::default()
        },
        auth_router,
    )
    .start()
    .await
    .unwrap();
    let auth_addr = auth_handle.local_addr();

    let (trusted_status, trusted_head, _) = send_raw_http_full(
        auth_addr,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://console.example.com\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(trusted_status, 204);
    assert!(
        trusted_head
            .to_ascii_lowercase()
            .contains("access-control-allow-origin: https://console.example.com")
    );
    assert!(trusted_head.to_ascii_lowercase().contains("vary: origin"));

    let (untrusted_status, untrusted_head, _) = send_raw_http_full(
        auth_addr,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(untrusted_status, 403);
    assert!(
        !untrusted_head
            .to_ascii_lowercase()
            .contains("access-control-")
    );
    auth_handle.shutdown().await;
}

#[tokio::test]
async fn gateway_token_quota_reconciles_actual_turn_usage_and_blocks_omitted_max_tokens_bypass() {
    let clock = Arc::new(FixedClock::new(1_000_000));
    let store = Arc::new(InMemoryBrokerStore::new(clock.clone()));
    let token_raw = SecretText::new("gw-token-quota-client-secret-0001").unwrap();
    let scoped = ScopedClientToken::from_raw_token(
        "quota-client",
        &token_raw,
        ProviderScope::AllowList(BTreeSet::from(["anthropic".to_owned()])),
        RouteScope::AllInference,
        ClientQuota {
            max_requests: None,
            max_tokens: Some(100),
            window_ms: 60_000,
        },
    )
    .unwrap();
    let registry = Arc::new(GatewayClientRegistry::new(&[], Some(vec![scoped])).unwrap());
    let router = AuthGatewayRouter::new(
        store,
        Arc::new(FixedUsageUpstream {
            input_tokens: 42,
            output_tokens: 18,
        }),
        registry.clone(),
        sample_model(),
        GatewayRedactor::new(),
    )
    .with_clock(clock);

    let caller = registry
        .authenticate(Some(token_raw.expose_secret()), 1_000_000)
        .unwrap();

    // Turn 1: omit `max_tokens` completely — must still reconcile actual 42+18 = 60 tokens!
    let omitted_body =
        br#"{"model":"anthropic/claude-sonnet-4","messages":[{"role":"user","content":"turn 1"}]}"#;
    let r1 = router
        .route(
            "POST",
            "/v1/chat/completions",
            &BTreeMap::new(),
            omitted_body,
            &caller,
        )
        .await;
    assert_eq!(r1.status.as_u16(), 200);
    assert_eq!(
        registry.quota_usage("quota-client").unwrap().tokens_used,
        60
    );

    // Turn 2: streaming turn with `max_tokens: 1` attempting to under-report input tokens —
    // reconciles to actual 60 + 60 = 120 (>= 100 quota).
    let stream_underreport = br#"{"model":"anthropic/claude-sonnet-4","max_tokens":1,"stream":true,"messages":[{"role":"user","content":"turn 2"}]}"#;
    let r2 = router
        .route(
            "POST",
            "/v1/chat/completions",
            &BTreeMap::new(),
            stream_underreport,
            &caller,
        )
        .await;
    assert_eq!(r2.status.as_u16(), 200);
    assert_eq!(
        registry.quota_usage("quota-client").unwrap().tokens_used,
        120
    );

    // Turn 3: subsequent request omitting `max_tokens` MUST fail closed with 429 QuotaExceeded!
    let r3 = router
        .route(
            "POST",
            "/v1/chat/completions",
            &BTreeMap::new(),
            omitted_body,
            &caller,
        )
        .await;
    assert_eq!(r3.status.as_u16(), 429);
}

#[tokio::test]
async fn pinned_http_forwarder_enforces_dns_timeout_post_response_redirects_and_ipv6_ssrf_edges() {
    let fence = LiveEpochFence::initial();
    let epochs = Arc::new(fence.clone());
    let redactor = GatewayRedactor::new();

    // 1. Stalling DNS resolver times out cleanly under bounded timeout.
    let timeout_forwarder = PinnedHttpForwarder::new(
        Arc::new(ScopedHttpCredentialBroker::new(fence.clone()).unwrap()),
        Arc::new(StallingDnsResolver),
        epochs.clone(),
        OriginPolicy::strict_https(&["https://api.example.com".to_owned()]).unwrap(),
        redactor.clone(),
    );
    let dns_err = timeout_forwarder
        .send(PinnedHttpRequest {
            method: "GET".to_owned(),
            url: "https://api.example.com/v1/models".to_owned(),
            headers: BTreeMap::new(),
            body: Vec::new(),
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            credential_scope: None,
            timeout_ms: 50,
        })
        .await
        .unwrap_err();
    assert!(matches!(dns_err, AuthGatewayError::Timeout(_)));

    // 2. Post-response redirect check rejects redirect_count > 0 or 301/302/303/307/308, while
    // preserving 304 Not Modified for broker ETag caching.
    let public_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)), 443);
    for (status, redirect_count, expect_ok) in [
        (304, 0, true),
        (200, 1, false),
        (301, 0, false),
        (302, 0, false),
        (303, 0, false),
        (307, 0, false),
        (308, 0, false),
    ] {
        let forwarder = PinnedHttpForwarder::new(
            Arc::new(SyntheticPinnedBroker {
                status,
                redirect_count,
            }),
            Arc::new(StaticDnsResolver {
                addrs: vec![public_addr],
            }),
            epochs.clone(),
            OriginPolicy::strict_https(&["https://api.example.com".to_owned()]).unwrap(),
            redactor.clone(),
        );
        let res = forwarder
            .send(PinnedHttpRequest {
                method: "GET".to_owned(),
                url: "https://api.example.com/v1/snapshot".to_owned(),
                headers: BTreeMap::new(),
                body: Vec::new(),
                secret_handle: None,
                credential_header: None,
                credential_prefix: None,
                credential_scope: None,
                timeout_ms: 5_000,
            })
            .await;
        if expect_ok {
            assert_eq!(res.unwrap().status, 304);
        } else {
            assert!(
                matches!(res, Err(AuthGatewayError::UpstreamDenied(_))),
                "expected UpstreamDenied for status={status}, redirects={redirect_count}"
            );
        }
    }

    // 3. IPv6 SSRF edge cases:
    //    - IPv4-mapped loopback rejected EVEN under loopback_origin policy!
    let loopback_policy = OriginPolicy::loopback_origin("http://localhost:8765").unwrap();
    let mapped_loopback: SocketAddr = "[::ffff:127.0.0.1]:8765".parse().unwrap();
    assert!(matches!(
        loopback_policy.validate_resolved_addrs_for_target(&[mapped_loopback], 8765, true),
        Err(AuthGatewayError::UpstreamDenied(_))
    ));

    //    - Teredo server IPv4 pointing to 169.254.169.254 (public client 93.184.216.34 = !a247:!27dd),
    //      IPv6 site-local fec0::1, and RFC 9637 documentation 3fff::1 all fail closed!
    let strict_policy =
        OriginPolicy::strict_https(&["https://api.example.com".to_owned()]).unwrap();
    for forbidden in [
        "[2001:0000:a9fe:a9fe:8000:0000:a247:27dd]:443",
        "[fec0::1]:443",
        "[3fff::1]:443",
    ] {
        let addr: SocketAddr = forbidden.parse().unwrap();
        assert!(
            matches!(
                strict_policy.validate_resolved_addrs_for_target(&[addr], 443, false),
                Err(AuthGatewayError::UpstreamDenied(_))
            ),
            "expected SSRF denial for {forbidden}"
        );
    }

    // 4. Non-UTF-8 bytes never disable generic secret pattern scrubbing, and scrubbed_excerpt
    // sanitizes ANSI escape sequences and truncates safely on UTF-8 char boundaries.
    let non_utf8_leak =
        b"\xff\xfe\x1b[31mAuthorization: Bearer sk-ant-api03-nonutf8secretleak9999999999\x1b[0m \xc3\xa9\xc3\xa9\x80";
    let scrubbed_bytes = redactor.scrub_bytes(non_utf8_leak);
    assert!(
        !scrubbed_bytes
            .windows(24)
            .any(|win| win == b"nonutf8secretleak9999999")
    );
    let excerpt = timeout_forwarder.scrubbed_excerpt(non_utf8_leak, 64);
    assert!(!excerpt.contains("nonutf8secretleak9999999"));
    assert!(!excerpt.contains("\x1b[31m"));
    assert!(excerpt.len() <= 64);
    // Multibyte UTF-8 truncation never splits a character.
    let multi_excerpt = timeout_forwarder.scrubbed_excerpt("éééé".as_bytes(), 3);
    assert_eq!(multi_excerpt, "é");
}

#[tokio::test]
async fn stdio_gateway_transport_continuously_reaps_completed_tasks_across_many_frames() {
    let store = Arc::new(InMemoryBrokerStore::default());
    let registry = Arc::new(GatewayClientRegistry::new(&[], None).unwrap());
    let router = Arc::new(AuthGatewayRouter::new(
        store,
        Arc::new(FixedUsageUpstream {
            input_tokens: 5,
            output_tokens: 5,
        }),
        registry,
        sample_model(),
        GatewayRedactor::new(),
    ));
    let transport = StdioGatewayTransport::new(
        StdioTransportConfig {
            version: "0.1.0-reap".to_owned(),
            max_line_bytes: 4096,
            max_in_flight: 2,
            request_timeout: Duration::from_secs(5),
        },
        router,
    );

    let mut input = String::new();
    for idx in 1u32..=32 {
        writeln!(input, "{{\"id\":{idx},\"path\":\"/v1/models\"}}").unwrap();
    }
    let reader = BufReader::new(std::io::Cursor::new(input.into_bytes()));
    let (mut client_read, server_write) = tokio::io::duplex(256 * 1024);
    let serve_task = tokio::spawn(async move {
        transport
            .serve(reader, server_write, AuthenticatedClient::GatewayAdmin)
            .await
            .unwrap();
    });

    let mut out_bytes = Vec::new();
    client_read.read_to_end(&mut out_bytes).await.unwrap();
    serve_task.await.unwrap();

    let lines: Vec<Value> = String::from_utf8(out_bytes)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect();
    // 1 ready frame + 32 responses.
    assert_eq!(lines.len(), 33);
    assert_eq!(lines[0]["ready"], json!(true));
    assert!(lines[1..].iter().all(|resp| resp["status"] == json!(200)));
}
