//! Integration tests for auth-gateway scoped client tokens, protocol translation, DNS-pinned
//! upstream forwarding with `RedirectPolicy::DenyAll`, `oms-redaction-kernel` scrubbing, HTTP
//! server, JSONL stdio transport, and sequential strict health checker.

#![cfg(feature = "gateway")]

use std::{
    collections::{BTreeMap, BTreeSet},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use oms_auth_gateway::{
    AuthGatewayError, BindConfig, BrokerStorePort, DnsPinResolver, GatewayRedactor,
    InMemoryBrokerStore, OriginPolicy, PinnedHttpForwarder, PinnedHttpRequest, SecretText,
    StoredApiKeySecret, StoredOAuthSecret, StoredSecretPayload,
    gateway::{
        AuthGatewayRouter, AuthGatewayServer, AuthGatewayServerConfig, AuthenticatedClient,
        CanonicalGatewayRequest, ClientQuota, CredentialHealthStatus, GatewayClientRegistry,
        GatewayHealthChecker, GatewayModelDescriptor, GatewayProbePort, GatewayProtocol,
        GatewayRoute, GatewayUpstreamOutcome, GatewayUpstreamPort, HealthCheckConfig,
        HealthCheckMode, ModelScope, PinnedUpstreamForwarder, ProbeOutcome, ProtocolTranslator,
        ProviderScope, RouteScope, ScopedClientToken, StdioGatewayTransport, StdioTransportConfig,
        has_misplaced_bearer,
    },
    store_port::CredentialBlockRecord,
};
use oms_contracts::{
    ContentBlock, ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse, LogicalCallId,
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderTurnResult, SecretHandleId,
    TokenUsage, ToolCallSpec,
};
use oms_sdk::{FixedClock, HttpCredentialBroker, SdkError};
use oms_security_runtime::{BrokerSecretEntry, LiveEpochFence, ScopedHttpCredentialBroker};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _, BufReader},
    net::{TcpListener, TcpStream},
};

struct StaticDnsResolver {
    addrs: Vec<SocketAddr>,
}

#[async_trait]
impl DnsPinResolver for StaticDnsResolver {
    async fn resolve(&self, _host: &str, _port: u16) -> Result<Vec<SocketAddr>, AuthGatewayError> {
        Ok(self.addrs.clone())
    }
}

struct UnpinnedOnlyBroker;

#[async_trait]
impl HttpCredentialBroker for UnpinnedOnlyBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: b"should-never-be-called".to_vec(),
            final_url: "https://api.example.com/v1/chat".to_owned(),
            redirect_count: 0,
        })
    }
}

struct EchoUpstream {
    leaked_secret_in_reply: Option<String>,
}

#[async_trait]
impl GatewayUpstreamPort for EchoUpstream {
    async fn dispatch(
        &self,
        request: CanonicalGatewayRequest,
        model: &GatewayModelDescriptor,
        _credential: Option<&oms_auth_gateway::StoredBrokerCredential>,
    ) -> Result<GatewayUpstreamOutcome, AuthGatewayError> {
        let secret_suffix = self
            .leaked_secret_in_reply
            .as_deref()
            .map_or_else(String::new, |sec| format!(" secret={sec}"));
        let reply_text = format!(
            "echo:{}:{}{secret_suffix}",
            model.qualified_id(),
            request.messages.len()
        );
        let tool_call = ToolCallSpec {
            logical_call_id: LogicalCallId::new(1),
            provider_call_id: Some(ProviderCallId::new("call_weather_1").unwrap()),
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: "get_weather".to_owned(),
            arguments_json: json!({ "city": "Tokyo" }),
        };
        let turn = ProviderTurnResult {
            response_id: Some("up-1".to_owned()),
            assistant_content: vec![
                ContentBlock::Reasoning {
                    text: "considering request".to_owned(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: reply_text.clone(),
                },
                ContentBlock::ToolCall(tool_call.clone()),
            ],
            tool_calls: vec![tool_call.clone()],
            finish_reason: ProviderFinishReason::ToolCalls,
            usage: TokenUsage {
                input_tokens: 42,
                output_tokens: 18,
                cached_input_tokens: 5,
                reasoning_tokens: 4,
            },
            replay_attachments: Vec::new(),
            continuation: None,
        };
        if request.stream {
            Ok(GatewayUpstreamOutcome::Stream(vec![
                ProviderEvent::ReasoningDelta {
                    delta: "considering request".to_owned(),
                },
                ProviderEvent::TextDelta { delta: reply_text },
                ProviderEvent::ToolCallProposed(tool_call),
                ProviderEvent::Completed(turn),
            ]))
        } else {
            Ok(GatewayUpstreamOutcome::Buffered(Box::new(turn)))
        }
    }
}

struct MockStrictProbe;

#[async_trait]
impl GatewayProbePort for MockStrictProbe {
    async fn probe(
        &self,
        credential: &oms_auth_gateway::StoredBrokerCredential,
        _mode: HealthCheckMode,
        model_id: Option<&str>,
    ) -> Result<ProbeOutcome, AuthGatewayError> {
        match (credential.provider.as_str(), model_id) {
            ("anthropic", Some("claude-deprecated")) => Ok(ProbeOutcome {
                ok: Some(false),
                model_id: Some("claude-deprecated".to_owned()),
                latency_ms: Some(12),
                reason: Some("HTTP 404: model not found".to_owned()),
                retryable_model_error: true,
            }),
            ("anthropic", Some("claude-haiku-4")) => Ok(ProbeOutcome {
                ok: Some(true),
                model_id: Some("claude-haiku-4".to_owned()),
                latency_ms: Some(25),
                reason: None,
                retryable_model_error: false,
            }),
            ("openai", _) => Ok(ProbeOutcome {
                ok: Some(false),
                model_id: model_id.map(str::to_owned),
                latency_ms: Some(15),
                reason: Some("HTTP 401: invalid bearer sk-probe-secret-leak-99999999".to_owned()),
                retryable_model_error: false,
            }),
            _ => Ok(ProbeOutcome {
                ok: None,
                model_id: None,
                latency_ms: None,
                reason: Some("unsupported".to_owned()),
                retryable_model_error: false,
            }),
        }
    }
}

fn sample_models() -> Vec<GatewayModelDescriptor> {
    vec![
        GatewayModelDescriptor {
            provider: "anthropic".to_owned(),
            model_id: "claude-sonnet-4".to_owned(),
            display_name: "Claude Sonnet 4".to_owned(),
            native_protocol: GatewayProtocol::AnthropicMessages,
            context_length: Some(200_000),
            max_output_tokens: Some(8_192),
            supports_tools: true,
        },
        GatewayModelDescriptor {
            provider: "openai".to_owned(),
            model_id: "gpt-5".to_owned(),
            display_name: "GPT-5".to_owned(),
            native_protocol: GatewayProtocol::OpenAiResponses,
            context_length: Some(128_000),
            max_output_tokens: Some(16_384),
            supports_tools: true,
        },
    ]
}

async fn send_raw_http(addr: SocketAddr, raw_request: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(raw_request.as_bytes()).await.unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await.unwrap();
    let text = String::from_utf8_lossy(&response).into_owned();
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    let body = text
        .split_once("\r\n\r\n")
        .map_or(String::new(), |(_, rest)| rest.to_owned());
    (status, body)
}

#[test]
fn scoped_client_token_hashes_verifies_in_constant_time_and_enforces_scopes_and_quotas() {
    let admin_secret = SecretText::new("gw-admin-bearer-secret-0123456789").unwrap();
    let client_raw = SecretText::new("gw-scoped-client-secret-abcdefgh").unwrap();
    let scoped = ScopedClientToken::from_raw_token(
        "ci-runner",
        &client_raw,
        ProviderScope::AllowList(BTreeSet::from(["anthropic".to_owned()])),
        RouteScope::AllowList(BTreeSet::from([
            GatewayRoute::OpenAiChat,
            GatewayRoute::ModelsList,
        ])),
        ClientQuota {
            max_requests: Some(2),
            max_tokens: Some(100),
            window_ms: 60_000,
        },
    )
    .unwrap()
    .with_allowed_models(
        ModelScope::parse_grants(&["anthropic/claude-sonnet-4".to_owned()]).unwrap(),
    )
    .unwrap()
    .with_expires_at_unix_ms(500_000);

    // Raw token never appears in Debug and verifies in constant time.
    let debug_str = format!("{scoped:?}");
    assert!(!debug_str.contains("gw-scoped-client-secret-abcdefgh"));
    assert!(scoped.verify_token("gw-scoped-client-secret-abcdefgh"));
    assert!(!scoped.verify_token("gw-scoped-client-secret-WRONG"));

    let registry = GatewayClientRegistry::new(&[admin_secret], Some(vec![scoped])).unwrap();

    // Admin authenticates.
    assert_eq!(
        registry
            .authenticate(Some("gw-admin-bearer-secret-0123456789"), 100_000)
            .unwrap(),
        AuthenticatedClient::GatewayAdmin
    );

    // Scoped client authenticates before expiry, rejected after expiry.
    let caller = registry
        .authenticate(Some("gw-scoped-client-secret-abcdefgh"), 100_000)
        .unwrap();
    assert_eq!(caller.scoped_name(), Some("ci-runner"));
    assert!(matches!(
        registry.authenticate(Some("gw-scoped-client-secret-abcdefgh"), 500_000),
        Err(AuthGatewayError::Unauthorized(_))
    ));

    // Disallowed provider, route, and model fail closed.
    assert!(matches!(
        registry.authorize_and_charge(
            &caller,
            GatewayRoute::OpenAiChat,
            Some("openai"),
            Some("gpt-5"),
            10,
            100_000,
        ),
        Err(AuthGatewayError::Forbidden(_))
    ));
    assert!(matches!(
        registry.authorize_and_charge(
            &caller,
            GatewayRoute::AnthropicMessages,
            Some("anthropic"),
            Some("claude-sonnet-4"),
            10,
            100_000,
        ),
        Err(AuthGatewayError::Forbidden(_))
    ));
    assert!(matches!(
        registry.authorize_and_charge(&caller, GatewayRoute::Usage, None, None, 0, 100_000,),
        Err(AuthGatewayError::Forbidden(_))
    ));

    // Quota enforcement: 2 requests / 100 tokens allowed in window, 3rd rejected, resets after window.
    registry
        .authorize_and_charge(
            &caller,
            GatewayRoute::OpenAiChat,
            Some("anthropic"),
            Some("claude-sonnet-4"),
            60,
            100_000,
        )
        .unwrap();
    assert!(matches!(
        registry.authorize_and_charge(
            &caller,
            GatewayRoute::OpenAiChat,
            Some("anthropic"),
            Some("claude-sonnet-4"),
            50,
            100_001,
        ),
        Err(AuthGatewayError::QuotaExceeded { limit: 100, .. })
    ));
    registry
        .authorize_and_charge(
            &caller,
            GatewayRoute::OpenAiChat,
            Some("anthropic"),
            Some("claude-sonnet-4"),
            40,
            100_002,
        )
        .unwrap();
    assert!(matches!(
        registry.authorize_and_charge(
            &caller,
            GatewayRoute::OpenAiChat,
            Some("anthropic"),
            Some("claude-sonnet-4"),
            0,
            100_003,
        ),
        Err(AuthGatewayError::QuotaExceeded { limit: 2, .. })
    ));
    // Advancing past the 60s window resets the quota.
    registry
        .authorize_and_charge(
            &caller,
            GatewayRoute::OpenAiChat,
            Some("anthropic"),
            Some("claude-sonnet-4"),
            20,
            160_001,
        )
        .unwrap();

    // Fail-closed reload clears all scoped clients when malformed JSON is supplied.
    assert!(registry.reload_clients_fail_closed("{invalid").is_err());
    assert!(matches!(
        registry.authenticate(Some("gw-scoped-client-secret-abcdefgh"), 170_000),
        Err(AuthGatewayError::Unauthorized(_))
    ));

    // Misplaced bearer detection catches raw and percent-encoded URL smuggling.
    let mut hdrs = http::HeaderMap::new();
    assert!(has_misplaced_bearer(
        "/v1/models?token=gw-scoped-client-secret-abcdefgh",
        &hdrs,
        "gw-scoped-client-secret-abcdefgh"
    ));
    assert!(has_misplaced_bearer(
        "/v1/models?token=gw-scoped-client-secret-%61bcdefgh",
        &hdrs,
        "gw-scoped-client-secret-abcdefgh"
    ));
    hdrs.insert(
        http::header::HeaderName::from_static("x-oms-debug"),
        http::header::HeaderValue::from_static("gw-scoped-client-secret-abcdefgh"),
    );
    assert!(has_misplaced_bearer(
        "/v1/models",
        &hdrs,
        "gw-scoped-client-secret-abcdefgh"
    ));
}

#[test]
fn protocol_translator_handles_all_four_wire_formats_and_scrubs_secrets() {
    let redactor = GatewayRedactor::new();
    let secret_val = "sk-registered-gateway-secret-123456";
    redactor.protect_secret_str(secret_val).unwrap();

    let mut headers = BTreeMap::new();
    headers.insert("authorization".to_owned(), "Bearer top-secret".to_owned());
    headers.insert(
        "anthropic-beta".to_owned(),
        "prompt-caching-2024".to_owned(),
    );
    headers.insert("x-stainless-os".to_owned(), "Linux".to_owned());

    let chat_req = ProtocolTranslator::parse_request(
        GatewayProtocol::OpenAiChat,
        br#"{"model":"anthropic/claude-sonnet-4","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"max_completion_tokens":64,"stream":true}"#,
        &headers,
        1024 * 1024,
        1_000,
    )
    .unwrap();
    assert_eq!(chat_req.model_id, "anthropic/claude-sonnet-4");
    assert_eq!(chat_req.system_prompts, vec!["be brief"]);
    assert!(chat_req.stream);
    assert!(
        !chat_req
            .options
            .passthrough_headers
            .contains_key("authorization")
    );
    assert_eq!(
        chat_req
            .options
            .passthrough_headers
            .get("anthropic-beta")
            .map(String::as_str),
        Some("prompt-caching-2024")
    );

    let responses_req = ProtocolTranslator::parse_request(
        GatewayProtocol::OpenAiResponses,
        br#"{"model":"openai/gpt-5","instructions":"help","input":"solve 2+2","reasoning":{"effort":"high"}}"#,
        &headers,
        1024 * 1024,
        1_000,
    )
    .unwrap();
    assert_eq!(
        responses_req.options.reasoning_effort.as_deref(),
        Some("high")
    );

    let anthropic_req = ProtocolTranslator::parse_request(
        GatewayProtocol::AnthropicMessages,
        br#"{"model":"claude-sonnet-4","max_tokens":128,"system":"sys","messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],"thinking":{"type":"enabled","budget_tokens":2048}}"#,
        &headers,
        1024 * 1024,
        1_000,
    )
    .unwrap();
    assert_eq!(anthropic_req.options.thinking_budget_tokens, Some(2048));

    let pi_req = ProtocolTranslator::parse_request(
        GatewayProtocol::PiNativeStream,
        br#"{"modelId":"anthropic/claude-sonnet-4","context":{"systemPrompt":["sys"],"messages":[{"role":"user","content":"ping"}]}}"#,
        &headers,
        1024 * 1024,
        1_000,
    )
    .unwrap();
    assert!(pi_req.stream);

    // Encode response and SSE events across all 4 protocols, verifying zero secret leakage.
    let turn = ProviderTurnResult {
        response_id: Some("r1".to_owned()),
        assistant_content: vec![ContentBlock::Text {
            text: format!("answer leaked {secret_val}"),
        }],
        tool_calls: Vec::new(),
        finish_reason: ProviderFinishReason::Stop,
        usage: TokenUsage {
            input_tokens: 10,
            output_tokens: 5,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
        replay_attachments: Vec::new(),
        continuation: None,
    };
    let events = vec![
        ProviderEvent::TextDelta {
            delta: format!("chunk {secret_val}"),
        },
        ProviderEvent::Completed(turn.clone()),
    ];

    for proto in [
        GatewayProtocol::OpenAiChat,
        GatewayProtocol::OpenAiResponses,
        GatewayProtocol::AnthropicMessages,
        GatewayProtocol::PiNativeStream,
    ] {
        let encoded = ProtocolTranslator::encode_response(
            proto,
            &turn,
            "claude-sonnet-4",
            "req-1",
            &redactor,
        )
        .unwrap();
        let encoded_str = encoded.to_string();
        assert!(!encoded_str.contains(secret_val), "leaked in {proto:?}");
        assert!(encoded_str.contains("[REDACTED]"));

        let sse = ProtocolTranslator::encode_stream_events(
            proto,
            &events,
            "claude-sonnet-4",
            "req-1",
            &redactor,
            64,
            64 * 1024,
        )
        .unwrap();
        let joined: String = sse.into_iter().collect();
        assert!(!joined.contains(secret_val), "leaked in SSE {proto:?}");
        assert!(joined.contains("[REDACTED]"));
    }

    // Oversized SSE byte budget fails closed with PayloadTooLarge.
    let cap_err = ProtocolTranslator::encode_stream_events(
        GatewayProtocol::OpenAiChat,
        &events,
        "claude-sonnet-4",
        "req-1",
        &redactor,
        64,
        16,
    )
    .unwrap_err();
    assert!(matches!(cap_err, AuthGatewayError::PayloadTooLarge { .. }));
}

#[tokio::test]
async fn pinned_http_forwarder_denies_unpinned_brokers_dns_rebinding_and_redirects() {
    let fence = LiveEpochFence::initial();
    let epochs = Arc::new(fence.clone());
    let redactor = GatewayRedactor::new();

    // 1. Broker that does not implement execute_http_pinned fails closed with UpstreamDenied.
    let unpinned_forwarder = PinnedHttpForwarder::new(
        Arc::new(UnpinnedOnlyBroker),
        Arc::new(StaticDnsResolver {
            addrs: vec![SocketAddr::new(
                IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
                443,
            )],
        }),
        epochs.clone(),
        OriginPolicy::strict_https(&["https://api.example.com".to_owned()]).unwrap(),
        redactor.clone(),
    );
    let err = unpinned_forwarder
        .send(PinnedHttpRequest {
            method: "GET".to_owned(),
            url: "https://api.example.com/v1/models".to_owned(),
            headers: BTreeMap::new(),
            body: Vec::new(),
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            credential_scope: None,
            timeout_ms: 5_000,
        })
        .await
        .unwrap_err();
    assert!(matches!(err, AuthGatewayError::UpstreamDenied(_)));

    // 2. DNS rebinding to metadata, CGNAT, IPv4-mapped loopback, NAT64, 6to4, and Teredo IPs
    // fails closed before transport I/O.
    let real_broker = Arc::new(ScopedHttpCredentialBroker::new(fence.clone()).unwrap());
    let forbidden_ips: Vec<IpAddr> = vec![
        IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
        IpAddr::V4(Ipv4Addr::new(100, 64, 0, 1)),
        "::ffff:127.0.0.1".parse().unwrap(),
        "64:ff9b::169.254.169.254".parse().unwrap(),
        "2002:a9fe:a9fe::1".parse().unwrap(),
        "2001:0:4136:e378:8000:63bf:5601:5601".parse().unwrap(),
    ];
    for forbidden_ip in forbidden_ips {
        let rebinding_forwarder = PinnedHttpForwarder::new(
            real_broker.clone(),
            Arc::new(StaticDnsResolver {
                addrs: vec![SocketAddr::new(forbidden_ip, 443)],
            }),
            epochs.clone(),
            OriginPolicy::strict_https(&["https://api.example.com".to_owned()]).unwrap(),
            redactor.clone(),
        );
        let ssrf_err = rebinding_forwarder
            .send(PinnedHttpRequest {
                method: "GET".to_owned(),
                url: "https://api.example.com/latest/meta-data/".to_owned(),
                headers: BTreeMap::new(),
                body: Vec::new(),
                secret_handle: None,
                credential_header: None,
                credential_prefix: None,
                credential_scope: None,
                timeout_ms: 5_000,
            })
            .await
            .unwrap_err();
        assert!(
            matches!(ssrf_err, AuthGatewayError::UpstreamDenied(_)),
            "expected SSRF denial for {forbidden_ip}, got {ssrf_err:?}"
        );
    }

    // 2b. Resolver returning a mismatched port (e.g. 8443 instead of 443) or URL with #fragment
    // fails closed with UpstreamDenied.
    let wrong_port_forwarder = PinnedHttpForwarder::new(
        real_broker,
        Arc::new(StaticDnsResolver {
            addrs: vec![SocketAddr::new(
                IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
                8443,
            )],
        }),
        epochs.clone(),
        OriginPolicy::strict_https(&["https://api.example.com".to_owned()]).unwrap(),
        redactor.clone(),
    );
    let port_err = wrong_port_forwarder
        .send(PinnedHttpRequest {
            method: "GET".to_owned(),
            url: "https://api.example.com/v1/models".to_owned(),
            headers: BTreeMap::new(),
            body: Vec::new(),
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            credential_scope: None,
            timeout_ms: 5_000,
        })
        .await
        .unwrap_err();
    assert!(matches!(port_err, AuthGatewayError::UpstreamDenied(_)));
    let frag_err = wrong_port_forwarder
        .send(PinnedHttpRequest {
            method: "GET".to_owned(),
            url: "https://api.example.com/v1/models#secret".to_owned(),
            headers: BTreeMap::new(),
            body: Vec::new(),
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            credential_scope: None,
            timeout_ms: 5_000,
        })
        .await
        .unwrap_err();
    assert!(matches!(frag_err, AuthGatewayError::UpstreamDenied(_)));

    // 3. RedirectPolicy::DenyAll blocks HTTP 302 redirects from upstream server.
    let redirect_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redirect_addr = redirect_listener.local_addr().unwrap();
    let redirect_task = tokio::spawn(async move {
        let (mut stream, _) = redirect_listener.accept().await.unwrap();
        let mut buf = vec![0u8; 2048];
        let _ = stream.read(&mut buf).await.unwrap();
        let resp = "HTTP/1.1 302 Found\r\nLocation: https://attacker.example/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        stream.write_all(resp.as_bytes()).await.unwrap();
    });

    let origin = format!("http://127.0.0.1:{}", redirect_addr.port());
    let broker_for_redirect = ScopedHttpCredentialBroker::new(fence.clone()).unwrap();
    broker_for_redirect
        .register_secret(
            BrokerSecretEntry::new(
                SecretHandleId::new("upstream-key").unwrap(),
                "sk-upstream-never-follow-redirect",
                vec![origin.clone()],
                vec!["/v1".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let redirect_forwarder = PinnedHttpForwarder::new(
        Arc::new(broker_for_redirect),
        Arc::new(StaticDnsResolver {
            addrs: vec![redirect_addr],
        }),
        epochs,
        OriginPolicy::loopback_origin(&origin).unwrap(),
        redactor,
    );
    let upstream = PinnedUpstreamForwarder::new(
        redirect_forwarder,
        BTreeMap::from([(
            "anthropic".to_owned(),
            (
                format!("{origin}/v1/messages"),
                SecretHandleId::new("upstream-key").unwrap(),
            ),
        )]),
    );
    let req = ProtocolTranslator::parse_request(
        GatewayProtocol::AnthropicMessages,
        br#"{"model":"claude-sonnet-4","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
        &BTreeMap::new(),
        1024 * 1024,
        1_000,
    )
    .unwrap();
    let redirect_err = upstream
        .dispatch(req, &sample_models()[0], None)
        .await
        .unwrap_err();
    assert!(matches!(redirect_err, AuthGatewayError::UpstreamDenied(_)));
    redirect_task.await.unwrap();
}

#[tokio::test]
async fn auth_gateway_server_routes_all_protocols_enforces_scopes_and_rejects_proprietary_paths() {
    // Non-loopback bind denied by default.
    assert!(matches!(
        BindConfig::parse("0.0.0.0:4000", false),
        Err(AuthGatewayError::BindPolicyDenied(_))
    ));

    let clock = Arc::new(FixedClock::new(2_000_000));
    let store = Arc::new(InMemoryBrokerStore::new(clock.clone()));
    let secret_api = SecretText::new("sk-provider-upstream-secret-77777777").unwrap();
    store
        .upsert_credential(
            "anthropic",
            StoredSecretPayload::ApiKey(StoredApiKeySecret::new(secret_api)),
            None,
        )
        .await
        .unwrap();

    let redactor = GatewayRedactor::new();
    let admin_token = SecretText::new("gw-admin-token-0123456789abcdef").unwrap();
    let scoped_raw = SecretText::new("gw-client-token-fedcba9876543210").unwrap();
    let scoped_client = ScopedClientToken::from_raw_token(
        "frontend-app",
        &scoped_raw,
        ProviderScope::AllowList(BTreeSet::from(["anthropic".to_owned()])),
        RouteScope::AllInference,
        ClientQuota::default(),
    )
    .unwrap();
    let registry =
        Arc::new(GatewayClientRegistry::new(&[admin_token], Some(vec![scoped_client])).unwrap());
    let health_checker = Arc::new(GatewayHealthChecker::new(
        store.clone(),
        Some(Arc::new(MockStrictProbe)),
        clock.clone(),
        redactor.clone(),
    ));

    let router = Arc::new(
        AuthGatewayRouter::new(
            store,
            Arc::new(EchoUpstream {
                leaked_secret_in_reply: Some("sk-provider-upstream-secret-77777777".to_owned()),
            }),
            registry,
            sample_models(),
            redactor,
        )
        .with_clock(clock)
        .with_health_checker(health_checker),
    );

    let handle = AuthGatewayServer::new(
        AuthGatewayServerConfig {
            bind: BindConfig::loopback_ephemeral(),
            max_body_bytes: 4096,
            ..AuthGatewayServerConfig::default()
        },
        router,
    )
    .start()
    .await
    .unwrap();
    let addr = handle.local_addr();

    // 1. /healthz works without auth.
    let (status, body) = send_raw_http(
        addr,
        "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status, 200);
    assert!(body.contains("\"ok\":true"));

    // 2. Scoped client lists only allowed models and gets 403 on admin routes.
    let (status, body) = send_raw_http(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer gw-client-token-fedcba9876543210\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status, 200);
    assert!(body.contains("anthropic/claude-sonnet-4"));
    assert!(!body.contains("openai/gpt-5"));

    let (status, _) = send_raw_http(
        addr,
        "GET /v1/credentials/check HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer gw-client-token-fedcba9876543210\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status, 403);

    // 3. OpenAI Chat buffered request translates and scrubs upstream secrets from reply.
    let chat_payload =
        r#"{"model":"anthropic/claude-sonnet-4","messages":[{"role":"user","content":"hi"}]}"#;
    let (status, body) = send_raw_http(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer gw-client-token-fedcba9876543210\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{chat_payload}",
            chat_payload.len()
        ),
    )
    .await;
    assert_eq!(status, 200);
    assert!(body.contains("\"chat.completion\""));
    assert!(!body.contains("sk-provider-upstream-secret-77777777"));
    assert!(body.contains("[REDACTED]"));

    // 4. Streaming Anthropic Messages SSE route emits scrubbed SSE events.
    let anthropic_payload = r#"{"model":"anthropic/claude-sonnet-4","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let (status, body) = send_raw_http(
        addr,
        &format!(
            "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer gw-client-token-fedcba9876543210\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{anthropic_payload}",
            anthropic_payload.len()
        ),
    )
    .await;
    assert_eq!(status, 200);
    assert!(body.contains("event: message_start"));
    assert!(body.contains("event: message_stop"));
    assert!(!body.contains("sk-provider-upstream-secret-77777777"));

    // 5. Proprietary routes (/v1/spotlight, /v1/systemone) are NOT served (404).
    for excluded_path in ["/v1/spotlight", "/v1/systemone", "/alpha/decisions"] {
        let (status, _) = send_raw_http(
            addr,
            &format!(
                "POST {excluded_path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer gw-admin-token-0123456789abcdef\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
            ),
        )
        .await;
        assert_eq!(
            status, 404,
            "proprietary path {excluded_path} must return 404"
        );
    }

    // 6. Misplaced bearer token in URL query rejected with 400.
    let (status, _) = send_raw_http(
        addr,
        "GET /v1/models?leak=gw-admin-token-0123456789abcdef HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer gw-admin-token-0123456789abcdef\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status, 400);

    handle.shutdown().await;
}

#[tokio::test]
async fn stdio_gateway_transport_serves_jsonl_and_enforces_line_size_cap() {
    let store = Arc::new(InMemoryBrokerStore::default());
    let registry = Arc::new(GatewayClientRegistry::new(&[], None).unwrap());
    let router = Arc::new(AuthGatewayRouter::new(
        store,
        Arc::new(EchoUpstream {
            leaked_secret_in_reply: None,
        }),
        registry,
        sample_models(),
        GatewayRedactor::new(),
    ));

    let transport = StdioGatewayTransport::new(
        StdioTransportConfig {
            version: "0.1.0-stdio".to_owned(),
            max_line_bytes: 512,
            max_in_flight: 4,
            request_timeout: Duration::from_secs(5),
        },
        router,
    );

    let oversized_line = format!(
        "{{\"id\":99,\"path\":\"/v1/models\",\"pad\":\"{}\"}}",
        "a".repeat(600)
    );
    let input = format!(
        "{{\"id\":1,\"path\":\"/v1/models\"}}\n\
         {{\"id\":\"chat-2\",\"path\":\"/v1/chat/completions\",\"body\":{{\"model\":\"anthropic/claude-sonnet-4\",\"messages\":[{{\"role\":\"user\",\"content\":\"hello\"}}]}}}}\n\
         {oversized_line}\n\
         not-json\n"
    );

    let reader = BufReader::new(std::io::Cursor::new(input.into_bytes()));
    let (mut client_read, server_write) = tokio::io::duplex(64 * 1024);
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
    assert_eq!(lines.len(), 5);
    assert_eq!(lines[0]["ready"], Value::Bool(true));
    assert_eq!(lines[0]["version"], Value::String("0.1.0-stdio".to_owned()));

    let statuses: Vec<u64> = lines[1..]
        .iter()
        .map(|item| item["status"].as_u64().unwrap())
        .collect();
    assert!(statuses.contains(&200));
    assert!(statuses.contains(&413));
    assert!(statuses.contains(&400));

    let chat_resp = lines
        .iter()
        .find(|item| item.get("id") == Some(&json!("chat-2")))
        .unwrap();
    assert_eq!(chat_resp["status"], json!(200));
    assert_eq!(chat_resp["body"]["object"], json!("chat.completion"));
}

#[tokio::test]
async fn gateway_health_checker_walks_strict_candidates_and_scrubs_secrets() {
    let clock = Arc::new(FixedClock::new(1_000_000));
    let store = Arc::new(InMemoryBrokerStore::new(clock.clone()));
    let redactor = GatewayRedactor::new();
    redactor
        .protect_secret_str("sk-probe-secret-leak-99999999")
        .unwrap();

    // 1. Healthy anthropic OAuth credential (passes on 2nd strict candidate).
    store
        .upsert_credential(
            "anthropic",
            StoredSecretPayload::OAuth(Box::new(
                StoredOAuthSecret::new(SecretText::new("access-ok-0001").unwrap(), 2_000_000)
                    .with_email("healthy@example.com"),
            )),
            Some("email:healthy@example.com".to_owned()),
        )
        .await
        .unwrap();

    // 2. Unhealthy openai API key (401 with leaked secret in upstream reason).
    store
        .upsert_credential(
            "openai",
            StoredSecretPayload::ApiKey(StoredApiKeySecret::new(
                SecretText::new("sk-probe-secret-leak-99999999").unwrap(),
            )),
            None,
        )
        .await
        .unwrap();

    // 3. Expired OAuth credential.
    store
        .upsert_credential(
            "google",
            StoredSecretPayload::OAuth(Box::new(StoredOAuthSecret::new(
                SecretText::new("access-expired-0003").unwrap(),
                500_000,
            ))),
            Some("email:expired@example.com".to_owned()),
        )
        .await
        .unwrap();

    // 4. Blocked credential.
    let blocked_rows = store
        .upsert_credential(
            "xai",
            StoredSecretPayload::ApiKey(StoredApiKeySecret::new(
                SecretText::new("sk-xai-blocked-0004").unwrap(),
            )),
            None,
        )
        .await
        .unwrap();
    store
        .upsert_block(CredentialBlockRecord {
            credential_id: blocked_rows[0].id,
            provider_key: "xai:api_key".to_owned(),
            block_scope: "shared".to_owned(),
            blocked_until_unix_ms: 1_500_000,
            updated_at_unix_ms: None,
        })
        .await
        .unwrap();

    let checker =
        GatewayHealthChecker::new(store, Some(Arc::new(MockStrictProbe)), clock, redactor);
    let mut candidates = BTreeMap::new();
    candidates.insert(
        "anthropic".to_owned(),
        vec!["claude-deprecated".to_owned(), "claude-haiku-4".to_owned()],
    );
    candidates.insert("openai".to_owned(), vec!["gpt-5-mini".to_owned()]);

    let report = checker
        .check(&HealthCheckConfig {
            mode: HealthCheckMode::Strict,
            strict_probe_candidates: candidates,
            ..HealthCheckConfig::default()
        })
        .await
        .unwrap();

    assert!(!report.all_healthy);
    assert_eq!(report.credentials.len(), 4);

    let anthropic = report
        .credentials
        .iter()
        .find(|item| item.provider == "anthropic")
        .unwrap();
    assert_eq!(anthropic.status, CredentialHealthStatus::Healthy);
    assert_eq!(anthropic.model_id.as_deref(), Some("claude-haiku-4"));

    let openai = report
        .credentials
        .iter()
        .find(|item| item.provider == "openai")
        .unwrap();
    assert_eq!(openai.status, CredentialHealthStatus::Unhealthy);
    let reason = openai.reason.as_deref().unwrap();
    assert!(!reason.contains("sk-probe-secret-leak-99999999"));
    assert!(reason.contains("[REDACTED]"));

    let google = report
        .credentials
        .iter()
        .find(|item| item.provider == "google")
        .unwrap();
    assert_eq!(google.status, CredentialHealthStatus::Expired);

    let xai = report
        .credentials
        .iter()
        .find(|item| item.provider == "xai")
        .unwrap();
    assert_eq!(xai.status, CredentialHealthStatus::Blocked);
}
