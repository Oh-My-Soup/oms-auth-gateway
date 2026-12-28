//! Multi-protocol auth-gateway proxy server, JSONL stdio transport, hashed scoped client token
//! registry, cross-protocol wire translator, and credential health checker.

pub mod clients;
pub mod health;
pub mod router;
pub mod server;
pub mod stdio;
pub mod translator;
mod translator_encode;
mod translator_openai;
mod translator_parse;

pub use crate::gateway::{
    clients::{
        AuthenticatedClient, ClientQuota, ClientQuotaUsage, GatewayClientRegistry, GatewayRoute,
        ModelScope, ProviderScope, RouteScope, ScopedClientToken, has_misplaced_bearer,
    },
    health::{
        CredentialHealthEntry, CredentialHealthStatus, DEFAULT_HEALTH_PROBE_TIMEOUT_MS,
        GatewayHealthChecker, GatewayHealthReport, GatewayProbePort, HealthCheckConfig,
        HealthCheckMode, PinnedGatewayProbe, ProbeOutcome, STRICT_PROBE_MAX_CANDIDATES,
    },
    router::{
        AuthGatewayRouter, DEFAULT_GATEWAY_MAX_BODY_BYTES, DEFAULT_GATEWAY_MAX_SSE_BYTES,
        DEFAULT_GATEWAY_MAX_SSE_EVENTS, GatewayModelDescriptor, GatewayRouterResponse,
        GatewayUpstreamOutcome, GatewayUpstreamPort, PinnedUpstreamForwarder,
    },
    server::{
        AuthGatewayServer, AuthGatewayServerConfig, AuthGatewayServerHandle,
        DEFAULT_GATEWAY_MAX_CONNECTIONS,
    },
    stdio::{
        DEFAULT_STDIO_MAX_IN_FLIGHT, DEFAULT_STDIO_MAX_LINE_BYTES, StdioGatewayTransport,
        StdioRequestFrame, StdioResponseFrame, StdioTransportConfig,
    },
    translator::{
        CanonicalGatewayRequest, CanonicalRequestOptions, DEFAULT_TRANSLATOR_MAX_BODY_BYTES,
        GatewayProtocol, ProtocolTranslator, ToolChoice, derive_session_id,
    },
};
