//! DNS-pinned outbound HTTP forwarding enforcing `HttpCredentialBroker::execute_http_pinned`,
//! `RedirectPolicy::DenyAll`, origin allow-listing, SSRF IP filtering, and `oms-redaction-kernel`
//! diagnostic scrubbing (`RFC-0001 R19`, `B5`, `CS-34`, `CS-37`, `CS-55`).

use std::{
    collections::{BTreeMap, BTreeSet},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, HttpBrokerResponse, RedirectPolicy, SecretHandleId,
};
use oms_sdk::{EpochProvider, HttpCredentialBroker, sanitize_terminal_text};
use oms_security_runtime::{canonical_origin, parse_canonical_origin};
use url::{Host, Url};

use crate::{error::AuthGatewayError, redaction::GatewayRedactor};

/// Default outbound HTTP timeout enforced on pinned brokered calls (30s, `CS-37`).
pub const DEFAULT_PINNED_HTTP_TIMEOUT_MS: u64 = 30_000;

/// Hard upper bound on outbound HTTP request timeouts (5 minutes, `CS-37`).
pub const MAX_PINNED_HTTP_TIMEOUT_MS: u64 = 300_000;

/// Default bounded timeout for DNS resolution prior to pinned HTTP execution (10s, `CS-37`).
pub const DEFAULT_DNS_RESOLVE_TIMEOUT_MS: u64 = 10_000;

/// Maximum resolved socket addresses pinned onto a single outbound request (`CS-37`).
pub const MAX_PINNED_ADDRS: usize = 16;

/// Pluggable DNS resolver supplying validated socket addresses for [`PinnedHttpForwarder`].
///
/// Using an explicit resolver lets callers pin validated socket addresses BEFORE invoking
/// [`HttpCredentialBroker::execute_http_pinned`], preventing DNS-rebinding SSRF (`CS-34`) and
/// enabling deterministic offline tests (`CS-51`).
#[async_trait]
pub trait DnsPinResolver: Send + Sync {
    /// Resolve `(host, port)` to one or more concrete socket addresses.
    async fn resolve(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, AuthGatewayError>;
}

/// Default production DNS resolver backed by `tokio::net::lookup_host`.
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioDnsPinResolver;

#[async_trait]
impl DnsPinResolver for TokioDnsPinResolver {
    async fn resolve(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, AuthGatewayError> {
        let lookup = tokio::time::timeout(
            Duration::from_millis(DEFAULT_DNS_RESOLVE_TIMEOUT_MS),
            tokio::net::lookup_host((host, port)),
        )
        .await
        .map_err(|_| {
            AuthGatewayError::Timeout(format!(
                "DNS resolution timed out after {DEFAULT_DNS_RESOLVE_TIMEOUT_MS}ms for `{host}`"
            ))
        })?;
        let iter = lookup.map_err(|err| {
            AuthGatewayError::UpstreamDenied(format!("DNS resolution failed for `{host}`: {err}"))
        })?;
        let addrs: Vec<SocketAddr> = iter.take(MAX_PINNED_ADDRS).collect();
        if addrs.is_empty() {
            return Err(AuthGatewayError::UpstreamDenied(format!(
                "DNS resolution returned no socket addresses for `{host}:{port}`"
            )));
        }
        Ok(addrs)
    }
}

/// Outbound origin and resolved-IP allow-list policy enforced prior to every pinned HTTP call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OriginPolicy {
    /// Canonical `scheme://host:port` origins allowed for outbound requests.
    ///
    /// Empty allow-list fails closed and rejects every origin (`CS-34`).
    pub allowed_origins: BTreeSet<String>,
    /// Whether plaintext `http://` is allowed for loopback destinations (e.g. local broker/tests).
    pub allow_loopback_http: bool,
    /// Whether loopback IPs (`127.0.0.0/8`, `::1`) are permitted as resolved targets.
    pub allow_loopback_ips: bool,
    /// Whether RFC 1918 / ULA private IPs (`10/8`, `172.16/12`, `192.168/16`, `fc00::/7`) are
    /// permitted (e.g. private Tailscale/WireGuard broker networks).
    ///
    /// Link-local and cloud metadata IPs (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`) and
    /// unspecified/multicast/broadcast addresses are ALWAYS denied.
    pub allow_private_ips: bool,
}

impl OriginPolicy {
    /// Construct a strict fail-closed HTTPS-only public-IP origin policy from raw origin strings.
    pub fn strict_https(origins: &[String]) -> Result<Self, AuthGatewayError> {
        let mut allowed = BTreeSet::new();
        for origin in origins {
            let canonical = parse_canonical_origin(origin).map_err(|err| {
                AuthGatewayError::InvalidArgument(format!(
                    "invalid allowed origin `{origin}`: {err}"
                ))
            })?;
            if !canonical.starts_with("https://") {
                return Err(AuthGatewayError::InvalidArgument(format!(
                    "strict HTTPS origin policy rejects non-HTTPS origin `{canonical}`"
                )));
            }
            allowed.insert(canonical);
        }
        Ok(Self {
            allowed_origins: allowed,
            allow_loopback_http: false,
            allow_loopback_ips: false,
            allow_private_ips: false,
        })
    }

    /// Construct an origin policy permitting a specific loopback HTTP/HTTPS endpoint (for example,
    /// a local loopback auth broker or isolated integration test server).
    pub fn loopback_origin(origin: &str) -> Result<Self, AuthGatewayError> {
        let canonical = parse_canonical_origin(origin).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("invalid loopback origin `{origin}`: {err}"))
        })?;
        let parsed = Url::parse(&canonical).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("invalid loopback origin URL: {err}"))
        })?;
        let is_loopback_host = match parsed.host() {
            Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
            Some(Host::Ipv4(ipv4)) => ipv4.is_loopback(),
            Some(Host::Ipv6(ipv6)) => ipv6.is_loopback(),
            None => false,
        };
        if !is_loopback_host {
            return Err(AuthGatewayError::UpstreamDenied(format!(
                "loopback origin policy requires a loopback host, got `{canonical}`"
            )));
        }
        let mut allowed = BTreeSet::new();
        allowed.insert(canonical);
        Ok(Self {
            allowed_origins: allowed,
            allow_loopback_http: true,
            allow_loopback_ips: true,
            allow_private_ips: false,
        })
    }

    /// Validate a target URL against scheme, userinfo, and origin allow-list rules.
    pub fn validate_url(&self, raw_url: &str) -> Result<(Url, String, u16), AuthGatewayError> {
        let url = Url::parse(raw_url).map_err(|err| {
            AuthGatewayError::InvalidArgument(format!("malformed outbound URL: {err}"))
        })?;
        if !url.username().is_empty() || url.password().is_some() {
            return Err(AuthGatewayError::UpstreamDenied(
                "outbound URLs must not contain embedded userinfo credentials".to_owned(),
            ));
        }
        if url.fragment().is_some() {
            return Err(AuthGatewayError::UpstreamDenied(
                "outbound URLs must not contain #fragment components".to_owned(),
            ));
        }
        let origin = canonical_origin(&url).map_err(|err| {
            AuthGatewayError::UpstreamDenied(format!("outbound URL origin rejected: {err}"))
        })?;
        if !self.allowed_origins.contains(&origin) {
            return Err(AuthGatewayError::UpstreamDenied(format!(
                "outbound origin `{origin}` is not in the configured allow-list"
            )));
        }
        let port = url.port_or_known_default().ok_or_else(|| {
            AuthGatewayError::UpstreamDenied("outbound URL has no resolvable port".to_owned())
        })?;
        if url.scheme() == "http" {
            let is_loopback_url = match url.host() {
                Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
                Some(Host::Ipv4(ipv4)) => ipv4.is_loopback(),
                Some(Host::Ipv6(ipv6)) => ipv6.is_loopback(),
                None => false,
            };
            if !(self.allow_loopback_http && is_loopback_url) {
                return Err(AuthGatewayError::UpstreamDenied(format!(
                    "plaintext http:// is forbidden for origin `{origin}`"
                )));
            }
        } else if url.scheme() != "https" {
            return Err(AuthGatewayError::UpstreamDenied(format!(
                "unsupported outbound URL scheme `{}`",
                url.scheme()
            )));
        }
        Ok((url, origin, port))
    }

    /// Validate every resolved IP address against SSRF / metadata / loopback / private rules.
    pub fn validate_resolved_addrs(&self, addrs: &[SocketAddr]) -> Result<(), AuthGatewayError> {
        if addrs.is_empty() {
            return Err(AuthGatewayError::UpstreamDenied(
                "pinned HTTP forwarding requires at least one resolved socket address".to_owned(),
            ));
        }
        for addr in addrs {
            self.validate_ip(addr.ip(), self.allow_loopback_ips)?;
        }
        Ok(())
    }

    /// Validate resolved socket addresses against SSRF rules, enforcing an exact port match and
    /// prohibiting non-loopback hostnames from resolving to loopback addresses even when
    /// `allow_loopback_ips` is enabled.
    pub fn validate_resolved_addrs_for_target(
        &self,
        addrs: &[SocketAddr],
        expected_port: u16,
        host_is_loopback: bool,
    ) -> Result<(), AuthGatewayError> {
        if addrs.is_empty() {
            return Err(AuthGatewayError::UpstreamDenied(
                "pinned HTTP forwarding requires at least one resolved socket address".to_owned(),
            ));
        }
        let permit_loopback = self.allow_loopback_ips && host_is_loopback;
        for addr in addrs {
            if addr.port() != expected_port {
                return Err(AuthGatewayError::UpstreamDenied(format!(
                    "resolved socket address `{addr}` port does not match expected target port {expected_port}"
                )));
            }
            self.validate_ip(addr.ip(), permit_loopback)?;
        }
        Ok(())
    }

    fn validate_ip(&self, ip_addr: IpAddr, permit_loopback: bool) -> Result<(), AuthGatewayError> {
        if let IpAddr::V6(ipv6) = ip_addr {
            // Transition-embedded IPv4 addresses (IPv4-mapped, IPv4-compatible, SIIT, NAT64, 6to4,
            // and Teredo client/server IPv4) are NEVER permitted to wrap loopback even when
            // `permit_loopback` is enabled for native `127.0.0.1` / `::1`.
            for embedded in extract_embedded_ipv4s(ipv6).into_iter().flatten() {
                self.validate_ip(IpAddr::V4(embedded), false)?;
            }
        }
        if is_always_forbidden_ip(ip_addr) {
            return Err(AuthGatewayError::UpstreamDenied(format!(
                "resolved IP `{ip_addr}` is forbidden (link-local, metadata, unspecified, or multicast)"
            )));
        }
        if ip_addr.is_loopback() && !permit_loopback {
            return Err(AuthGatewayError::UpstreamDenied(format!(
                "resolved loopback IP `{ip_addr}` denied by origin policy"
            )));
        }
        if is_private_ip(ip_addr) && !self.allow_private_ips {
            return Err(AuthGatewayError::UpstreamDenied(format!(
                "resolved private network IP `{ip_addr}` denied by origin policy"
            )));
        }
        Ok(())
    }
}

/// Extract embedded IPv4 addresses from IPv6 transition mechanisms (`::ffff:0:0/96` IPv4-mapped,
/// `::/96` IPv4-compatible, `::ffff:0:0:0/96` SIIT, `64:ff9b::/96` & `64:ff9b:1::/48` NAT64,
/// `2002::/16` 6to4, and `2001:0000::/32` Teredo XOR-obfuscated client + server IPv4).
const fn extract_embedded_ipv4s(ipv6: Ipv6Addr) -> [Option<Ipv4Addr>; 2] {
    let seg = ipv6.segments();
    // IPv4-mapped ::ffff:a.b.c.d
    if seg[0] == 0 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 && seg[4] == 0 && seg[5] == 0xffff {
        return [Some(ipv4_from_segments(seg[6], seg[7])), None];
    }
    // Deprecated IPv4-compatible ::a.b.c.d (excluding :: and ::1)
    if seg[0] == 0
        && seg[1] == 0
        && seg[2] == 0
        && seg[3] == 0
        && seg[4] == 0
        && seg[5] == 0
        && !(seg[6] == 0 && (seg[7] == 0 || seg[7] == 1))
    {
        return [Some(ipv4_from_segments(seg[6], seg[7])), None];
    }
    // SIIT / IPv4-translated ::ffff:0:a.b.c.d
    if seg[0] == 0 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 && seg[4] == 0xffff && seg[5] == 0 {
        return [Some(ipv4_from_segments(seg[6], seg[7])), None];
    }
    // NAT64 well-known (64:ff9b::/96) and local-use (64:ff9b:1::/48)
    if seg[0] == 0x0064
        && seg[1] == 0xff9b
        && ((seg[2] == 0 && seg[3] == 0 && seg[4] == 0 && seg[5] == 0) || seg[2] == 0x0001)
    {
        return [Some(ipv4_from_segments(seg[6], seg[7])), None];
    }
    // 6to4 (2002::/16): embedded IPv4 in segments[1..=2]
    if seg[0] == 0x2002 {
        return [Some(ipv4_from_segments(seg[1], seg[2])), None];
    }
    // Teredo (2001:0000::/32): XOR-inverted client IPv4 in !segments[6..=7] AND server IPv4 in
    // segments[2..=3].
    if seg[0] == 0x2001 && seg[1] == 0x0000 {
        return [
            Some(ipv4_from_segments(!seg[6], !seg[7])),
            Some(ipv4_from_segments(seg[2], seg[3])),
        ];
    }
    [None, None]
}

const fn ipv4_from_segments(hi: u16, lo: u16) -> Ipv4Addr {
    let hi_bytes = hi.to_be_bytes();
    let lo_bytes = lo.to_be_bytes();
    Ipv4Addr::new(hi_bytes[0], hi_bytes[1], lo_bytes[0], lo_bytes[1])
}

fn is_always_forbidden_ip(ip_addr: IpAddr) -> bool {
    match ip_addr {
        IpAddr::V4(ipv4) => {
            ipv4.is_unspecified()
                || ipv4.is_link_local()
                || ipv4.is_broadcast()
                || ipv4.is_multicast()
                || ipv4.is_documentation()
                || is_ipv4_special_reserved(ipv4)
        }
        IpAddr::V6(ipv6) => {
            ipv6.is_unspecified()
                || ipv6.is_multicast()
                || is_ipv6_link_or_site_local(ipv6)
                || is_ipv6_aws_metadata(ipv6)
                || is_ipv6_documentation_or_discard(ipv6)
        }
    }
}

const fn is_ipv4_special_reserved(ipv4: Ipv4Addr) -> bool {
    let octets = ipv4.octets();
    // 0.0.0.0/8 ("this network"), 100.64.0.0/10 (CGNAT), 169.254.0.0/16 (link-local/metadata),
    // 192.0.0.0/24 (IETF protocol assignments), 198.18.0.0/15 (benchmarking), 240.0.0.0/4.
    octets[0] == 0
        || (octets[0] == 100 && (octets[1] & 0xc0) == 64)
        || (octets[0] == 169 && octets[1] == 254)
        || (octets[0] == 192 && octets[1] == 0 && octets[2] == 0)
        || (octets[0] == 198 && (octets[1] & 0xfe) == 18)
        || octets[0] >= 240
}

const fn is_ipv6_link_or_site_local(ipv6: Ipv6Addr) -> bool {
    let segments = ipv6.segments();
    // fe80::/10 (link-local) and fec0::/10 (deprecated site-local).
    (segments[0] & 0xffc0) == 0xfe80 || (segments[0] & 0xffc0) == 0xfec0
}

const fn is_ipv6_aws_metadata(ipv6: Ipv6Addr) -> bool {
    let segments = ipv6.segments();
    segments[0] == 0xfd00 && segments[1] == 0x0ec2 && segments[7] == 0x0254
}

const fn is_ipv6_documentation_or_discard(ipv6: Ipv6Addr) -> bool {
    let segments = ipv6.segments();
    // 2001:db8::/32 (RFC 3849 documentation), 3fff::/20 (RFC 9637 documentation), or
    // 100::/64 (RFC 6666 discard-only).
    (segments[0] == 0x2001 && segments[1] == 0x0db8)
        || (segments[0] == 0x3fff && (segments[1] & 0xf000) == 0)
        || (segments[0] == 0x0100 && segments[1] == 0 && segments[2] == 0 && segments[3] == 0)
}

const fn is_private_ip(ip_addr: IpAddr) -> bool {
    match ip_addr {
        IpAddr::V4(ipv4) => ipv4.is_private(),
        IpAddr::V6(ipv6) => {
            let segments = ipv6.segments();
            (segments[0] & 0xfe00) == 0xfc00
        }
    }
}

/// Parameters for a single pinned, brokered outbound HTTP request.
#[derive(Debug, Clone)]
pub struct PinnedHttpRequest {
    /// HTTP method (`GET`, `POST`, `DELETE`, etc.).
    pub method: String,
    /// Full destination URL (validated against [`OriginPolicy`]).
    pub url: String,
    /// Non-secret request headers.
    pub headers: BTreeMap<String, String>,
    /// Optional request body bytes.
    pub body: Vec<u8>,
    /// Optional opaque credential handle injected at the transport boundary by the broker.
    pub secret_handle: Option<SecretHandleId>,
    /// Optional header name for broker credential injection (defaults to `"authorization"`).
    pub credential_header: Option<String>,
    /// Optional prefix prepended to the injected credential (e.g. `"Bearer "`).
    pub credential_prefix: Option<String>,
    /// Optional provider/account credential scope enforced by the broker.
    pub credential_scope: Option<CredentialScope>,
    /// Request timeout in milliseconds (clamped to [`MAX_PINNED_HTTP_TIMEOUT_MS`]).
    pub timeout_ms: u64,
}

/// Outbound HTTP forwarder enforcing DNS pinning via [`HttpCredentialBroker::execute_http_pinned`],
/// [`RedirectPolicy::DenyAll`], [`OriginPolicy`], and `oms-redaction-kernel` scrubbing.
#[derive(Clone)]
pub struct PinnedHttpForwarder {
    broker: Arc<dyn HttpCredentialBroker>,
    resolver: Arc<dyn DnsPinResolver>,
    epochs: Arc<dyn EpochProvider>,
    origin_policy: OriginPolicy,
    redactor: GatewayRedactor,
}

impl std::fmt::Debug for PinnedHttpForwarder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PinnedHttpForwarder")
            .field("origin_policy", &self.origin_policy)
            .field("redactor", &self.redactor)
            .finish_non_exhaustive()
    }
}

impl PinnedHttpForwarder {
    /// Create a new [`PinnedHttpForwarder`].
    pub fn new(
        broker: Arc<dyn HttpCredentialBroker>,
        resolver: Arc<dyn DnsPinResolver>,
        epochs: Arc<dyn EpochProvider>,
        origin_policy: OriginPolicy,
        redactor: GatewayRedactor,
    ) -> Self {
        Self {
            broker,
            resolver,
            epochs,
            origin_policy,
            redactor,
        }
    }

    /// Borrow the active [`OriginPolicy`].
    pub const fn origin_policy(&self) -> &OriginPolicy {
        &self.origin_policy
    }

    /// Borrow the attached [`GatewayRedactor`].
    pub const fn redactor(&self) -> &GatewayRedactor {
        &self.redactor
    }

    /// Execute an outbound HTTP request strictly pinned to validated socket addresses with
    /// [`RedirectPolicy::DenyAll`].
    ///
    /// Fails closed if:
    /// - The URL is invalid, contains userinfo, or is outside `origin_policy.allowed_origins`.
    /// - DNS resolution fails or returns any forbidden IP (metadata, link-local, private/loopback
    ///   when disallowed).
    /// - The underlying [`HttpCredentialBroker`] does not implement `execute_http_pinned`.
    /// - The upstream responds with an HTTP redirect (`3xx`), rejected by `RedirectPolicy::DenyAll`.
    pub async fn send(
        &self,
        request: PinnedHttpRequest,
    ) -> Result<HttpBrokerResponse, AuthGatewayError> {
        let timeout_ms = if request.timeout_ms == 0 {
            DEFAULT_PINNED_HTTP_TIMEOUT_MS
        } else {
            request.timeout_ms.min(MAX_PINNED_HTTP_TIMEOUT_MS)
        };
        let dns_timeout_ms = timeout_ms.min(DEFAULT_DNS_RESOLVE_TIMEOUT_MS);

        let (url, _origin, port) = self.origin_policy.validate_url(&request.url)?;
        let (pinned_addrs, host_is_loopback) = match url.host() {
            Some(Host::Ipv4(ipv4)) => (
                vec![SocketAddr::new(IpAddr::V4(ipv4), port)],
                ipv4.is_loopback(),
            ),
            Some(Host::Ipv6(ipv6)) => (
                vec![SocketAddr::new(IpAddr::V6(ipv6), port)],
                ipv6.is_loopback(),
            ),
            Some(Host::Domain(domain)) => {
                let resolved = tokio::time::timeout(
                    Duration::from_millis(dns_timeout_ms),
                    self.resolver.resolve(domain, port),
                )
                .await
                .map_err(|_| {
                    AuthGatewayError::Timeout(format!(
                        "DNS resolution timed out after {dns_timeout_ms}ms for `{domain}`"
                    ))
                })??;
                (resolved, domain.eq_ignore_ascii_case("localhost"))
            }
            None => {
                return Err(AuthGatewayError::UpstreamDenied(
                    "outbound URL is missing a host".to_owned(),
                ));
            }
        };
        let bounded_addrs: Vec<SocketAddr> =
            pinned_addrs.into_iter().take(MAX_PINNED_ADDRS).collect();
        self.origin_policy.validate_resolved_addrs_for_target(
            &bounded_addrs,
            port,
            host_is_loopback,
        )?;

        let snapshot = self.epochs.current_epochs();

        let broker_req = HttpBrokerRequest {
            method: request.method,
            url: request.url,
            headers: request.headers,
            body: request.body,
            secret_handle: request.secret_handle,
            credential_header: request.credential_header,
            credential_prefix: request.credential_prefix,
            credential_scope: request.credential_scope,
            // Hard-coded fail-closed redirect policy (`RFC-0001 R19`, `B5`).
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms,
            lease_epoch: snapshot.lease_epoch,
            policy_epoch: snapshot.policy_epoch,
            capability_epoch: snapshot.capability_epoch,
        };

        let response = self
            .broker
            .execute_http_pinned(broker_req, &bounded_addrs)
            .await
            .map_err(|sdk_err| {
                let scrubbed = self.redactor.scrub_diagnostic_str(&sdk_err.to_string());
                match sdk_err {
                    oms_sdk::SdkError::CapabilityDenied(_) => {
                        AuthGatewayError::UpstreamDenied(scrubbed)
                    }
                    oms_sdk::SdkError::TimedOut(_) => AuthGatewayError::Timeout(scrubbed),
                    _ => AuthGatewayError::UpstreamHttp {
                        status: None,
                        message: scrubbed,
                    },
                }
            })?;

        // Defense-in-depth post-response redirect check: reject any followed redirect or 3xx
        // redirect status while preserving `304 Not Modified` for broker ETag polling.
        if response.redirect_count > 0 || matches!(response.status, 301 | 302 | 303 | 307 | 308) {
            return Err(AuthGatewayError::UpstreamDenied(format!(
                "upstream HTTP redirect (status={}, redirects={}) denied by RedirectPolicy::DenyAll",
                response.status, response.redirect_count
            )));
        }

        Ok(response)
    }

    /// Scrub a diagnostic response excerpt through `oms-redaction-kernel`, sanitize terminal
    /// control sequences, and truncate safely on a UTF-8 char boundary (`CS-55`).
    pub fn scrubbed_excerpt(&self, body: &[u8], max_bytes: usize) -> String {
        let scrubbed = self.redactor.scrub_bytes(body);
        let lossy = String::from_utf8_lossy(&scrubbed);
        let sanitized = sanitize_terminal_text(&lossy);
        truncate_utf8_bytes(&sanitized, max_bytes).to_owned()
    }
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.get(..end).unwrap_or("")
}
