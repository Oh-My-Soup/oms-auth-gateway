//! Loopback-first bind address parsing and exposure policy (`RFC-0001 B5`).
//!
//! Both `AuthBrokerServer` and `AuthGatewayServer` bind strictly to `127.0.0.1` by default.
//! Non-loopback bindings (`0.0.0.0`, `::`, LAN, or public addresses) are rejected fail-closed
//! unless the operator explicitly sets `allow_non_loopback = true` AND configures bearer auth.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use crate::error::AuthGatewayError;

/// Default loopback bind address for the HTTP auth broker (`127.0.0.1:8765`).
pub const DEFAULT_AUTH_BROKER_BIND: &str = "127.0.0.1:8765";

/// Default loopback bind address for the HTTP auth gateway (`127.0.0.1:4000`).
pub const DEFAULT_AUTH_GATEWAY_BIND: &str = "127.0.0.1:4000";

/// Validated listener bind configuration enforcing loopback-only defaults (`RFC-0001 B5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindConfig {
    /// Target socket address to bind.
    pub addr: SocketAddr,
    /// Explicit operator opt-in required to bind to a non-loopback interface.
    pub allow_non_loopback: bool,
}

impl BindConfig {
    /// Default loopback-only bind configuration for the auth broker (`127.0.0.1:8765`).
    pub const fn broker_default() -> Self {
        Self {
            addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8765),
            allow_non_loopback: false,
        }
    }

    /// Default loopback-only bind configuration for the auth gateway (`127.0.0.1:4000`).
    pub const fn gateway_default() -> Self {
        Self {
            addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 4000),
            allow_non_loopback: false,
        }
    }

    /// Ephemeral loopback bind (`127.0.0.1:0`) for isolated tests (`CS-51`).
    pub const fn loopback_ephemeral() -> Self {
        Self {
            addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            allow_non_loopback: false,
        }
    }

    /// Parse a `host:port`, `[ipv6]:port`, or bare `port` bind string with loopback enforcement.
    ///
    /// Bare ports bind to `127.0.0.1:<port>`. Hostname `"localhost"` resolves strictly to
    /// `127.0.0.1`. Any non-loopback IP address requires `allow_non_loopback = true`.
    pub fn parse(raw: &str, allow_non_loopback: bool) -> Result<Self, AuthGatewayError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AuthGatewayError::InvalidArgument(
                "bind address must not be empty".to_owned(),
            ));
        }

        let addr = if trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
            let port = trimmed.parse::<u16>().map_err(|err| {
                AuthGatewayError::InvalidArgument(format!("invalid bind port `{trimmed}`: {err}"))
            })?;
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
        } else if let Some(port_part) = trimmed.strip_prefix("localhost:") {
            let port = port_part.parse::<u16>().map_err(|err| {
                AuthGatewayError::InvalidArgument(format!(
                    "invalid bind port in `{trimmed}`: {err}"
                ))
            })?;
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
        } else {
            trimmed.parse::<SocketAddr>().map_err(|err| {
                AuthGatewayError::InvalidArgument(format!(
                    "invalid bind address `{trimmed}` (expected IP:port or localhost:port): {err}"
                ))
            })?
        };

        let config = Self {
            addr,
            allow_non_loopback,
        };
        config.validate(true)?;
        Ok(config)
    }

    /// Validate that the configured socket address satisfies loopback and auth policy.
    pub fn validate(&self, has_bearer_auth: bool) -> Result<(), AuthGatewayError> {
        if !self.addr.ip().is_loopback() {
            if !self.allow_non_loopback {
                return Err(AuthGatewayError::BindPolicyDenied(format!(
                    "refusing non-loopback bind `{}` without explicit allow_non_loopback opt-in (default is 127.0.0.1)",
                    self.addr
                )));
            }
            if !has_bearer_auth {
                return Err(AuthGatewayError::BindPolicyDenied(format!(
                    "refusing non-loopback bind `{}` without bearer authentication enabled",
                    self.addr
                )));
            }
        }
        Ok(())
    }
}
