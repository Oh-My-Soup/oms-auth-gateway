//! Hardened SSH `--via` OAuth loopback callback tunnel with strict `known_hosts` SHA-256 pinning
//! and option / `ProxyCommand` injection blocking (`RFC-0001 B5`, `CS-34`, `CS-48`).

use std::path::{Path, PathBuf};

use base64::Engine as _;
use hmac::{Hmac, Mac as _};
use oms_confinement::{ProcessTree, StdioConfig, spawn_clean_env};
use oms_platform_user::canonicalize;
use serde::{Deserialize, Serialize};
use sha1::Sha1;
use sha2::{Digest as _, Sha256};

use crate::error::AuthGatewayError;

/// Default OpenSSH server port.
pub const DEFAULT_SSH_PORT: u16 = 22;

/// Minimum non-privileged local callback port allowed for SSH `-L` OAuth callback forwarding.
pub const MIN_CALLBACK_FORWARD_PORT: u16 = 1024;

const FORBIDDEN_OPTION_FRAGMENTS: &[&str] = &[
    "proxycommand",
    "proxyjump",
    "localcommand",
    "remotecommand",
    "permitlocalcommand",
    "stricthostkeychecking=no",
    "userknownhostsfile=/dev/null",
    "userknownhostsfile=none",
];

fn canonical_wire_key_type(algorithm: &str) -> Option<&'static str> {
    match algorithm {
        "ssh-ed25519" => Some("ssh-ed25519"),
        "ecdsa-sha2-nistp256" => Some("ecdsa-sha2-nistp256"),
        "ecdsa-sha2-nistp384" => Some("ecdsa-sha2-nistp384"),
        "ecdsa-sha2-nistp521" => Some("ecdsa-sha2-nistp521"),
        "ssh-rsa" | "rsa-sha2-256" | "rsa-sha2-512" => Some("ssh-rsa"),
        _ => None,
    }
}

/// Compute an OpenSSH `SHA256:<base64-no-pad>` host-key fingerprint over an RFC 4253 key blob.
pub fn compute_openssh_sha256_fingerprint(wire_blob: &[u8]) -> String {
    let digest = Sha256::digest(wire_blob);
    let encoded = base64::engine::general_purpose::STANDARD_NO_PAD.encode(digest);
    format!("SHA256:{encoded}")
}

/// Host public key presented by a remote SSH server during connection setup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresentedSshHostKey {
    /// Canonical RFC 4253 key algorithm name.
    pub algorithm: String,
    /// Raw RFC 4253 wire public-key blob.
    pub wire_blob: Vec<u8>,
    /// OpenSSH `SHA256:...` fingerprint.
    pub sha256_fingerprint: String,
}

impl PresentedSshHostKey {
    /// Validate an RFC 4253 wire public-key blob and compute its `SHA256:...` fingerprint.
    pub fn from_wire_blob(algorithm: &str, wire_blob: Vec<u8>) -> Result<Self, AuthGatewayError> {
        let expected_alg = canonical_wire_key_type(algorithm).ok_or_else(|| {
            AuthGatewayError::InvalidArgument(format!(
                "unsupported SSH host key algorithm `{algorithm}`"
            ))
        })?;
        let Some(len_bytes) = wire_blob
            .first_chunk::<4>()
            .filter(|_| wire_blob.len() >= 8)
        else {
            return Err(AuthGatewayError::InvalidArgument(
                "SSH host key wire blob is truncated (< 8 bytes)".to_owned(),
            ));
        };
        let type_len = usize::try_from(u32::from_be_bytes(*len_bytes)).map_err(|_| {
            AuthGatewayError::InvalidArgument("SSH host key algorithm length overflow".to_owned())
        })?;
        let type_end = 4usize.checked_add(type_len).ok_or_else(|| {
            AuthGatewayError::InvalidArgument("SSH host key header length overflow".to_owned())
        })?;
        let header_alg = wire_blob
            .get(4..type_end)
            .and_then(|slice| std::str::from_utf8(slice).ok())
            .ok_or_else(|| {
                AuthGatewayError::InvalidArgument(
                    "SSH host key wire blob contains malformed algorithm header".to_owned(),
                )
            })?;
        if header_alg != expected_alg {
            return Err(AuthGatewayError::InvalidArgument(format!(
                "SSH host key blob header `{header_alg}` does not match `{expected_alg}`"
            )));
        }
        let sha256_fingerprint = compute_openssh_sha256_fingerprint(&wire_blob);
        Ok(Self {
            algorithm: expected_alg.to_owned(),
            wire_blob,
            sha256_fingerprint,
        })
    }

    /// Decode an OpenSSH base64 public-key blob (`<algorithm> <base64>`).
    pub fn from_openssh_base64(algorithm: &str, encoded: &str) -> Result<Self, AuthGatewayError> {
        let wire_blob = base64::engine::general_purpose::STANDARD
            .decode(encoded.trim())
            .map_err(|err| {
                AuthGatewayError::InvalidArgument(format!(
                    "invalid base64 SSH host key blob: {err}"
                ))
            })?;
        Self::from_wire_blob(algorithm, wire_blob)
    }

    /// Format this key as an OpenSSH `known_hosts` entry for `(host, port)`.
    pub fn to_known_hosts_line(&self, host: &str, port: u16) -> String {
        let host_field = canonical_known_host_pattern(host, port);
        let encoded = base64::engine::general_purpose::STANDARD.encode(&self.wire_blob);
        format!("{host_field} {} {encoded}", self.algorithm)
    }
}

/// Proof that a presented SSH host key matched a pinned `known_hosts` SHA-256 entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedSshHostKey {
    /// Verified key algorithm.
    pub algorithm: String,
    /// Verified `SHA256:...` fingerprint.
    pub sha256_fingerprint: String,
}

#[derive(Debug, Clone)]
struct HashedKnownHost {
    salt: Vec<u8>,
    mac: Vec<u8>,
}

impl HashedKnownHost {
    fn parse(field: &str) -> Option<Self> {
        let (salt_b64, mac_b64) = field.strip_prefix("|1|")?.split_once('|')?;
        let salt = base64::engine::general_purpose::STANDARD
            .decode(salt_b64)
            .ok()?;
        let mac = base64::engine::general_purpose::STANDARD
            .decode(mac_b64)
            .ok()?;
        Some(Self { salt, mac })
    }

    fn matches(&self, host: &str, port: u16) -> bool {
        Hmac::<Sha1>::new_from_slice(&self.salt).is_ok_and(|mut mac_state| {
            mac_state.update(canonical_known_host_pattern(host, port).as_bytes());
            mac_state.verify_slice(&self.mac).is_ok()
        })
    }
}

#[derive(Debug, Clone)]
struct KnownHostPinEntry {
    host_patterns: Vec<String>,
    hashed_host: Option<HashedKnownHost>,
    algorithm: String,
    sha256_fingerprint: String,
    revoked: bool,
}

impl KnownHostPinEntry {
    fn matches_host(&self, host: &str, port: u16) -> bool {
        self.hashed_host.as_ref().map_or_else(
            || patterns_match_host(&self.host_patterns, host, port, self.revoked),
            |hashed| hashed.matches(host, port),
        )
    }
}

/// Fail-closed `known_hosts` SHA-256 pinning verifier (zero Trust-On-First-Use).
#[derive(Debug, Clone, Default)]
pub struct SshKnownHostsPinStore {
    entries: Vec<KnownHostPinEntry>,
}

impl SshKnownHostsPinStore {
    /// Create an empty [`SshKnownHostsPinStore`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse standard OpenSSH `known_hosts` contents (supporting plain hosts, `[host]:port`,
    /// `|1|<salt>|<hmac-sha1>` hashed hosts, and `@revoked` markers).
    pub fn parse_known_hosts(content: &str) -> Result<Self, AuthGatewayError> {
        let mut store = Self::new();
        for (idx, raw_line) in content.lines().enumerate() {
            let line_no = idx.saturating_add(1);
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let Some(first) = parts.next() else {
                continue;
            };
            let (revoked, is_ca, hosts_token) = if first.starts_with('@') {
                let Some(hosts) = parts.next() else {
                    return Err(AuthGatewayError::InvalidArgument(format!(
                        "malformed known_hosts marker on line {line_no}"
                    )));
                };
                match first {
                    "@revoked" => (true, false, hosts),
                    "@cert-authority" => (false, true, hosts),
                    _ => {
                        return Err(AuthGatewayError::InvalidArgument(format!(
                            "unsupported known_hosts marker `{first}` on line {line_no}"
                        )));
                    }
                }
            } else {
                (false, false, first)
            };

            if is_ca {
                continue;
            }
            let is_hashed = hosts_token.starts_with("|1|");
            let hashed_host = if is_hashed && !revoked {
                let Some(parsed) = HashedKnownHost::parse(hosts_token) else {
                    continue;
                };
                Some(parsed)
            } else {
                None
            };
            let effective_hosts = if is_hashed { "*" } else { hosts_token };

            let algorithm = parts.next().ok_or_else(|| {
                AuthGatewayError::InvalidArgument(format!(
                    "missing key algorithm on known_hosts line {line_no}"
                ))
            })?;
            let key_b64 = parts.next().ok_or_else(|| {
                AuthGatewayError::InvalidArgument(format!(
                    "missing base64 key on known_hosts line {line_no}"
                ))
            })?;
            let parsed_key = PresentedSshHostKey::from_openssh_base64(algorithm, key_b64)?;
            let host_patterns: Vec<String> = effective_hosts
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(str::to_owned)
                .collect();
            if host_patterns.is_empty() {
                return Err(AuthGatewayError::InvalidArgument(format!(
                    "empty host pattern on known_hosts line {line_no}"
                )));
            }

            store.entries.push(KnownHostPinEntry {
                host_patterns: if hashed_host.is_some() {
                    Vec::new()
                } else {
                    host_patterns
                },
                hashed_host,
                algorithm: parsed_key.algorithm,
                sha256_fingerprint: parsed_key.sha256_fingerprint,
                revoked,
            });
        }
        Ok(store)
    }

    /// Pin an explicit `SHA256:<base64>` host-key fingerprint for `(host, port)`.
    pub fn pin_sha256_fingerprint(
        &mut self,
        host: &str,
        port: u16,
        algorithm: &str,
        sha256_fingerprint: &str,
    ) -> Result<(), AuthGatewayError> {
        let wire_alg = canonical_wire_key_type(algorithm).ok_or_else(|| {
            AuthGatewayError::InvalidArgument(format!(
                "unsupported SSH host key algorithm `{algorithm}`"
            ))
        })?;
        let trimmed = sha256_fingerprint.trim();
        let b64_part = trimmed.strip_prefix("SHA256:").ok_or_else(|| {
            AuthGatewayError::InvalidArgument(
                "pinned SSH fingerprint must start with `SHA256:`".to_owned(),
            )
        })?;
        let decoded = base64::engine::general_purpose::STANDARD_NO_PAD
            .decode(b64_part.trim_end_matches('='))
            .map_err(|err| {
                AuthGatewayError::InvalidArgument(format!("invalid SHA256 fingerprint: {err}"))
            })?;
        if decoded.len() != 32 {
            return Err(AuthGatewayError::InvalidArgument(
                "SHA256 fingerprint must decode to exactly 32 bytes".to_owned(),
            ));
        }
        let canonical_fp = format!(
            "SHA256:{}",
            base64::engine::general_purpose::STANDARD_NO_PAD.encode(decoded)
        );
        self.entries.push(KnownHostPinEntry {
            host_patterns: vec![canonical_known_host_pattern(host, port)],
            hashed_host: None,
            algorithm: wire_alg.to_owned(),
            sha256_fingerprint: canonical_fp,
            revoked: false,
        });
        Ok(())
    }

    /// Pin a parsed [`PresentedSshHostKey`] directly for `(host, port)`.
    pub fn pin_host_key(&mut self, host: &str, port: u16, key: &PresentedSshHostKey) {
        self.entries.push(KnownHostPinEntry {
            host_patterns: vec![canonical_known_host_pattern(host, port)],
            hashed_host: None,
            algorithm: key.algorithm.clone(),
            sha256_fingerprint: key.sha256_fingerprint.clone(),
            revoked: false,
        });
    }

    /// Returns `true` if at least one non-revoked pin exists for `(host, port)`.
    pub fn has_pin_for(&self, host: &str, port: u16) -> bool {
        self.entries
            .iter()
            .any(|entry| !entry.revoked && entry.matches_host(host, port))
    }

    /// Verify a presented SSH host key against pinned entries (fail-closed, zero TOFU).
    pub fn verify_host_key(
        &self,
        host: &str,
        port: u16,
        presented: &PresentedSshHostKey,
    ) -> Result<VerifiedSshHostKey, AuthGatewayError> {
        let mut expected = Vec::new();
        let mut matched = false;
        for entry in &self.entries {
            if !entry.matches_host(host, port) {
                continue;
            }
            if entry.revoked {
                if entry.sha256_fingerprint == presented.sha256_fingerprint {
                    return Err(AuthGatewayError::RevokedHostKey {
                        host: host.to_owned(),
                        port,
                    });
                }
                continue;
            }
            if !expected.contains(&entry.sha256_fingerprint) {
                expected.push(entry.sha256_fingerprint.clone());
            }
            if entry.algorithm == presented.algorithm
                && entry.sha256_fingerprint == presented.sha256_fingerprint
            {
                matched = true;
            }
        }
        if expected.is_empty() {
            return Err(AuthGatewayError::UnknownHostKey {
                host: host.to_owned(),
                port,
            });
        }
        if !matched {
            return Err(AuthGatewayError::HostKeyMismatch {
                host: host.to_owned(),
                port,
                expected,
                presented: presented.sha256_fingerprint.clone(),
            });
        }
        Ok(VerifiedSshHostKey {
            algorithm: presented.algorithm.clone(),
            sha256_fingerprint: presented.sha256_fingerprint.clone(),
        })
    }
}

/// Validated `[user@]host[:port]` SSH destination with option-injection protection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSshDestination {
    /// Optional validated SSH login username.
    pub username: Option<String>,
    /// Validated SSH host or IP literal (never `-`-prefixed).
    pub host: String,
    /// Optional explicit SSH port (defaults to 22 when `None`).
    pub port: Option<u16>,
}

impl ParsedSshDestination {
    /// Parse and strictly validate `[user@]host[:port]`.
    ///
    /// Rejects `-`-prefixed hosts/users, `ProxyCommand` injection, whitespace, control characters,
    /// embedded passwords, and shell metacharacters.
    pub fn parse(raw: &str) -> Result<Self, AuthGatewayError> {
        validate_no_control_or_whitespace(raw, "SSH destination")?;
        reject_option_or_proxy_injection(raw, "SSH destination")?;
        if raw.is_empty() {
            return Err(AuthGatewayError::InvalidArgument(
                "SSH destination must not be empty".to_owned(),
            ));
        }

        let (username, host_port_part) = match raw.rsplit_once('@') {
            Some(("", _)) => {
                return Err(AuthGatewayError::InvalidArgument(
                    "SSH destination has empty username before `@`".to_owned(),
                ));
            }
            Some((user_raw, rest)) => {
                if user_raw.contains(':') || user_raw.contains('@') {
                    return Err(AuthGatewayError::OptionInjectionBlocked(
                        "passwords and multi-hop `@` authorities are forbidden in SSH destinations"
                            .to_owned(),
                    ));
                }
                let validated_user = validate_ssh_user(user_raw)?;
                (Some(validated_user), rest)
            }
            None => (None, raw),
        };

        if host_port_part.is_empty() {
            return Err(AuthGatewayError::InvalidArgument(
                "SSH destination is missing host".to_owned(),
            ));
        }

        let (host_raw, port) = if let Some(after_open) = host_port_part.strip_prefix('[') {
            let close_idx = after_open.find(']').ok_or_else(|| {
                AuthGatewayError::InvalidArgument(
                    "unclosed IPv6 `[` bracket in SSH destination".to_owned(),
                )
            })?;
            let split_idx = close_idx.checked_add(2).ok_or_else(|| {
                AuthGatewayError::InvalidArgument("IPv6 bracket index overflow".to_owned())
            })?;
            let (bracketed, remainder) =
                host_port_part.split_at_checked(split_idx).ok_or_else(|| {
                    AuthGatewayError::InvalidArgument(
                        "malformed IPv6 bracket in SSH destination".to_owned(),
                    )
                })?;
            let parsed_port = if remainder.is_empty() {
                None
            } else if let Some(port_raw) = remainder.strip_prefix(':') {
                Some(parse_nonzero_port(port_raw, "SSH")?)
            } else {
                return Err(AuthGatewayError::InvalidArgument(
                    "invalid trailing characters after IPv6 literal in SSH destination".to_owned(),
                ));
            };
            (bracketed, parsed_port)
        } else if let Some((host_slice, port_slice)) = host_port_part.rsplit_once(':') {
            if host_slice.contains(':') {
                (host_port_part, None)
            } else {
                let parsed_port = parse_nonzero_port(port_slice, "SSH")?;
                (host_slice, Some(parsed_port))
            }
        } else {
            (host_port_part, None)
        };

        let host = validate_ssh_host(host_raw)?;
        Ok(Self {
            username,
            host,
            port,
        })
    }

    /// Effective TCP port (explicit port or [`DEFAULT_SSH_PORT`]).
    pub const fn effective_port(&self) -> u16 {
        match self.port {
            Some(explicit) => explicit,
            None => DEFAULT_SSH_PORT,
        }
    }

    /// Formatted `user@host` or `host` operand placed strictly after `--` in SSH argv.
    pub fn ssh_target_operand(&self) -> String {
        match &self.username {
            Some(user) => format!("{user}@{}", self.host),
            None => self.host.clone(),
        }
    }
}

/// Configuration for [`SshViaOAuthTunnel`].
#[derive(Debug, Clone)]
pub struct SshTunnelConfig {
    /// Raw `[user@]host[:port]` remote broker host destination (`--via`).
    pub via: String,
    /// OAuth provider identifier (e.g. `"anthropic"`, `"openai-codex"`).
    pub provider: String,
    /// Loopback callback port forwarded over SSH (`1024..=65535`).
    pub callback_port: u16,
    /// Path to the verified `known_hosts` file passed to `UserKnownHostsFile`.
    pub known_hosts_path: PathBuf,
    /// Verified in-memory pin store loaded from `known_hosts_path`.
    pub known_hosts: SshKnownHostsPinStore,
    /// Remote binary name invoked on the broker host (default `"oms"`).
    pub remote_binary: String,
}

/// Hardened SSH `--via` OAuth loopback tunnel builder and spawner.
#[derive(Debug, Clone)]
pub struct SshViaOAuthTunnel {
    destination: ParsedSshDestination,
    provider: String,
    callback_port: u16,
    known_hosts_path: PathBuf,
    known_hosts: SshKnownHostsPinStore,
    remote_binary: String,
}

impl SshViaOAuthTunnel {
    /// Validate every tunnel parameter fail-closed, verifying that `known_hosts` contains a
    /// SHA-256 pin for the target `(host, port)` and blocking all option/`ProxyCommand` injections.
    pub fn new(config: SshTunnelConfig) -> Result<Self, AuthGatewayError> {
        let destination = ParsedSshDestination::parse(&config.via)?;
        validate_safe_identifier(&config.provider, "OAuth provider")?;
        validate_safe_identifier(&config.remote_binary, "remote binary")?;

        if config.callback_port < MIN_CALLBACK_FORWARD_PORT {
            return Err(AuthGatewayError::InvalidArgument(format!(
                "OAuth callback port {} must be >= {MIN_CALLBACK_FORWARD_PORT}",
                config.callback_port
            )));
        }

        validate_known_hosts_path(&config.known_hosts_path)?;

        let ssh_port = destination.effective_port();
        if !config.known_hosts.has_pin_for(&destination.host, ssh_port) {
            return Err(AuthGatewayError::UnknownHostKey {
                host: destination.host,
                port: ssh_port,
            });
        }

        let canonical_known_hosts =
            canonicalize(&config.known_hosts_path).unwrap_or(config.known_hosts_path);
        validate_known_hosts_path(&canonical_known_hosts)?;
        Ok(Self {
            destination,
            provider: config.provider,
            callback_port: config.callback_port,
            known_hosts_path: canonical_known_hosts,
            known_hosts: config.known_hosts,
            remote_binary: config.remote_binary,
        })
    }

    /// Borrow the parsed SSH destination.
    pub const fn destination(&self) -> &ParsedSshDestination {
        &self.destination
    }

    /// Verify a presented remote host key against the pinned `known_hosts` store.
    pub fn verify_presented_host_key(
        &self,
        presented: &PresentedSshHostKey,
    ) -> Result<VerifiedSshHostKey, AuthGatewayError> {
        self.known_hosts.verify_host_key(
            &self.destination.host,
            self.destination.effective_port(),
            presented,
        )
    }

    /// Construct the hardened OpenSSH argument vector for local loopback OAuth callback forwarding.
    ///
    /// Security properties enforced in the generated argv:
    /// - `-F /dev/null` (ignores untrusted `~/.ssh/config` `ProxyCommand`/`LocalCommand` entries)
    /// - `-o StrictHostKeyChecking=yes` + `-o UserKnownHostsFile=<canonical_known_hosts>`
    /// - `-o ProxyCommand=none` + `-o PermitLocalCommand=no` + `-o ClearAllForwardings=yes`
    /// - `-o BatchMode=yes` + `-o ExitOnForwardFailure=yes` + `-o IdentitiesOnly=yes`
    /// - `-L 127.0.0.1:<port>:127.0.0.1:<port>` (strictly loopback-bound forward)
    /// - Explicit `--` option terminator before the `[user@]host` operand.
    pub fn build_ssh_argv(&self) -> Vec<String> {
        let known_hosts_arg = self.known_hosts_path.to_string_lossy();
        let port = self.callback_port;
        let ssh_port = self.destination.effective_port();
        let null_device = if cfg!(windows) { "NUL" } else { "/dev/null" };
        let remote_cmd = format!(
            "env OMS_OAUTH_CALLBACK_PORT={port} {} auth-broker login {}",
            self.remote_binary, self.provider
        );

        vec![
            "-F".to_owned(),
            null_device.to_owned(),
            "-o".to_owned(),
            "BatchMode=yes".to_owned(),
            "-o".to_owned(),
            "StrictHostKeyChecking=yes".to_owned(),
            "-o".to_owned(),
            format!("GlobalKnownHostsFile={null_device}"),
            "-o".to_owned(),
            format!("UserKnownHostsFile={known_hosts_arg}"),
            "-o".to_owned(),
            "ProxyCommand=none".to_owned(),
            "-o".to_owned(),
            "PermitLocalCommand=no".to_owned(),
            "-o".to_owned(),
            "ClearAllForwardings=yes".to_owned(),
            "-o".to_owned(),
            "ExitOnForwardFailure=yes".to_owned(),
            "-o".to_owned(),
            "IdentitiesOnly=yes".to_owned(),
            "-L".to_owned(),
            format!("127.0.0.1:{port}:127.0.0.1:{port}"),
            "-p".to_owned(),
            ssh_port.to_string(),
            "--".to_owned(),
            self.destination.ssh_target_operand(),
            remote_cmd,
        ]
    }

    /// Spawn the hardened `ssh` tunnel process inside a clean environment and owned [`ProcessTree`]
    /// so dropping the handle terminates the entire process group.
    pub fn spawn(&self, ssh_binary: &Path) -> Result<ProcessTree, AuthGatewayError> {
        let argv = self.build_ssh_argv();
        spawn_clean_env(ssh_binary, &argv, None, &[], StdioConfig::Piped).map_err(|err| {
            AuthGatewayError::Io(format!("failed to spawn hardened SSH tunnel: {err}"))
        })
    }
}

fn validate_known_hosts_path(path: &Path) -> Result<(), AuthGatewayError> {
    let raw = path.to_str().ok_or_else(|| {
        AuthGatewayError::InvalidArgument("known_hosts path must be valid UTF-8".to_owned())
    })?;
    validate_no_control_or_whitespace(raw, "known_hosts path")?;
    reject_option_or_proxy_injection(raw, "known_hosts path")?;
    if raw.chars().any(|ch| matches!(ch, '"' | '\'' | '=' | '%')) {
        return Err(AuthGatewayError::OptionInjectionBlocked(
            "known_hosts path must not contain quotes, '=', or OpenSSH '%' token characters"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_no_control_or_whitespace(raw: &str, label: &str) -> Result<(), AuthGatewayError> {
    if raw.bytes().any(|byte| byte == 0 || byte.is_ascii_control()) {
        return Err(AuthGatewayError::OptionInjectionBlocked(format!(
            "{label} must not contain control or NUL characters"
        )));
    }
    if raw.chars().any(char::is_whitespace) {
        return Err(AuthGatewayError::OptionInjectionBlocked(format!(
            "{label} must not contain whitespace"
        )));
    }
    Ok(())
}

fn reject_option_or_proxy_injection(raw: &str, label: &str) -> Result<(), AuthGatewayError> {
    if raw.starts_with('-') || raw.trim_start().starts_with('-') {
        return Err(AuthGatewayError::OptionInjectionBlocked(format!(
            "{label} must not start with `-`"
        )));
    }
    let lowered = raw.to_ascii_lowercase();
    for fragment in FORBIDDEN_OPTION_FRAGMENTS {
        if lowered.contains(fragment) {
            return Err(AuthGatewayError::OptionInjectionBlocked(format!(
                "{label} contains forbidden SSH directive `{fragment}`"
            )));
        }
    }
    Ok(())
}

fn validate_ssh_host(raw: &str) -> Result<String, AuthGatewayError> {
    validate_no_control_or_whitespace(raw, "SSH host")?;
    reject_option_or_proxy_injection(raw, "SSH host")?;
    if raw.is_empty() || raw.len() > 253 {
        return Err(AuthGatewayError::InvalidArgument(
            "SSH host must be 1..=253 bytes".to_owned(),
        ));
    }
    if let Some(inner) = raw
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
    {
        if inner.is_empty()
            || !inner.contains(':')
            || !inner
                .chars()
                .all(|ch| ch.is_ascii_hexdigit() || ch == ':' || ch == '.')
        {
            return Err(AuthGatewayError::InvalidArgument(format!(
                "invalid IPv6 SSH host `{raw}`"
            )));
        }
        return Ok(inner.to_owned());
    }
    if raw.contains(':') {
        let colons = raw.bytes().filter(|&byte| byte == b':').count();
        if colons >= 2
            && raw
                .chars()
                .all(|ch| ch.is_ascii_hexdigit() || ch == ':' || ch == '.')
        {
            return Ok(raw.to_owned());
        }
        return Err(AuthGatewayError::InvalidArgument(format!(
            "invalid colon in SSH host `{raw}`"
        )));
    }
    if !raw
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
    {
        return Err(AuthGatewayError::OptionInjectionBlocked(format!(
            "SSH host `{raw}` contains forbidden metacharacters"
        )));
    }
    Ok(raw.to_owned())
}

fn validate_ssh_user(raw: &str) -> Result<String, AuthGatewayError> {
    validate_no_control_or_whitespace(raw, "SSH user")?;
    reject_option_or_proxy_injection(raw, "SSH user")?;
    if raw.is_empty() || raw.len() > 64 {
        return Err(AuthGatewayError::InvalidArgument(
            "SSH username must be 1..=64 bytes".to_owned(),
        ));
    }
    if !raw
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
    {
        return Err(AuthGatewayError::OptionInjectionBlocked(format!(
            "SSH username `{raw}` contains forbidden characters"
        )));
    }
    Ok(raw.to_owned())
}

fn validate_safe_identifier(raw: &str, label: &str) -> Result<(), AuthGatewayError> {
    validate_no_control_or_whitespace(raw, label)?;
    reject_option_or_proxy_injection(raw, label)?;
    if raw.is_empty() || raw.len() > 128 {
        return Err(AuthGatewayError::InvalidArgument(format!(
            "{label} must be 1..=128 bytes"
        )));
    }
    if !raw
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
    {
        return Err(AuthGatewayError::OptionInjectionBlocked(format!(
            "{label} `{raw}` contains forbidden metacharacters"
        )));
    }
    Ok(())
}

fn parse_nonzero_port(raw: &str, label: &str) -> Result<u16, AuthGatewayError> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(AuthGatewayError::InvalidArgument(format!(
            "invalid {label} port `{raw}`"
        )));
    }
    let port = raw.parse::<u16>().map_err(|_| {
        AuthGatewayError::InvalidArgument(format!("{label} port `{raw}` out of range 1..=65535"))
    })?;
    if port == 0 {
        return Err(AuthGatewayError::InvalidArgument(format!(
            "{label} port 0 is forbidden"
        )));
    }
    Ok(port)
}

fn canonical_known_host_pattern(host: &str, port: u16) -> String {
    let bare = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host)
        .to_ascii_lowercase();
    if port == DEFAULT_SSH_PORT && !bare.contains(':') {
        bare
    } else {
        format!("[{bare}]:{port}")
    }
}

fn patterns_match_host(patterns: &[String], host: &str, port: u16, revoked: bool) -> bool {
    let bare = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host)
        .to_ascii_lowercase();
    let bracketed = format!("[{bare}]:{port}");

    let mut matched_positive = false;
    for pattern in patterns {
        let negated = pattern.starts_with('!');
        let glob = pattern.strip_prefix('!').unwrap_or(pattern);
        let is_match = if revoked {
            glob_match_ascii(glob, &bracketed)
                || (port == DEFAULT_SSH_PORT && glob_match_ascii(glob, &bare))
        } else if glob.starts_with('[') && glob.contains("]:") {
            glob.eq_ignore_ascii_case(&bracketed)
        } else if port == DEFAULT_SSH_PORT {
            glob_match_ascii(glob, &bare)
        } else {
            false
        };
        if is_match {
            if negated {
                return false;
            }
            matched_positive = true;
        }
    }
    matched_positive
}

fn glob_match_ascii(pattern: &str, text: &str) -> bool {
    let pat = pattern.as_bytes();
    let input = text.as_bytes();
    let mut pat_idx = 0usize;
    let mut txt_idx = 0usize;
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while txt_idx < input.len() {
        let pat_byte = pat.get(pat_idx).copied();
        let txt_byte = input.get(txt_idx).copied();
        if pat_byte == Some(b'*') {
            star_idx = Some(pat_idx);
            match_idx = txt_idx;
            pat_idx = pat_idx.saturating_add(1);
        } else if pat_byte == Some(b'?')
            || pat_byte
                .zip(txt_byte)
                .is_some_and(|(left, right)| left.eq_ignore_ascii_case(&right))
        {
            pat_idx = pat_idx.saturating_add(1);
            txt_idx = txt_idx.saturating_add(1);
        } else if let Some(star) = star_idx {
            pat_idx = star.saturating_add(1);
            match_idx = match_idx.saturating_add(1);
            txt_idx = match_idx;
        } else {
            return false;
        }
    }
    while pat.get(pat_idx) == Some(&b'*') {
        pat_idx = pat_idx.saturating_add(1);
    }
    pat_idx == pat.len()
}
