//! Pre-egress secret scrubbing backed by `oms-redaction-kernel` and generic credential pattern
//! detectors (`RFC-0001 R7`, `CS-55`).

use std::{
    fmt,
    sync::{Arc, PoisonError, RwLock},
};

use oms_redaction_kernel::{LiteralRule, VerifiedMultiLiteralRedactor, redact_multi_whole_exec};
use oms_sdk::sanitize_terminal_text;
use oms_security_runtime::{
    MAX_PROTECTED_SECRET_BYTES, MIN_REDACTED_KEY_BYTES, scrub_generic_secret_patterns,
};
use zeroize::Zeroize as _;

use crate::{error::AuthGatewayError, secret::StoredSecretPayload};

/// Replacement sentinel emitted when a registered secret literal is redacted.
pub const REDACTED_SENTINEL: &[u8] = b"[REDACTED]";

/// Maximum distinct protected secret literals registered in one [`GatewayRedactor`] (`CS-37`).
pub const MAX_REDACTION_RULES: usize = 2_048;

/// Shared secret scrubber combining Verus-verified `oms-redaction-kernel` literal redaction with
/// generic credential-pattern scrubbing (`CS-55`).
#[derive(Clone)]
pub struct GatewayRedactor {
    rules: Arc<RwLock<Vec<LiteralRule>>>,
}

impl Default for GatewayRedactor {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for GatewayRedactor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rule_count = self.rules.read().map_or(0, |guard| guard.len());
        formatter
            .debug_struct("GatewayRedactor")
            .field("rule_count", &rule_count)
            .finish()
    }
}

impl GatewayRedactor {
    /// Construct an empty [`GatewayRedactor`].
    pub fn new() -> Self {
        Self {
            rules: Arc::new(RwLock::new(Vec::new())),
        }
    }

    /// Register a raw secret literal for pre-egress redaction.
    ///
    /// Values shorter than [`MIN_REDACTED_KEY_BYTES`] are skipped to avoid garbling ordinary text
    /// (`CS-55`). Values exceeding [`MAX_PROTECTED_SECRET_BYTES`] fail closed.
    pub fn protect_secret_bytes(&self, literal: &[u8]) -> Result<(), AuthGatewayError> {
        if literal.len() < MIN_REDACTED_KEY_BYTES {
            return Ok(());
        }
        if literal.len() > MAX_PROTECTED_SECRET_BYTES {
            return Err(AuthGatewayError::Redaction(format!(
                "secret literal exceeds maximum protected length of {MAX_PROTECTED_SECRET_BYTES} bytes"
            )));
        }
        let mut guard = self.rules.write().unwrap_or_else(PoisonError::into_inner);
        if !guard.iter().any(|existing| existing.pattern == literal) {
            if guard.len() >= MAX_REDACTION_RULES {
                return Err(AuthGatewayError::Redaction(format!(
                    "protected secret rule count exceeds limit {MAX_REDACTION_RULES}"
                )));
            }
            guard.push(LiteralRule::new(
                literal.to_vec(),
                REDACTED_SENTINEL.to_vec(),
            ));
        }
        Ok(())
    }

    /// Register a UTF-8 secret literal for pre-egress redaction.
    pub fn protect_secret_str(&self, literal: &str) -> Result<(), AuthGatewayError> {
        self.protect_secret_bytes(literal.as_bytes())
    }

    /// Register all secret fields carried by a [`StoredSecretPayload`] (including `access_token`,
    /// `refresh_token`, `client_secret`, `dpop_private_key`, and `api_key`).
    pub fn protect_payload(&self, payload: &StoredSecretPayload) -> Result<(), AuthGatewayError> {
        let mut literals = Vec::new();
        payload.collect_secret_literals(&mut literals);
        let mut result = Ok(());
        for literal in &mut literals {
            if result.is_ok() {
                result = self.protect_secret_bytes(literal);
            }
            literal.zeroize();
        }
        result
    }

    /// Scrub arbitrary bytes through `oms-redaction-kernel` and generic secret pattern detectors.
    ///
    /// Scans every valid UTF-8 chunk via `utf8_chunks()` so stray invalid UTF-8 bytes NEVER bypass
    /// generic secret pattern detection. Fails closed to a generic marker if the kernel fails.
    pub fn scrub_bytes(&self, input: &[u8]) -> Vec<u8> {
        let literal_scrubbed = {
            let guard = self.rules.read().unwrap_or_else(PoisonError::into_inner);
            if guard.is_empty() {
                input.to_vec()
            } else {
                redact_multi_whole_exec(&guard, input)
                    .unwrap_or_else(|_| b"[REDACTED: kernel failure]".to_vec())
            }
        };
        let mut out = Vec::with_capacity(literal_scrubbed.len());
        for chunk in literal_scrubbed.utf8_chunks() {
            if !chunk.valid().is_empty() {
                out.extend_from_slice(scrub_generic_secret_patterns(chunk.valid()).0.as_bytes());
            }
            if !chunk.invalid().is_empty() {
                out.extend_from_slice(chunk.invalid());
            }
        }
        out
    }

    /// Scrub UTF-8 text through `oms-redaction-kernel` and generic secret pattern detectors.
    pub fn scrub_str(&self, input: &str) -> String {
        let scrubbed = self.scrub_bytes(input.as_bytes());
        String::from_utf8_lossy(&scrubbed).into_owned()
    }

    /// Scrub UTF-8 diagnostic/error text through `oms-redaction-kernel`, generic secret pattern
    /// detectors, and `oms_sdk::sanitize_terminal_text` (`CS-55`, `CS-85`).
    pub fn scrub_diagnostic_str(&self, input: &str) -> String {
        let scrubbed = self.scrub_str(input);
        sanitize_terminal_text(&scrubbed)
    }

    /// Build a bounded-delay streaming redactor snapshot using `oms-redaction-kernel` for
    /// incremental SSE/chunk redaction.
    pub fn streaming_redactor(&self) -> Result<VerifiedMultiLiteralRedactor, AuthGatewayError> {
        let rules = self
            .rules
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        VerifiedMultiLiteralRedactor::new(rules, MAX_PROTECTED_SECRET_BYTES).map_err(|err| {
            AuthGatewayError::Redaction(format!("failed to build stream redactor: {err:?}"))
        })
    }
}
