//! Confined `CLIProxyAPI` JSON credential importer (`CS-34`, `CS-37`, `CS-48`, `CS-49`).
//!
//! Reads single JSON files or directories of `*.json` credential files strictly through
//! [`oms_platform_fs_safe::ConfinedRoot`] (never following escaping symlinks), validates every
//! field fail-closed, redacts secrets in `Debug` output, and imports valid OAuth rows into any
//! [`BrokerStorePort`].

use std::{fmt, path::Path};

use oms_platform_fs_safe::{ConfinedRoot, EntryKind};
use serde::Deserialize;

use crate::{
    error::AuthGatewayError,
    secret::{SecretText, StoredOAuthSecret, StoredSecretPayload},
    store_port::BrokerStorePort,
};

/// Maximum number of JSON files inspected in a single directory import (`CS-37`).
pub const MAX_IMPORT_FILES: usize = 256;

/// Maximum byte size permitted for a single `CLIProxyAPI` JSON file (256 KiB, `CS-37`).
pub const MAX_IMPORT_FILE_BYTES: usize = 256 * 1024;

/// Options controlling `CLIProxyAPI` credential import planning.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliProxyImportOptions {
    /// Override the OMS provider ID instead of inferring it from the JSON `type` or filename.
    pub provider_override: Option<String>,
    /// Keep credentials whose JSON carries `"disabled": true` (default `false`).
    pub include_disabled: bool,
}

/// One validated `CLIProxyAPI` credential ready for import.
///
/// Redacts `secret` in `Debug` because [`StoredOAuthSecret`] prints `"<redacted>"`.
#[derive(Clone, PartialEq, Eq)]
pub struct ImportPlanEntry {
    /// Relative source filename within the confined import directory.
    pub source_file: String,
    /// Resolved OMS provider identifier (e.g. `"anthropic"`, `"openai-codex"`).
    pub provider: String,
    /// Optional account email.
    pub email: Option<String>,
    /// Optional provider account ID.
    pub account_id: Option<String>,
    /// Parsed access-token expiry timestamp in Unix epoch milliseconds.
    pub expires_at_unix_ms: u64,
    /// Whether the source JSON had `"disabled": true`.
    pub disabled: bool,
    /// Validated broker-stored OAuth secret (zeroized on drop).
    pub secret: StoredOAuthSecret,
}

impl fmt::Debug for ImportPlanEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ImportPlanEntry")
            .field("source_file", &self.source_file)
            .field("provider", &self.provider)
            .field("email", &self.email)
            .field("account_id", &self.account_id)
            .field("expires_at_unix_ms", &self.expires_at_unix_ms)
            .field("disabled", &self.disabled)
            .field("secret", &"<redacted>")
            .finish()
    }
}

/// Reason a candidate file was skipped during import planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedImportFile {
    /// Relative source filename.
    pub file: String,
    /// Human-readable skip reason (never contains raw secret bytes).
    pub reason: String,
}

/// Dry-run or pre-execution plan produced by [`CliProxyApiImporter`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportPlan {
    /// Validated credentials ready to import.
    pub entries: Vec<ImportPlanEntry>,
    /// Malformed, disabled, or unrecognized files skipped fail-closed.
    pub skipped: Vec<SkippedImportFile>,
}

/// Summary returned after committing an [`ImportPlan`] into a [`BrokerStorePort`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportExecutionReport {
    /// Number of credentials successfully upserted.
    pub imported_count: usize,
    /// Number of files skipped during planning.
    pub skipped_count: usize,
    /// Providers updated during the import.
    pub providers: Vec<String>,
}

#[derive(Deserialize)]
struct CliProxyRawJson {
    #[serde(rename = "type")]
    kind: Option<String>,
    access_token: Option<String>,
    refresh_token: Option<String>,
    expired: Option<String>,
    email: Option<String>,
    account_id: Option<String>,
    #[serde(default)]
    disabled: bool,
}

/// Confined importer for `CLIProxyAPI` JSON credential files.
#[derive(Debug, Clone, Default)]
pub struct CliProxyApiImporter {
    max_files: usize,
    max_file_bytes: usize,
}

impl CliProxyApiImporter {
    /// Create a [`CliProxyApiImporter`] with default safety bounds.
    pub const fn new() -> Self {
        Self {
            max_files: MAX_IMPORT_FILES,
            max_file_bytes: MAX_IMPORT_FILE_BYTES,
        }
    }

    /// Override maximum file count and per-file byte limit (capped at default hard maximums).
    pub fn with_limits(mut self, max_files: usize, max_file_bytes: usize) -> Self {
        self.max_files = max_files.clamp(1, MAX_IMPORT_FILES);
        self.max_file_bytes = max_file_bytes.clamp(1, MAX_IMPORT_FILE_BYTES);
        self
    }

    /// Inspect all top-level `*.json` regular files under `dir` using a confined directory handle
    /// (rejecting symlinks and oversized files).
    pub fn plan_directory(
        &self,
        dir: &Path,
        options: &CliProxyImportOptions,
    ) -> Result<ImportPlan, AuthGatewayError> {
        let root = ConfinedRoot::open(dir).map_err(|err| {
            AuthGatewayError::ImportFailed(format!("failed to open confined import root: {err}"))
        })?;
        let listing = root.list_dir_bounded("", self.max_files).map_err(|err| {
            AuthGatewayError::ImportFailed(format!("failed to list import directory: {err}"))
        })?;

        let mut filenames: Vec<String> = listing
            .into_iter()
            .filter(|entry| {
                entry.kind == EntryKind::File
                    && Path::new(&entry.name)
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            })
            .map(|entry| entry.name)
            .collect();
        filenames.sort();

        let mut plan = ImportPlan::default();
        for filename in filenames {
            self.inspect_confined_file(&root, &filename, options, &mut plan);
        }
        Ok(plan)
    }

    /// Inspect a single `CLIProxyAPI` JSON file safely through its parent directory's
    /// [`ConfinedRoot`].
    pub fn plan_file(
        &self,
        file_path: &Path,
        options: &CliProxyImportOptions,
    ) -> Result<ImportPlan, AuthGatewayError> {
        let parent = file_path.parent().ok_or_else(|| {
            AuthGatewayError::ImportFailed("import file path has no parent directory".to_owned())
        })?;
        let file_name = file_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                AuthGatewayError::ImportFailed("import filename must be valid UTF-8".to_owned())
            })?;
        let root = ConfinedRoot::open(parent).map_err(|err| {
            AuthGatewayError::ImportFailed(format!("failed to open parent import root: {err}"))
        })?;
        let mut plan = ImportPlan::default();
        self.inspect_confined_file(&root, file_name, options, &mut plan);
        Ok(plan)
    }

    /// Parse a single raw JSON payload (useful for in-memory tests and custom transports).
    pub fn parse_json_entry(
        &self,
        source_file: &str,
        raw_bytes: &[u8],
        options: &CliProxyImportOptions,
    ) -> Result<ImportPlanEntry, AuthGatewayError> {
        if raw_bytes.len() > self.max_file_bytes {
            return Err(AuthGatewayError::PayloadTooLarge {
                limit_bytes: self.max_file_bytes,
            });
        }
        let parsed: CliProxyRawJson = serde_json::from_slice(raw_bytes).map_err(|err| {
            AuthGatewayError::ImportFailed(format!("malformed CLIProxyAPI JSON: {err}"))
        })?;
        if parsed.disabled && !options.include_disabled {
            return Err(AuthGatewayError::ImportFailed(
                "credential is marked disabled (enable include_disabled to import)".to_owned(),
            ));
        }
        let provider = resolve_cliproxy_provider(
            parsed.kind.as_deref(),
            source_file,
            options.provider_override.as_deref(),
        )
        .ok_or_else(|| {
            AuthGatewayError::ImportFailed(format!(
                "cannot map CLIProxyAPI type `{}` to an OMS provider",
                parsed.kind.as_deref().unwrap_or("?")
            ))
        })?;

        let access_raw = parsed
            .access_token
            .filter(|val| !val.trim().is_empty())
            .ok_or_else(|| {
                AuthGatewayError::ImportFailed("missing `access_token` field".to_owned())
            })?;
        let refresh_raw = parsed
            .refresh_token
            .filter(|val| !val.trim().is_empty())
            .ok_or_else(|| {
                AuthGatewayError::ImportFailed("missing `refresh_token` field".to_owned())
            })?;
        let expired_raw = parsed.expired.as_deref().ok_or_else(|| {
            AuthGatewayError::ImportFailed("missing `expired` RFC 3339 timestamp".to_owned())
        })?;
        let expires_at_unix_ms = parse_rfc3339_unix_ms(expired_raw)?;

        let access = SecretText::new(access_raw)?;
        let refresh = SecretText::new(refresh_raw)?;
        let email = parsed.email.filter(|val| !val.trim().is_empty());
        let account_id = parsed.account_id.filter(|val| !val.trim().is_empty());

        let mut secret =
            StoredOAuthSecret::new(access, expires_at_unix_ms).with_refresh_token(refresh);
        if let Some(ref addr) = email {
            secret = secret.with_email(addr.clone());
        }
        if let Some(ref acct) = account_id {
            secret = secret.with_account_id(acct.clone());
        }
        secret.validate()?;

        Ok(ImportPlanEntry {
            source_file: source_file.to_owned(),
            provider,
            email,
            account_id,
            expires_at_unix_ms,
            disabled: parsed.disabled,
            secret,
        })
    }

    /// Upsert all entries in `plan` into `store`.
    pub async fn import_into_store(
        &self,
        store: &dyn BrokerStorePort,
        plan: &ImportPlan,
    ) -> Result<ImportExecutionReport, AuthGatewayError> {
        let mut providers = Vec::new();
        for entry in &plan.entries {
            let identity_key = derive_import_identity_key(entry);
            store
                .upsert_credential(
                    &entry.provider,
                    StoredSecretPayload::OAuth(Box::new(entry.secret.clone())),
                    identity_key,
                )
                .await?;
            if !providers.contains(&entry.provider) {
                providers.push(entry.provider.clone());
            }
        }
        Ok(ImportExecutionReport {
            imported_count: plan.entries.len(),
            skipped_count: plan.skipped.len(),
            providers,
        })
    }

    fn inspect_confined_file(
        &self,
        root: &ConfinedRoot,
        filename: &str,
        options: &CliProxyImportOptions,
        plan: &mut ImportPlan,
    ) {
        let bounded = match root.read_file_bounded(filename, self.max_file_bytes) {
            Ok(read) => read,
            Err(err) => {
                plan.skipped.push(SkippedImportFile {
                    file: filename.to_owned(),
                    reason: format!("confined read rejected: {err}"),
                });
                return;
            }
        };
        if bounded.truncated {
            plan.skipped.push(SkippedImportFile {
                file: filename.to_owned(),
                reason: format!("file exceeds maximum size of {} bytes", self.max_file_bytes),
            });
            return;
        }
        match self.parse_json_entry(filename, &bounded.bytes, options) {
            Ok(entry) => plan.entries.push(entry),
            Err(err) => plan.skipped.push(SkippedImportFile {
                file: filename.to_owned(),
                reason: err.to_string(),
            }),
        }
    }
}

fn derive_import_identity_key(entry: &ImportPlanEntry) -> Option<String> {
    if let Some(email) = &entry.email {
        return Some(format!("email:{}", email.trim().to_ascii_lowercase()));
    }
    entry
        .account_id
        .as_ref()
        .map(|acct| format!("account:{}", acct.trim().to_ascii_lowercase()))
}

fn map_cliproxy_type(kind: &str) -> Option<&'static str> {
    match kind {
        "claude" => Some("anthropic"),
        "codex" => Some("openai-codex"),
        "antigravity" => Some("google-antigravity"),
        _ => None,
    }
}

fn resolve_cliproxy_provider(
    raw_type: Option<&str>,
    filename: &str,
    override_id: Option<&str>,
) -> Option<String> {
    if let Some(explicit) = override_id.map(str::trim).filter(|val| !val.is_empty()) {
        return Some(explicit.to_owned());
    }
    if let Some(kind) = raw_type.map(|val| val.trim().to_ascii_lowercase()) {
        if let Some(mapped) = map_cliproxy_type(&kind) {
            return Some(mapped.to_owned());
        }
    }
    let stem = filename
        .rsplit('/')
        .next()
        .unwrap_or(filename)
        .strip_suffix(".json")
        .unwrap_or(filename)
        .to_ascii_lowercase();
    for prefix in ["claude", "codex", "antigravity"] {
        if stem == prefix || stem.starts_with(&format!("{prefix}-")) {
            return map_cliproxy_type(prefix).map(str::to_owned);
        }
    }
    None
}

/// Pure-Rust checked `RFC 3339` timestamp parser returning Unix epoch milliseconds (`CS-35`, `CS-36`).
///
/// Accepts `YYYY-MM-DDTHH:MM:SS[.frac](Z|±HH:MM)` (and lowercase `t`/`z`). Rejects pre-1970 dates,
/// invalid calendar dates, and malformed offsets.
pub fn parse_rfc3339_unix_ms(raw: &str) -> Result<u64, AuthGatewayError> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() < 20 {
        return Err(AuthGatewayError::ImportFailed(format!(
            "invalid RFC 3339 timestamp `{trimmed}`"
        )));
    }
    let year = parse_ascii_u32(bytes.get(0..4))?;
    let month = parse_ascii_u32(bytes.get(5..7))?;
    let day = parse_ascii_u32(bytes.get(8..10))?;
    let hour = parse_ascii_u32(bytes.get(11..13))?;
    let minute = parse_ascii_u32(bytes.get(14..16))?;
    let second = parse_ascii_u32(bytes.get(17..19))?;

    let sep_ok = bytes.get(4) == Some(&b'-')
        && bytes.get(7) == Some(&b'-')
        && matches!(bytes.get(10), Some(b'T' | b't' | b' '))
        && bytes.get(13) == Some(&b':')
        && bytes.get(16) == Some(&b':');
    if !sep_ok {
        return Err(AuthGatewayError::ImportFailed(format!(
            "invalid RFC 3339 delimiters in `{trimmed}`"
        )));
    }
    if year < 1970 || !(1..=12).contains(&month) || hour > 23 || minute > 59 || second > 59 {
        return Err(AuthGatewayError::ImportFailed(format!(
            "out-of-range RFC 3339 date/time in `{trimmed}`"
        )));
    }
    let max_day = days_in_month(year, month);
    if day == 0 || day > max_day {
        return Err(AuthGatewayError::ImportFailed(format!(
            "invalid calendar day in `{trimmed}`"
        )));
    }

    let mut cursor = 19usize;
    let mut millis: u64 = 0;
    if bytes.get(cursor) == Some(&b'.') {
        cursor = cursor.saturating_add(1);
        let frac_start = cursor;
        while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
            cursor = cursor.saturating_add(1);
        }
        let frac_len = cursor.saturating_sub(frac_start);
        if frac_len == 0 {
            return Err(AuthGatewayError::ImportFailed(format!(
                "empty fractional seconds in `{trimmed}`"
            )));
        }
        let d0 = u64::from(
            bytes
                .get(frac_start)
                .copied()
                .unwrap_or(b'0')
                .saturating_sub(b'0'),
        );
        let d1 = u64::from(
            bytes
                .get(frac_start.saturating_add(1))
                .copied()
                .filter(u8::is_ascii_digit)
                .unwrap_or(b'0')
                .saturating_sub(b'0'),
        );
        let d2 = u64::from(
            bytes
                .get(frac_start.saturating_add(2))
                .copied()
                .filter(u8::is_ascii_digit)
                .unwrap_or(b'0')
                .saturating_sub(b'0'),
        );
        millis = d0
            .saturating_mul(100)
            .saturating_add(d1.saturating_mul(10))
            .saturating_add(d2);
    }

    let tz_offset_secs: i64 = match bytes.get(cursor) {
        Some(b'Z' | b'z') if cursor.saturating_add(1) == bytes.len() => 0,
        Some(&sign @ (b'+' | b'-')) => {
            let expected_end = cursor.saturating_add(6);
            if bytes.len() != expected_end || bytes.get(cursor.saturating_add(3)) != Some(&b':') {
                return Err(AuthGatewayError::ImportFailed(format!(
                    "malformed RFC 3339 timezone offset in `{trimmed}`"
                )));
            }
            let tz_h =
                parse_ascii_u32(bytes.get(cursor.saturating_add(1)..cursor.saturating_add(3)))?;
            let tz_m = parse_ascii_u32(bytes.get(cursor.saturating_add(4)..expected_end))?;
            if tz_h > 23 || tz_m > 59 {
                return Err(AuthGatewayError::ImportFailed(format!(
                    "out-of-range RFC 3339 timezone offset in `{trimmed}`"
                )));
            }
            let total = i64::from(tz_h)
                .checked_mul(3_600)
                .and_then(|secs| secs.checked_add(i64::from(tz_m).checked_mul(60)?))
                .ok_or_else(|| {
                    AuthGatewayError::ImportFailed("timezone offset overflow".to_owned())
                })?;
            if sign == b'+' {
                total
            } else {
                total.checked_neg().ok_or_else(|| {
                    AuthGatewayError::ImportFailed("timezone offset overflow".to_owned())
                })?
            }
        }
        _ => {
            return Err(AuthGatewayError::ImportFailed(format!(
                "missing or malformed RFC 3339 timezone in `{trimmed}`"
            )));
        }
    };

    let days_since_epoch = days_from_civil(year, month, day)?;
    let local_secs = days_since_epoch
        .checked_mul(86_400)
        .and_then(|secs| secs.checked_add(i64::from(hour).checked_mul(3_600)?))
        .and_then(|secs| secs.checked_add(i64::from(minute).checked_mul(60)?))
        .and_then(|secs| secs.checked_add(i64::from(second)))
        .ok_or_else(|| AuthGatewayError::ImportFailed("timestamp seconds overflow".to_owned()))?;
    let utc_secs = local_secs.checked_sub(tz_offset_secs).ok_or_else(|| {
        AuthGatewayError::ImportFailed("timestamp UTC conversion overflow".to_owned())
    })?;
    let utc_secs_u64 = u64::try_from(utc_secs).map_err(|_| {
        AuthGatewayError::ImportFailed(format!(
            "RFC 3339 timestamp `{trimmed}` precedes Unix epoch"
        ))
    })?;
    utc_secs_u64
        .checked_mul(1_000)
        .and_then(|base| base.checked_add(millis))
        .ok_or_else(|| AuthGatewayError::ImportFailed("timestamp milliseconds overflow".to_owned()))
}

fn parse_ascii_u32(slice: Option<&[u8]>) -> Result<u32, AuthGatewayError> {
    let bytes = slice.ok_or_else(|| {
        AuthGatewayError::ImportFailed("truncated RFC 3339 numeric component".to_owned())
    })?;
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(AuthGatewayError::ImportFailed(
            "non-digit RFC 3339 numeric component".to_owned(),
        ));
    }
    let text = std::str::from_utf8(bytes).map_err(|_| {
        AuthGatewayError::ImportFailed("invalid UTF-8 in RFC 3339 timestamp".to_owned())
    })?;
    text.parse::<u32>()
        .map_err(|_| AuthGatewayError::ImportFailed("RFC 3339 integer overflow".to_owned()))
}

const fn is_leap_year(year: u32) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

const fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's civil-from-days inverse algorithm using checked 64-bit arithmetic.
fn days_from_civil(year: u32, month: u32, day: u32) -> Result<i64, AuthGatewayError> {
    let adjusted_year = if month <= 2 {
        i64::from(year).saturating_sub(1)
    } else {
        i64::from(year)
    };
    let era = adjusted_year.div_euclid(400);
    let yoe = adjusted_year.rem_euclid(400);
    let shifted_month = if month > 2 {
        i64::from(month).saturating_sub(3)
    } else {
        i64::from(month).saturating_add(9)
    };
    let doy = shifted_month
        .saturating_mul(153)
        .saturating_add(2)
        .div_euclid(5)
        .saturating_add(i64::from(day))
        .saturating_sub(1);
    let doe = yoe
        .saturating_mul(365)
        .saturating_add(yoe.div_euclid(4))
        .saturating_sub(yoe.div_euclid(100))
        .saturating_add(doy);
    era.checked_mul(146_097)
        .and_then(|base| base.checked_add(doe))
        .and_then(|total| total.checked_sub(719_468))
        .ok_or_else(|| AuthGatewayError::ImportFailed("civil date calculation overflow".to_owned()))
}
