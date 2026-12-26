# `oms-auth-gateway`

Standalone opt-in remote HTTP auth broker and multi-protocol auth gateway proxy for OMS.

## Architecture

`oms-auth-gateway` is split into two feature-gated modules (`broker` and `gateway`, both enabled by default) over a shared security core:

- **`broker`**:
  - `BrokerStorePort` & `InMemoryBrokerStore`: storage trait decoupling this crate from `oms-auth` (`CS-29`).
  - `BrokerWireSnapshot` & `EncryptedSnapshotCache`: wire-safe credential snapshot projection and AES-256-GCM local cache with URL-bound AAD.
  - `SingleFlightRefreshCoordinator`: per-credential single-flight OAuth refresh coalescing that strictly rechecks cooldown windows and sliding-window refresh count limits under the flight lock.
  - `AuthBrokerServer` & `RemoteAuthBrokerClient`: bounded HTTP/1.1 broker server and DNS-pinned remote client supporting `/v1/healthz`, `/v1/snapshot` (ETag + long-poll), `/v1/snapshot/stream` (SSE), `/v1/credential`, `/v1/credential/:id/refresh`, disable / compare-and-set disable, cooldown blocks, and observed usage reporting.
  - `SshViaOAuthTunnel`: hardened SSH `--via` OAuth loopback callback tunnel enforcing strict `known_hosts` SHA-256 pinning (zero TOFU) and blocking `-`-prefixed host/user and `ProxyCommand` injection.
  - `CliProxyApiImporter`: `ConfinedRoot`-backed importer for `CLIProxyAPI` JSON credential files with strict `RFC 3339` expiry parsing.

- **`gateway`**:
  - `ScopedClientToken` & `GatewayClientRegistry`: SHA-256 hashed bearer token storage with constant-time verification (`subtle::ConstantTimeEq`), fail-closed hot reload, misplaced-bearer rejection, and `(allowed_providers, allowed_routes, allowed_models, quota)` enforcement.
  - `ProtocolTranslator`: canonical bidirectional translation for OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), Anthropic Messages (`/v1/messages`), and Pi-native streaming (`/v1/pi/stream`), with `oms-redaction-kernel` pre-egress scrubbing.
  - `AuthGatewayRouter`, `AuthGatewayServer`, & `PinnedUpstreamForwarder`: loopback-default HTTP/1.1 proxy server with bounded connections, bodies, and SSE caps.
  - `StdioGatewayTransport`: bounded concurrent newline-delimited JSON (`JSONL`) sidecar transport over `AsyncBufRead` / `AsyncWrite`.
  - `GatewayHealthChecker`: sequential standard and `--strict` per-credential health prober with model-candidate fallback and scrubbed diagnostics.

## Security Invariants

- `#![forbid(unsafe_code)]` across the entire crate.
- Zero `oms-auth` dependency (`BrokerStorePort` trait decoupling).
- Wire snapshots and token endpoints never emit `refresh_token`, `client_secret`, or `dpop_private_key`; inbound wire parsing fails closed if any forbidden key appears.
- All secret structs zeroize memory on `Drop` and redact `Debug` / `Display` output.
- Servers default strictly to `127.0.0.1` and reject non-loopback bindings without explicit operator opt-in and bearer authentication.
- Outbound HTTP forwarding enforces DNS-pinned `HttpCredentialBroker::execute_http_pinned`, `RedirectPolicy::DenyAll`, SSRF IP/origin filtering, and `oms-redaction-kernel` pre-egress scrubbing.

## Verification

Requires Rust `1.100.1` (`rust-toolchain.toml`), `nightly-2026-11-22` (`rustfmt`), and `taplo`:

```bash
taplo fmt --check
cargo +nightly-2026-11-22 fmt --all -- --check
cargo clippy --workspace --all-targets -- --deny warnings
cargo clippy --workspace --all-targets --all-features -- --deny warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace --all-features
```
