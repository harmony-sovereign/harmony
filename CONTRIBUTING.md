# Contributing to Harmony Sovereign

Thank you for helping build private, peer-to-peer distributed AI! Every external contribution is governed by the Contributor License Agreement in [`CLA.md`](CLA.md).

---

## 1. Open-Core Licensing & CLA

- **Dual License Core (`AGPL-3.0-only` + `COMMERCIAL.md`):** `node-daemon`, `compute-plane`, `latency-engine`, `control-plane`, and `knowledge-plane` are distributed under [`LICENSE-AGPL`](LICENSE-AGPL) and [`COMMERCIAL.md`](COMMERCIAL.md).
- **Permissive Packages (`Apache-2.0`):** `crates/protocol`, `crates/harmony-node`, `sdks/typescript`, `sdks/python`, `sdks/mcp-server`, `sdks/test-vectors`, and `examples/*` are licensed under `Apache-2.0` ([`sdks/LICENSE-APACHE`](sdks/LICENSE-APACHE)). Apache-2.0 crates **must never** introduce AGPL-3.0 dependencies.
- **CLA Acceptance:** Opening a Pull Request and passing the CLA check confirms acceptance of [`CLA.md`](CLA.md).

---

## 2. Crate Architecture & Boundary Rules

The Rust workspace enforces a strict acyclic plane architecture (`crates/*/Cargo.toml`):

- `crates/protocol`: Zero internal workspace dependencies (wire types, ASWT framing, TurboQuant codecs, Ed25519 receipts).
- `crates/control-plane`, `crates/knowledge-plane`, `crates/compute-plane`, `crates/latency-engine`: Depend **only** on `protocol`.
- `crates/harmony-node`: Depends **only** on `protocol`, `control-plane`, and `knowledge-plane` (never `compute-plane`, `latency-engine`, or `node-daemon`).
- `crates/node-daemon`: The sole crate wiring all 5 core planes, CLI, HTTP gateway, and embedded Web UI.

---

## 3. Engineering & TDD Standards

- **Strict Test Separation:** Keep **zero** inline `#[cfg(test)] mod tests { ... }` blocks inside production `src/` files. Place unit tests in `src/<module>_tests.rs` (`#[cfg(test)] #[path = "<module>_tests.rs"] mod tests;`) or `src/<module>/tests.rs`, and integration tests in `crates/<crate>/tests/`.
- **Red → Green → Refactor:** Write a failing test before implementing behavior or fixing a bug.
- **Panic Hygiene:** Zero `.unwrap()` or `.expect()` calls on production or untrusted input paths; propagate errors with `anyhow` / typed crate errors.
- **Async vs. Blocking:** Network/QUIC/HTTP I/O runs on `tokio`; CPU-bound inference, quantization, tokenization, PDF parsing, and Starlark evaluation run via `tokio::task::spawn_blocking`.
- **Module Hygiene & Docs:** Keep single-responsibility modules concise (`< 800` lines target), start every `.rs` file with `//!` module docs, and document `pub` items with `///`.
- **Web UI Bundles:** If you edit `crates/node-daemon/web/src/`, rebuild the embedded `dist/{chat,dashboard}.js` bundles with `pnpm --dir crates/node-daemon/web run build` and verify `pnpm --dir crates/node-daemon/web test`.
- **Cross-Language Parity:** Keep gateway endpoints, `/metrics`, `@harmony-sovereign/sdk`, `harmony-sovereign` (Python), `@harmony-sovereign/mcp-server`, and `sdks/test-vectors/work_receipt_vectors.json` aligned.

---

## 4. Pre-PR Verification Checklist

Run the following checks before opening a Pull Request:

```bash
# Formatting, lints & full Rust workspace tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Web UI typecheck, build & tests
pnpm --dir crates/node-daemon/web run typecheck
pnpm --dir crates/node-daemon/web run build
pnpm --dir crates/node-daemon/web test

# TypeScript SDK & MCP server
pnpm --dir sdks/typescript typecheck && pnpm --dir sdks/typescript build && pnpm --dir sdks/typescript test
pnpm --dir sdks/mcp-server typecheck && pnpm --dir sdks/mcp-server build && pnpm --dir sdks/mcp-server test
pnpm audit --prod

# Python SDK
uv run --directory sdks/python --extra dev ruff check src tests
uv run --directory sdks/python --extra dev mypy --strict src tests
uv run --directory sdks/python --extra dev pytest

# Docker Compose & Kubernetes manifest checks
docker compose config --quiet
docker compose -f docker-compose.yml -f deploy/compose/docker-compose.gpu.yml config --quiet
```
