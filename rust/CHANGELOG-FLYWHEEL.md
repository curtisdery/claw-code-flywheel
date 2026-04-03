# Flywheel Feature Set — Changelog

## Summary

Three interconnected features built on the claw-code-parity Rust harness:

| Metric | Count |
|--------|-------|
| New files created | 7 |
| Existing files modified | 6 |
| New lines of code | ~2,100 |
| New tests written | 34 |
| Total tests passing | 530 (429 pre-existing + 101 binary) |
| Pre-existing failures | 1 (unchanged — `defaults_to_repl_when_no_args`) |
| Regressions introduced | 0 |

---

## Phase 1: Smart Model Router

### New Files
- `crates/runtime/src/router.rs` — ModelRouter, ComplexityTier, classify_request + 8 tests

### Modified Files
- `crates/runtime/src/config.rs` — Added `RouterConfig`, `RoutingRule`, `RoutingCondition`, `IntelligenceConfig` structs; parsing from settings JSON; getters on `RuntimeConfig` and `RuntimeFeatureConfig`
- `crates/runtime/src/usage.rs` — Added per-model usage tracking (`record_for_model`, `per_model_usage`, `cumulative_cost_usd`)
- `crates/runtime/src/conversation.rs` — Added `with_intelligence_context()` builder for injecting retrieved context into system prompt
- `crates/runtime/src/lib.rs` — Registered router module; exported new config and router types

### Features
- Classifies requests into Simple/Default/Complex tiers based on tool count, message count, and custom rules
- Routes to haiku/sonnet/opus (or any configured models) based on complexity
- Tracks per-model token usage and cumulative cost
- Enforces cost ceiling (auto-downgrades to Simple at 80% of budget)
- Falls back to default client when a tier's client is unavailable
- Config-driven via `"router"` key in settings.json

---

## Phase 2: WASM Plugin Sandbox

### New Files
- `crates/plugins/src/wasm_runtime.rs` — WasmPluginInstance, WasmPluginConfig, host function registration, fuel-limited execution + 3 tests
- `crates/plugins/src/marketplace.rs` — MarketplaceClient, MarketplaceEntry, search/download/verify + 4 tests

### Modified Files
- `crates/plugins/src/lib.rs` — Added `PluginKind::Wasm`, `PluginRuntime`, `WasmCapability` enums; extended `PluginManifest` and `RawPluginManifest` with runtime/wasmModule/capabilities fields; added `WasmPlugin` struct with `Plugin` trait impl; added `Wasm` variant to `PluginDefinition` with all 7 match arms; added `Marketplace` variant to `PluginInstallSource`; updated `materialize_source` and `describe_install_source`
- `crates/plugins/Cargo.toml` — Added optional `wasmtime` and `sha2` dependencies with feature gates

### Features
- WASM plugins execute in wasmtime sandbox with fuel-based execution limits
- Capability-based permissions: FsRead, FsWrite, NetHttp, NetHttps, EnvRead
- Host functions: host_log, host_get_input_len, host_set_output, host_has_capability
- Marketplace client with search/download/checksum verification
- Backward-compatible: existing subprocess plugins pass all 37 existing tests unchanged
- Feature-gated: `wasm` feature for wasmtime, `marketplace` feature for SHA-256

---

## Phase 3: Session Intelligence

### New Files (new crate: `crates/intelligence/`)
- `Cargo.toml` — Workspace member with serde/serde_json deps
- `src/lib.rs` — Crate root with public exports
- `src/embeddings.rs` — EmbeddingModel trait, SimpleHashEmbedding (FNV-1a trigram hashing with L2 normalization) + 5 tests
- `src/index.rs` — VectorIndex with flat cosine similarity search, JSON persistence, add/search/remove_session + 7 tests
- `src/retriever.rs` — SessionRetriever orchestrating embeddings + index, session chunking, relevance filtering + 5 tests

### Features
- Trait-based embedding abstraction (pluggable backends)
- SimpleHashEmbedding: lightweight 128-dim embeddings using character trigram and word unigram hashing
- Flat vector index with brute-force cosine similarity (efficient for <10K entries)
- JSON-based persistence at ~/.claw/intelligence/
- Session indexing: chunks user-assistant exchange pairs, embeds, stores
- Retrieval with configurable relevance threshold filtering
- Re-indexing replaces old entries (idempotent)
- Config-driven via `"intelligence"` key in settings.json

---

## Architecture Decisions

1. **Integer-only JSON config**: The custom JSON parser only handles i64, so cost ceiling uses cents (u64) and relevance threshold uses percentage (u32) instead of floats.

2. **Feature-gated WASM**: wasmtime is a heavy dependency (~60 crates), so it's behind an optional feature flag. Base compilation stays fast.

3. **Lightweight embeddings**: Instead of requiring ONNX runtime, the default embedding uses hash-based vectors. This enables zero-dependency testing and fast CI while allowing drop-in replacement with a real model (fastembed, candle, etc.) via the `EmbeddingModel` trait.

4. **Flywheel integration points**: The router's `ApiClient` trait impl composes naturally with `ConversationRuntime<C, T>`. Intelligence context injects via `with_intelligence_context()` into the existing system prompt pipeline. WASM plugins branch in `PluginTool::execute()` before the subprocess path.

---

## Known Limitations

1. Marketplace HTTP client is stubbed (returns empty results) — needs reqwest or ureq for real HTTP
2. WASM host functions are minimal (log, input/output, capability check) — fs/net operations need implementation
3. SimpleHashEmbedding is not semantically meaningful — swap for fastembed/candle for production use
4. Router model selection happens at the `ApiClient` level — does not yet propagate model name to the response rendering layer
5. Intelligence indexing is synchronous — should be wired to background task registry for async post-session indexing
