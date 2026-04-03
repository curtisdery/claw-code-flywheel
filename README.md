# Claw Code Flywheel

Three interconnected features for AI coding agents, built on [claw-code-parity](https://github.com/ultraworkers/claw-code-parity).

## The Flywheel

```
Plugins bring new capabilities
  -> More capabilities means more tool calls
    -> Smart routing keeps costs manageable
      -> More sessions generate more indexed context
        -> Better retrieval makes every session smarter
          -> Users adopt more plugins
            -> Cycle repeats
```

### 1. Smart Model Router

Routes API requests to different models based on complexity and cost budget.

- Classifies requests as Simple / Default / Complex using tool count, message history, and custom rules
- Routes to cheap models (Haiku) for relays, powerful models (Opus) for complex reasoning
- Tracks per-model cost and auto-downgrades at 80% of budget ceiling
- Config-driven via `settings.json`

```json
{ "router": { "default": "sonnet", "simple": "haiku", "complex": "opus", "costCeilingCents": 500 } }
```

### 2. WASM Plugin Sandbox

Runs third-party plugins in a WebAssembly sandbox with capability-based permissions.

- `wasmtime` runtime with fuel-based execution limits (prevents infinite loops)
- Capability model: `FsRead`, `FsWrite`, `NetHttp`, `NetHttps`, `EnvRead`
- Real host functions: `host_fs_read`, `host_get_input`, `host_set_output`, `host_log`, `host_has_capability`
- Marketplace client with search, download, and SHA-256 checksum verification
- Backward-compatible: existing subprocess plugins work unchanged

### 3. Session Intelligence

Cross-session memory via local vector search. The tool gets smarter the more you use it.

- Indexes completed sessions as user-assistant exchange pairs
- Retrieves relevant past context at conversation start via cosine similarity
- Everything stays on-device (no data leaves your machine)
- Pluggable embedding backend: hash-based default, `fastembed` (AllMiniLML6V2) via feature flag

```json
{ "intelligence": { "enabled": true, "maxRetrievedContexts": 3, "relevanceThresholdPct": 30 } }
```

## Observability

- `/router` - Shows active models, per-model usage, cumulative cost
- `/intelligence` - Shows index size, directory, relevance threshold
- Model indicator: dim `[claude-sonnet-4-...]` prefix on each response when router is active

## Building

```bash
cd rust

# Standard build
cargo build --release

# With WASM plugin support
cargo build --release -p plugins --features plugins/wasm

# With semantic embeddings
cargo build --release -p intelligence --features intelligence/semantic
```

## Testing

```bash
# Full test suite (599 tests)
cargo test --workspace

# WASM plugin tests (echo plugin, capability gating, fuel exhaustion)
cargo test -p plugins --features wasm

# Intelligence tests (embeddings, vector index, retrieval)
cargo test -p intelligence

# Router tests (classification, budget, fallback)
cargo test -p runtime -- router
```

## Architecture

```
rust/crates/
  runtime/src/
    router.rs         -- ModelRouter, ComplexityTier, classify_request
    config.rs         -- RouterConfig, IntelligenceConfig
    conversation.rs   -- with_intelligence_context(), ModelSelected event
    usage.rs          -- per-model tracking, cumulative_cost_usd()
  plugins/src/
    wasm_runtime.rs   -- WasmPluginInstance, host functions, fuel limits
    marketplace.rs    -- MarketplaceClient, search/download/verify
    lib.rs            -- PluginKind::Wasm, WasmCapability, PluginRuntime
  intelligence/src/
    embeddings.rs     -- EmbeddingModel trait, SimpleHashEmbedding, FastEmbedModel
    index.rs          -- VectorIndex, cosine similarity, JSON persistence
    retriever.rs      -- SessionRetriever, chunking, relevance filtering
  commands/src/
    lib.rs            -- /router, /intelligence slash commands
  rusty-claude-cli/src/
    main.rs           -- CliApiClient, router wiring, intelligence wiring
```

## Attribution

Based on [claw-code-parity](https://github.com/ultraworkers/claw-code-parity) by ultraworkers (MIT License). The flywheel features (router, WASM sandbox, intelligence, marketplace, slash commands) are original additions.

## License

MIT
