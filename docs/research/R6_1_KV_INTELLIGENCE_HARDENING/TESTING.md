# Testing

## Full suite

```bash
export FORGE_LLAMA_DIR=/var/tmp/forge-native
export LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin
cargo test --workspace
```

Latest R6.1 result:

```text
906 passed; 0 failed; 52 ignored
```

The ignored set includes the new real multi-sequence test. It is ignored by
default because it requires a local GGUF and native libraries.

## New or expanded automated tests

### Architecture and allocation

- split vs unified cell-budget formula;
- 256-token padding and sequence partitioning;
- unified sequence invariance;
- extreme-value overflow rejection;
- zero layers/heads/dimensions rejection;
- MHA fallback when `head_count_kv` is absent;
- GQA/MQA/MHA classification;
- Qwen-sized native-exact estimates;
- budget search with padding and cap;
- BF16 reduced-precision classification.

### Formats

- side-aware flash requirement;
- quantized V requires flash;
- quantized K does not require flash;
- block width divides head dimension;
- zero head dimension rejected;
- K/V-specific flash fields in the matrix.

### Quality

- exact/similar/regression/insufficient statuses;
- per-prompt grouped determinism;
- mixed exact/similar group aggregation;
- explicit allow-similar policy;
- legacy evidence readable but non-authorizing;
- incomplete version-2 evidence rejected;
- exact scope matching for backend, device, context, batch, flash, sequence
  mode and generation budget;
- expected-value fields recorded;
- first-divergence helper.

### Registry and persistence

- version-1 R6 allocation and quality JSON deserializes;
- legacy evidence validates but does not authorize;
- registry round-trip and merge;
- bounded collections;
- reuse fraction and saved-TTFT helpers;
- reuse compatibility scope.

### Multi-sequence

- `argmax` and prompt digest helpers;
- `SequenceProbeOutput` deterministic construction;
- real ignored CLI test:
  `crates/ramforge-cli/tests/kv_sequences_real.rs`.
  It runs 3 prompts with batched generation and asserts order/mode agreement.

Run the real test explicitly:

```bash
FORGE_TEST_MODEL=/path/to/model.gguf \
cargo test -p ramforge-cli --test kv_sequences_real -- --ignored
```

### Memory intelligence

- sequences partition but do not multiply total KV;
- hybrid KV split by layer share;
- existing placement and pressure tests.

## Real CLI validation performed

CPU:

- `kv inspect` on all local GGUFs, including unsupported results.
- `kv allocation` for all formats, contexts 100–2048, sequences 1–8,
  split/unified, mixed K/V, flash on/off.
- `kv quality` on four-prompt and retrieval suites, BF16/Q8_0/Q4_0.
- `kv budget` full-memory, KV-only, objectives, unified.
- `kv reuse` long and multi-prompt.
- `kv sequences` sequential and batched, split and unified.
- `execution plan` with gate acceptance/rejection and unified config.
- `execution apply` with f16, q8 passing evidence, and legacy v1 refusal.

CUDA:

- `kv allocation` full/hybrid, KQV on/off, F16/BF16/Q8_0/Q5_0/Q4_0.
- `kv quality` Q8_0 multi-prompt and flash on/auto.
- `kv sequences` batched generation.

## What remains manual

Native allocation, quality, multi-sequence and CUDA experiments require real
models and native libraries. They are documented as measured campaign results,
not CI-only tests. CI covers analytical formulas, gates, persistence,
serialization and CLI compilation.
