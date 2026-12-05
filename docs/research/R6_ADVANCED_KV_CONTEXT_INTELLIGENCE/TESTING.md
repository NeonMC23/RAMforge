# Testing

## Automated suite

Command:

```bash
export FORGE_LLAMA_DIR=/var/tmp/forge-native
export LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin
cargo test --workspace
```

Result:

```text
893 passed; 0 failed; 51 ignored
```

The 51 ignored tests are the pre-existing manual/native/performance tests that
require explicit model or hardware fixtures. R6 did not add or remove ignored
tests.

## New unit tests

`kv_intel::architecture`:

- GQA classification.
- MQA classification.
- Qwen-sized estimate matches measured native bytes (7,340,032 F16,
  3,899,392 Q8_0, 2,064,384 Q4_0).
- 256-token padding and sequence-partition table.
- Budget search respects padding and cap.
- Zero sequences rejected.
- Q8_0 is smaller than F16.

`kv_intel::formats`:

- Matrix contains all eight formats.
- Quantized formats require flash attention.
- Block width must divide head dimensions.
- MLA-like notes are surfaced.

`kv_intel::registry`:

- Empty registry validates.
- Quantized gate requires matching model/hardware/format/context/backend
  evidence.
- Regression blocks the gate.
- Evidence round-trips through JSON.
- Merge preserves distinct evidence.

`ramforge-runtime/tests/kv_intel.rs` adds five integration-level tests for the
same public API without requiring a native model.

`context_config`:

- Parses `f32`, `f16`, `bf16`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`.
- Rejects unknown formats.
- Qwen 7B per-token slopes match measured values.
- Quantized block padding is per head.

`memory_intel::estimate`:

- Full GPU and hybrid placement.
- **Sequences partition but do not multiply total KV** (corrected after R6
  native measurements).
- Estimate validation.

## Real CLI checks performed

CPU:

- `kv inspect` on Qwen2.5-1.5B, Qwen2.5-7B and DeepSeek-Coder-V2-Lite.
- `kv estimate` for all eight formats.
- `kv allocation` across formats, contexts 100–2048, sequences 1–3.
- `kv quality` for BF16, Q8_0, Q5_1, Q5_0, Q4_1, Q4_0, plus context 1024 and
  flash on/off checks.
- `kv budget` host-RAM and context caps.
- `kv reuse` with and without prefix reuse.
- `kv history` after persistence.
- `execution plan` with mixed KV candidates and stored evidence.
- `execution apply` with passing evidence, and refusal without evidence.

CUDA:

- `kv allocation` for F16, BF16, Q8_0, Q5_0 and Q4_0.
- `kv quality` for Q8_0 and Q5_0 with flash auto and on.
- `execution plan` with stored CUDA regression evidence; selected F16.

## Build checks

```bash
cargo check -p ramforge-runtime
cargo check -p ramforge-cli
cargo build -p ramforge-cli
```

Both CPU and CUDA CLI builds succeeded. The CUDA build used the existing
`~/.cache/ramforge-native/cuda` tree and the local CUDA toolchain; no downloads
were performed.

## What is not covered by automated tests

Native allocation and quality require real model files and native libraries,
so they are documented as measured CLI experiments rather than CI tests. CI
covers the analytical model, registry gates, serialization and CLI compilation.
