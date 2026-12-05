# R6 Handoff — Advanced KV Cache and Context Intelligence

Date: 2026-12-06
Repository: RAMforge
Branch: `main`
Base: R5 `d253eb4be159a104abcbe1e4003f12279b4529ff`

## Status

R6 implementation, tests, real CPU/CUDA experiments and documentation are
complete in the working tree. The work is ready for review, commit and push to
RAMforge only.

No changes were made to:

- the root `forge` repository;
- forgeCORE;
- pinned `native/src`;
- drivers, firmware, kernel, boot or partitions.

Native pin remains `7fe450e19305b828c199d602c23a8337aaa1f03b`. The 12 protected
files are unchanged and the protected diff SHA-256 remains
`d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`.

## What was built

- `kv_intel::architecture`: GQA/MQA/MHA/MLA classification, K/V head
  dimensions, 256-token padding, sequence partitioning, budget search.
- `kv_intel::formats`: eight-format capability matrix and native restriction
  checks.
- `kv_intel::registry`: persistent architectures, allocations, quality and
  reuse evidence, with scoped gates.
- `PerformanceProfileStore.kv`: backward-compatible schema-4 extension.
- CLI: `kv inspect/estimate/allocation/quality/budget/reuse/history`.
- R5 integration: `execution plan --kv-types/--sequences`, quantized-KV gate at
  planning, apply authorization and promotion.
- R4 correction: sequences no longer multiply total KV bytes.
- R4 documentation correction for the sequence-partitioning finding.
- Tests: 12 new runtime unit tests and 5 integration tests. Full suite:
  `893 passed; 0 failed; 51 ignored`.

## Evidence summary

- CPU allocation estimates matched native context bytes exactly for Qwen2.5-1.5B
  (all formats), Qwen2.5-7B and DeepSeek-Coder-V2-Lite MLA, including padding
  and sequences.
- CUDA F16/BF16 matched exactly; quantized buffers were 0.54–0.68% larger.
- CPU BF16/Q8_0 passed exact quality; Q5_1/Q5_0/Q4_1/Q4_0 regressed.
- CUDA Q8_0/Q5_0 regressed on the primary model; CUDA plan selected F16.
- Prefix reuse: 24/25 tokens reused, TTFT 136.35 ms → 27.83 ms.
- Q8_0 halved KV memory at context 2048 with no consistent throughput gain.

## Important behavior changes

1. `KvCacheType` now includes `bf16`, `q5_1`, `q5_0`, `q4_1` in addition to
   `f32`, `f16`, `q8_0`, `q4_0`.
2. A quantized KV plan is refused at apply time unless matching passing quality
   evidence exists for model/hardware/context/backend.
3. Promotion is rejected for quantized KV when evidence is missing or
   regressed, even if R5 measurement checks pass.
4. `execution plan` defaults `sequence_max` to the requested `--sequences`
   value (default 1).
5. KV memory estimates now include native padding and do not multiply by
   sequence count.

## Store notes

- Store schema is still 4.
- `kv` is optional and defaults to empty for old stores.
- `KvRegistry` schema is 1.
- Quality evidence is intentionally scoped; do not widen it without new
  measurements.
- `kv history` prints recent allocations and quality comparisons.

## Commands

CPU:

```bash
export FORGE_LLAMA_DIR=/var/tmp/forge-native
export LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin
cargo test --workspace
```

CUDA build:

```bash
export CUDA_LIB=$HOME/.cache/ramforge-toolchain/root/opt/cuda/targets/x86_64-linux/lib
CARGO_TARGET_DIR=/tmp/opencode/r2-target-cuda \
FORGE_LLAMA_DIR=$HOME/.cache/ramforge-native/cuda \
FORGE_LLAMA_BUILD_DIR=build \
LD_LIBRARY_PATH=$HOME/.cache/ramforge-native/cuda/build/bin:$CUDA_LIB \
cargo build -p ramforge-cli
```

Example gated plan:

```bash
ramforge execution plan MODEL --context 256 --device cpu --max-tokens 16 \
  --kv-types f16,q8_0,q5_0,q4_0 --sequences 1 \
  --performance-profile STORE.json --json
```

## Known issues / limitations

- Quality evidence is short greedy output; not semantic correctness.
- CUDA Q8_0 regression is specific to this model/device/context; it blocks
  promotion there but is not generalized.
- Mixed quantized K/V is natively accepted but not gated/admitted by R6.
- Sliding-window/hybrid cache overhead is not explicitly modelled.
- Vulkan was not exercised.
- If no measured decode prediction exists, plan selection remains
  memory/feasibility based.

## Next steps

1. Commit R6 to RAMforge only, with the docs and tests.
2. Add task-oriented and longer-context quality scenarios before widening any
   quantized format admission.
3. Add backend-specific kernel evidence for CUDA/Vulkan.
4. Consider a per-side mixed K/V evidence model if mixed configurations matter.
