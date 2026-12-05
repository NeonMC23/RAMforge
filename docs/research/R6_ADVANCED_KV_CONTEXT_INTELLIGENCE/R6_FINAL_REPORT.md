# R6 Final Report

> **R6.1 correction (2026-12-06).** R6's exact BF16/Q8_0 quality claims were
> prompt-specific. R6.1 multi-prompt validation found regressions, corrected
> hybrid KV accounting and added unified/multi-sequence support. Treat this
> report as the historical R6 baseline and use the R6.1 dossier for current
> safety semantics.

## Scope delivered

R6 adds an integrated KV cache and context intelligence subsystem to RAMforge:

1. Architecture-derived KV dimensions and estimates for MHA/GQA/MQA/MLA-like
   models.
2. A capability registry for eight KV dtypes with native restriction checks.
3. Native allocation validation against analytical estimates.
4. 256-token padding and sequence-partition modelling.
5. Context/sequence budget search for host RAM or VRAM.
6. Measured prefix-reuse evidence.
7. Persistent KV allocation, quality and reuse evidence in the existing R5
   store.
8. Quality-gated plan selection, apply authorization and promotion.
9. Documentation, tests and real CPU/CUDA experiments.

No second execution framework, persistence store or planner was introduced.

## Architectural decisions

- R5 `ExecutableConfiguration`, preflight, authorization, reconciliation and
  promotion remain the only execution lifecycle.
- Quantized KV is admitted only with measured passing evidence scoped to model,
  hardware, context and backend class.
- The native runtime remains authoritative. Forwarded options are not treated
  as verified effective dtypes.
- Unobservable values stay unobserved. Native context bytes are labelled as
  buffer allocations, not peaks.
- Estimates are analytical and labelled. Short greedy token comparisons are
  evidence of output stability, not semantic correctness.
- No dynamic KV/weight/layer/expert movement is claimed.

## Measured findings

- The analytical KV model matched native CPU allocations exactly across:
  - Qwen2.5-1.5B GQA, all eight formats;
  - Qwen2.5-7B GQA, F16/Q8_0;
  - DeepSeek-Coder-V2-Lite MLA, F16/Q8_0;
  - contexts 100–2048;
  - sequences 1–3;
  - mixed K/V pairs.
- Native 256-token padding and sequence partitioning are now modelled. A
  requested context of 300 with 3 sequences allocates 768 cells, and the model
  predicts the measured bytes exactly.
- R4’s earlier assumption that `sequences` multiplies total KV bytes was wrong
  for the pinned runtime. The measured total is a partitioned cell budget, not
  `sequences * context`. The R5 plan estimate was corrected.
- CUDA F16/BF16 matched exactly. CUDA quantized buffers were 0.54–0.68% larger
  than the estimate, consistent with backend padding.
- CPU BF16 and Q8_0 were exact against F16 on the primary model. Q5_1, Q5_0,
  Q4_1 and Q4_0 regressed.
- CUDA Q8_0 regressed on the same model and prompt despite passing on CPU.
  This blocks CUDA Q8_0 promotion on this hardware/context until different
  evidence is measured.
- Prefix reuse cut TTFT from 136.35 ms to 27.83 ms on a 25-token repeated prompt,
  with 24 tokens reused.

## Negative results

- No consistent throughput gain from quantized KV at context 256 or 2048 on
  this CPU. Q8_0 roughly halved KV memory at 2048 with <2% decode change.
- Q4_0 saved about 72% of KV memory at 2048 but failed quality.
- CUDA Q8_0 failed the short-output quality gate.
- Mixed quantized K/V is natively accepted but not admitted by the R6 gate
  because no per-side quality model exists.
- No Vulkan experiments were run.
- Long-context quality was tested only at 1024 tokens on CPU.

## Integration and migration

- `PerformanceProfileStore` keeps schema 4 and gains a `#[serde(default)] kv`
  field. R2–R5 stores load unchanged with an empty KV registry.
- `KvRegistry` has its own schema 1 and bounded collections.
- `KvRegistry::merge` is wired into the onboarding store merge.
- `KvCacheType` gained `bf16`, `q5_1`, `q5_0` and `q4_1`; native mapping covers
  all eight formats.
- The CLI gained `kv inspect/estimate/allocation/quality/budget/reuse/history`
  and `execution plan --kv-types/--sequences`.

## Files changed

Runtime:

- `crates/ramforge-runtime/src/kv_intel/mod.rs`
- `crates/ramforge-runtime/src/kv_intel/architecture.rs`
- `crates/ramforge-runtime/src/kv_intel/formats.rs`
- `crates/ramforge-runtime/src/kv_intel/registry.rs`
- `crates/ramforge-runtime/src/lib.rs`
- `crates/ramforge-runtime/src/profiling.rs`
- `crates/ramforge-runtime/src/onboarding/registry.rs`
- `crates/ramforge-runtime/src/context_config.rs`
- `crates/ramforge-runtime/src/forgecore.rs`
- `crates/ramforge-runtime/src/memory_intel/estimate.rs`
- `crates/ramforge-runtime/tests/kv_intel.rs`

CLI:

- `crates/ramforge-cli/src/main.rs`

Documentation:

- `docs/research/R6_ADVANCED_KV_CONTEXT_INTELLIGENCE/`
- `docs/handoff/ADVANCED_KV_CONTEXT_2026-12-06.md`
- `docs/research/R4_UNIFIED_MEMORY_RESIDENCY/ESTIMATION_AND_KV.md`
  (R6 correction note for sequence partitioning)

## Verification

```text
cargo test --workspace
893 passed; 0 failed; 51 ignored
```

CPU and CUDA CLI builds succeeded. Real bounded benchmarks were run on local
models only. Native pin and the 12 protected native files were unchanged; the
protected diff SHA-256 remained
`d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`.

## Recommended next steps

1. Expand quality evidence to task-oriented prompts, longer outputs and more
   contexts before treating any quantized KV format as generally safe.
2. Add backend-specific kernel validation for CUDA and Vulkan; do not infer
   from dtype support.
3. Model sliding-window/hybrid cache overhead explicitly if those architectures
   are targeted.
4. Add per-side mixed K/V quality comparisons before admitting mixed quantized
   configurations.
5. Keep the conservative gate: missing evidence should continue to block
   promotion rather than defaulting to the smallest allocator.
