# R6.1 Final Report

## 1. Executive summary

R6.1 audited R6 against the pinned native source and new multi-prompt,
multi-sequence and hybrid-placement experiments. R6's architecture and
allocation foundation was largely sound, but several safety and generality
claims were too narrow:

- BF16 was incorrectly treated as reference-class.
- Q8_0/BF16 exactness was prompt-specific, not universal.
- Quality evidence lacked device, batch, flash, sequence-mode and generation
  scope.
- Multi-prompt determinism was computed incorrectly.
- Unified KV storage was not exposed or modelled.
- Hybrid KV was fully charged to VRAM.
- Multi-sequence execution was unvalidated.
- Context budgets were KV-only.

R6.1 fixes these issues, expands tests and documentation, and adds real
multi-sequence and hybrid-placement evidence. The implementation is more
conservative: reduced-precision formats are blocked unless matching measured
evidence passes on the exact execution scope.

## 2. Initial repository state

| Repository | HEAD | Branch | Status |
|---|---|---|---|
| `forge` | `1ff9cda` | main | pre-existing uncommitted RAMforge subtree state |
| `RAMforge` | `0662c27` | main | clean |
| `forgeCORE` | `a58f8d7` | main | clean |
| native | `7fe450e` | — | 12 protected modifications |

Protected diff SHA-256:
`d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`.

## 3. Final repository state

| Repository | Final HEAD | Branch | Status |
|---|---|---|---|
| `forge` | `1ff9cda` | main | unchanged; pre-existing uncommitted RAMforge subtree state |
| `RAMforge` | `cff20d3` + documentation commit | main | R6.1 commits pushed |
| `forgeCORE` | `a58f8d7` | main | unchanged |
| native | `7fe450e` | — | unchanged; 12 protected modifications |

Native protected diff SHA-256 remains
`d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`.

## 4. Commits created

| Commit | Scope |
|---|---|
| `cff20d3` | Runtime and CLI hardening, unified storage, multi-sequence execution, tests |
| documentation commit | R6.1 dossier, raw results, R6/R4 corrections, handoff |

## 5. Defects discovered

The full prioritized register is in
[AUDIT_AND_DEFECTS.md](AUDIT_AND_DEFECTS.md). High-impact findings:

1. BF16 bypassed the quality gate.
2. Evidence scope was incomplete and backend class was too coarse.
3. Multi-prompt determinism produced false insufficient evidence.
4. Unified KV was unsupported.
5. Hybrid KV was mis-charged to VRAM.
6. MHA without `head_count_kv` was blocked.
7. Overflow/invalid-dimension paths were unguarded.
8. Quantized K was incorrectly described as requiring flash.
9. Similarity evidence could be accepted without explicit allowance.
10. One prompt could authorize a format.
11. Multi-sequence execution was not validated.
12. Metadata-poor models hard-failed inspection.

## 6. Corrections implemented

- `is_reduced_precision` for BF16 + quantized formats.
- Version-2 quality evidence with exact scope and legacy rejection.
- Grouped multi-prompt quality evaluation.
- `kv_unified` end-to-end through RAMforge and forgeCORE options.
- Unified and split allocation formulas with checked arithmetic.
- Hybrid KV split by layer share in memory estimates.
- MHA KV-head fallback.
- Side-aware format capability registry.
- Explicit `allow_similar` policy.
- Minimum two-prompt admission.
- Expected-substring scenario evidence.
- Prefix-reuse scope and advisory metrics.
- Real per-sequence and batched multi-sequence decode.
- CLI `kv sequences`.
- Full-memory context budget with objectives and `--kv-only`.
- Graceful unsupported architecture inspection.
- Allocation placement and buffer evidence.

## 7. Files created and modified

Runtime:

- `crates/ramforge-runtime/src/kv_intel/architecture.rs`
- `crates/ramforge-runtime/src/kv_intel/formats.rs`
- `crates/ramforge-runtime/src/kv_intel/registry.rs`
- `crates/ramforge-runtime/src/kv_intel/mod.rs`
- `crates/ramforge-runtime/src/context_config.rs`
- `crates/ramforge-runtime/src/forgecore.rs`
- `crates/ramforge-runtime/src/inference_service.rs`
- `crates/ramforge-runtime/src/runtime_plan.rs`
- `crates/ramforge-runtime/src/execution_intel/config.rs`
- `crates/ramforge-runtime/src/memory_intel/estimate.rs`
- `crates/ramforge-runtime/src/model_requirements.rs`
- `crates/ramforge-runtime/src/intelligence/quality.rs`
- `crates/ramforge-runtime/src/intelligence/mod.rs`
- `crates/ramforge-runtime/src/lib.rs`
- runtime unit and integration tests.

CLI:

- `crates/ramforge-cli/src/main.rs`
- `crates/ramforge-cli/tests/kv_sequences_real.rs`

Documentation:

- `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/`
- `docs/handoff/`
- correction notices in R6 and R4 dossiers.

## 8. Architecture and allocation improvements

- Added split/unified sequence storage and exact padding.
- Validated Qwen2.5-1.5B, Qwen2.5-7B, SmolLM2 and DeepSeek-Coder-V2-Lite MLA.
- Added synthetic MHA coverage and metadata-poor unsupported results.
- Added checked overflow and invalid-dimension rejection.
- Validated mixed K/V and quantized K without flash.
- Corrected hybrid KV placement accounting.

## 9. Format and backend findings

- F16/BF16 CUDA allocation exact.
- CUDA quantized allocation 0.54–0.68% above formula.
- CPU all eight formats exact.
- Quantized V requires flash; quantized K does not.
- MLA requires matching K/V.
- Native support is not quality safety: CUDA Q8_0 and CPU BF16/Q8_0 regressed on
  multi-prompt suites.

## 10. Expanded quality results

- CPU four-prompt BF16: regression, 2/8 exact.
- CPU four-prompt Q8_0: regression, 2/8 exact.
- Retrieval: BF16/Q8_0 answered 2/2 expected but diverged in continuation;
  Q4_0 answered 0/2.
- CUDA Q8_0: regression, 2/4 exact.
- Explicitly allowed similarity evidence can pass the gate; default does not.

## 11. Multi-sequence findings

- Native batched prefill/decode works.
- Batched, sequential and reversed-order outputs matched.
- Split and unified KV both isolate sequences.
- CPU 4-sequence generation was about 3× faster batched in repeated bounded
  probes.
- CUDA 2-sequence generation was faster batched (about 1.4×).
- No production scheduler or EOS policy is claimed.

## 12. Prefix reuse findings

- 92-token prompt: 91 reused, TTFT 386.8 ms → 25.3 ms.
- Short prompts reuse 4/5 tokens.
- Scope and compatibility fields added.
- No persistent cross-session cache or eviction policy.

## 13. Hybrid placement findings

- Full offload: all KV on device.
- No offload: all KV on host.
- 10/99 layers: 4.98 MB host / 2.36 MB device, total unchanged.
- This is static creation-time placement, not dynamic movement.

## 14. Context-budget improvements

- Full weights+KV+compute+overhead by default.
- `--kv-only` for cache analysis.
- Objectives: max-context, max-sequences, min-memory, balanced.
- Unified mode and min-context filtering.
- Checked binary search with padding and sequence rounding.

## 15. R5 lifecycle audit

- Plan, apply and promotion gates re-checked.
- Legacy R6 evidence rejected.
- Apply refusal tested.
- Passing similarity evidence admitted only with explicit policy.
- R5 authorization/preflight/reconciliation semantics preserved.
- Failed runs do not write performance evidence.

## 16. Persistence and migration

- Store schema 4 remains.
- New fields are serde-defaulted.
- Representative R6 JSON deserializes and validates.
- Legacy evidence never authorizes.
- Bounds and failure checks retained.

## 17. Benchmark methodology

Local models only, bounded runs, explicit contexts/formats, CPU and CUDA,
median harness values, raw selected JSON committed. Large models inspected but
not loaded. No downloads.

## 18. Results summary

- Allocation: exact across three architectures, two backends, eight formats,
  split/unified, sequences 1–8, mixed K/V.
- Quality: conservative gate blocks all reduced-precision candidates in the
  expanded suites.
- Multi-sequence: correct isolation and significant batched generation speedup
  in bounded probes.
- Prefix reuse: large TTFT reduction on repeated long prompt.
- Hybrid: measured host/device split.

## 19. Tests

```text
906 passed; 0 failed; 52 ignored
```

The new real multi-sequence test passes when run explicitly with a local model.

## 20. Before/after

| Area | R6 | R6.1 |
|---|---|---|
| BF16 | reference-class | reduced precision, gated |
| Quality scope | coarse | exact device/batch/flash/generation |
| Multi-prompt | broken determinism | grouped evaluation |
| Unified KV | unmodelled | exposed and measured |
| Hybrid KV | all device if offload | proportional split |
| MHA missing KV heads | blocked | fallback |
| Multi-sequence | unvalidated | real batched/sequential probe |
| Budget | KV-only | full memory + objectives |
| Legacy evidence | accepted | readable, non-authorizing |

## 21. Measured benefits

- Multi-sequence batched generation: about 3× on CPU, ~1.4× on CUDA in bounded
  probes.
- Prefix reuse: 361.5 ms TTFT saved on the 92-token repeated prompt.
- Unified KV: avoids extra cells at non-divisible sequence counts.
- Hybrid accounting: removes a systematic VRAM overestimate.

## 22. Regressions and failed experiments

- Q8_0/BF16 multi-prompt quality regressions; gate blocks them.
- CUDA batched prefill was slower than sequential in one run.
- `lfm3` is not supported by the pinned native runtime.
- Metadata-poor models remain analytically unsupported.
- One-prompt Q8 evidence no longer authorizes anything.
- No Vulkan experiments.

## 23. Remaining limitations

See [LIMITATIONS.md](LIMITATIONS.md). Main: small prompt suite, no production
multi-sequence scheduler, no persistent prefix cache, no dynamic KV movement,
no Vulkan, no SWA model validation, GPU budget checks one tier.

## 24. Documentation paths

- `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/`
- `docs/handoff/KV_INTELLIGENCE_HARDENING_2026-12-06.md`
- updated R6 and R4 correction notices.

## 25. Recommended next campaign

1. Task-oriented, longer-output quality suites and model-family coverage.
2. Production-safe multi-sequence scheduling with EOS and sampling.
3. Vulkan and multi-GPU KV placement validation.
4. SWA/hybrid/MLA architecture coverage with locally supported models.
5. Persistent prefix retention with a real eviction/restore policy.
6. Both host and VRAM budget constraints and native preflight cross-checks.
