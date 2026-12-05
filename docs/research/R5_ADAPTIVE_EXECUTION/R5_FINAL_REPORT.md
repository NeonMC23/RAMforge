# R5 Final Report — Adaptive Execution and Plan Application

## 1. Executive summary

R5 closes the operational loop:

**plan → preflight → authorize → apply → load → execute → reconcile → compare → quality → promote/reject.**

It adds a versioned executable configuration, plan compiler, preflight checks,
authorization lifecycle, real integration with model load/context/generation,
requested-versus-effective reconciliation, prediction comparison, bounded
fallback, quality safeguards and persistent execution sessions.

Real CPU and CUDA adaptive executions completed, with prediction errors below 3%
for throughput/TTFT in warm runs, conservative memory estimates (~10%), quality
checks, and correct rejection of cold, quality-failed or unauthorized runs.

## 2. Initial and final repository states

Initial:

| Repo | HEAD | State |
|---|---|---|
| Root forge | `1ff9cda` | RAMforge subtree changes intentionally uncommitted |
| RAMforge | `cb594d9` | clean |
| forgeCORE | `a58f8d7` | clean |
| Native | `7fe450e…` | 12 protected modified files unchanged |

Final hashes/push status are in the delivery response. Only RAMforge was
committed/pushed. Root/forgeCORE/native untouched.

## 3. Commit hashes and push verification

- `1dffcbe` — adaptive execution implementation, tests, CLI and handoff;
- this R5 dossier — committed separately;
- final pushed HEAD is reported in the delivery response.

## 4. Architecture audit and decisions

- `RuntimePlan::resolve_with_context` is the concrete configuration boundary.
- `run_benchmark` is the real load/context/generation path.
- forgeCORE exposes effective context/batch/ubatch/threads/GPU layers, but not
  KV dtype/load mode/repack/offload/flash values.
- R2 predictor is reused for performance.
- R4 estimates/capabilities are reused for memory and unsupported operations.
- R3.1 quality evaluator is reused for promotion checks.
- No dynamic weight/KV/expert movement is introduced.

## 5. Executable configuration schema

Fields: backend, device, threads, batch threads, GPU layers, context, batch,
microbatch, sequences, KV K/V, load mode, repack, KQV/op offload, flash
attention, output budget. Each field records requested/effective, capability,
phase, verifiability, status, source and note.

Identity is deterministic over execution-relevant dimensions and model/hardware/
runtime identity.

## 6. Plan compilation

Candidates: CPU, requested GPU layers, half placement, full placement. Each gets
an R4 memory estimate and R2 predictions. Constraints filter candidates.
Objective scoring selects; if no candidate passes constraints, planning refuses.
If no measured prediction exists, the plan states it is memory/feasibility based
and recommends calibration.

## 7. Preflight and authorization

Checks: identity, architecture support, context/batch ordering, model max context,
GPU availability, VRAM+headroom, host RAM+headroom, threads, pressure, quality.

Strict policy refuses warnings/unknowns; confirmation policy allows warnings but
requires `--confirm`; best-effort requires explicit confirmation and explicit
fallback permission.

A plan without `--confirm` transitions to Rejected and is persisted without
execution.

## 8. Application lifecycle

States: Draft → Compiled → PreflightPassed/Failed → AwaitingConfirmation →
Applying → Applied → LoadStarted → LoadSucceeded → ExecutionStarted →
ExecutionCompleted / Rejected / Failed / Cancelled.

Every transition records from/to/time/reason. Planned, approved, applied, loaded,
observed and validated remain distinct.

## 9. Real execution integration

`execution apply` builds a `RuntimePlan`, calls `run_benchmark`, captures real
model/context/generation measurement and native memory observation, reconciles,
compares predictions, checks quality, and persists the session. CPU and CUDA
executions completed.

## 10. Runtime reconciliation examples

CPU and CUDA warm runs matched exactly for device, GPU layers, context, batch,
microbatch, threads, threads_batch and sequence max. KV dtype, load mode, repack,
offload and flash attention are unverifiable because the pinned runtime exposes no
effective values. Overall reconciliation: `Partial`, documented.

## 11. Prediction-versus-observation

CPU warm: prefill 40 bps, decode 89 bps, TTFT 54 bps, peak RAM 1,007 bps; all
inside intervals.

CUDA warm: prefill 195 bps, decode 161 bps, TTFT 259 bps, peak RAM 1,006 bps,
peak VRAM 1,064 bps; all inside intervals.

Cold CUDA: prefill ~3×, TTFT ~3.7× error; comparability rule now rejects
promotion.

## 12. Closed-loop evidence behavior

Promotion requires valid config/report, non-rejected reconciliation, measured
tokens, warmup and required quality. Promoted records enter the existing R2 store.
Rejected sessions remain diagnostic history. Observed: CPU/CUDA warm promoted;
quality-failed and cold runs rejected; record counts unchanged for rejected runs.

## 13. Quality and fallback safeguards

Quality expected `Berlin` while model answered Paris → quality failed → promotion
rejected. Fallback from a CUDA-full plan in a CPU-only process selected the CPU
alternative, recomputed CPU predictions, persisted the fallback reason, executed
and promoted valid evidence. Fallback is capped at two alternatives and never
changes context/output/KV/quality silently.

## 14. CLI workflows

```sh
ramforge execution plan MODEL --objective balanced --max-tokens 16
ramforge execution apply PLAN_ID --confirm --policy confirm \
  --prompt "The capital of France is" --max-tokens 16 \
  --runs 2 --warmup 1 --quality-expected Paris
ramforge execution inspect SESSION_ID
ramforge execution history
ramforge execution compare A B
```

Output includes preflight checks, observation, reconciliation fields, prediction
errors/intervals and promotion decision.

## 15. Persistence and migration

`PerformanceProfileStore.execution` stores plans and sessions with bounds. Older
R2/R3/R3.1/R4 stores load with an empty execution domain. Benchmark schema 23 adds
optional memory observation. Atomic store save remains.

## 16. Test counts

**876 passed, 0 failed, 51 ignored**. No existing test removed or weakened.

## 17. Real hardware benchmarks

CPU Qwen2.5-1.5B: load 1.091 s, TTFT 46.20 ms, decode 34.01 tok/s, PSS 2.01 GB,
promoted.

CUDA full: load 953.5 ms, TTFT 10.79 ms, decode 124.75 tok/s, PSS 689 MB,
VRAM ~1.905 GB, promoted.

Fallback CPU from CUDA plan: decode 32.27 tok/s, promoted after recomputation.

## 18. Prediction accuracy and confidence

Warm empirical predictions were accurate within ~1–3% for throughput/TTFT and
~10% for peak memory on this machine/model. This is a small sample; no universal
accuracy claim.

## 19. Orchestration overhead

Plan 0.148 s; history 0.007 s; CPU apply 2.9 s; CUDA apply 2.35 s. Apply time is
dominated by native load/generation.

## 20. Unsupported capabilities

Dynamic weight/layer movement, dynamic KV relocation, expert-granular movement,
semantic quality, guaranteed allocation from preflight.

## 21. Known limitations

- KV/load/repack/offload/flash effective values unobservable.
- Coarse load transitions.
- No multi-GPU/Vulkan/MoE adaptive run in this campaign.
- No real native load-failure test.
- Small sample, one machine.

## 22. Deferred work

Apply by restarting a running engine; richer native lifecycle callbacks;
automatic load-failure fallback; long-context/multi-GPU validation; continuous
pressure adaptation.

## 23. Documentation index

`docs/research/R5_ADAPTIVE_EXECUTION/`:

README, ARCHITECTURE, EXECUTION_CONFIGURATION, PLAN_COMPILATION,
PREFLIGHT_AND_CONSTRAINTS, APPLICATION_LIFECYCLE, RUNTIME_RECONCILIATION,
EXECUTION_OBSERVATION, PREDICTION_VS_OUTCOME, CLOSED_LOOP_LEARNING,
FALLBACK_AND_FAILURES, QUALITY_GUARANTEES, CLI, PERSISTENCE_AND_MIGRATION,
TESTING, REAL_BENCHMARKS, PERFORMANCE_OVERHEAD, LIMITATIONS, R5_FINAL_REPORT.

## 24. Exact final repository state

Final RAMforge HEAD and push status are in the delivery response. Root and
forgeCORE remain untouched; native pin and 12 protected modifications unchanged.
