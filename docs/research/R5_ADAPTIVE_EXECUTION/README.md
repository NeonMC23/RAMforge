# R5 — Adaptive Execution and Plan Application

## Mission

R5 closes the loop:

**observe → predict → plan → validate → apply → execute → measure → evaluate → learn.**

It turns R2/R4 plans into concrete executable configurations, applies only what
the pinned runtime supports, reconciles requested versus effective settings,
compares predictions with measurements, protects quality, and promotes evidence
only when the measurement is trustworthy.

## What is implemented

- versioned `ExecutableConfiguration` with per-field capability and phase;
- deterministic configuration identity;
- compilation from model/hardware/memory/performance/quality evidence;
- preflight constraints with Passed/Failed/Warning/Unknown/Unsupported;
- explicit application lifecycle and authorization policies;
- real integration with `RuntimePlan`, model load, context creation and
  `run_benchmark`;
- requested/effective reconciliation from native readback;
- execution observation;
- prediction-versus-outcome comparison;
- evidence promotion/rejection;
- bounded best-effort fallback;
- quality checks integrated into promotion;
- persistent plans, sessions, transitions and comparisons;
- CLI `execution plan|apply|inspect|history|compare`.

## What is not claimed

- No dynamic weight, layer, KV or expert movement.
- No automatic unreviewed plan application.
- No quality claim unless a quality check actually ran.
- No semantic validation.
- No claim that estimates guarantee allocation.
- No claim of universal adaptivity from one machine.

## Navigation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Audit, boundaries, data flow |
| [EXECUTION_CONFIGURATION.md](EXECUTION_CONFIGURATION.md) | Schema and field capabilities |
| [PLAN_COMPILATION.md](PLAN_COMPILATION.md) | Candidate generation and selection |
| [PREFLIGHT_AND_CONSTRAINTS.md](PREFLIGHT_AND_CONSTRAINTS.md) | Checks and uncertainty |
| [APPLICATION_LIFECYCLE.md](APPLICATION_LIFECYCLE.md) | States and authorization |
| [RUNTIME_RECONCILIATION.md](RUNTIME_RECONCILIATION.md) | Requested vs effective |
| [EXECUTION_OBSERVATION.md](EXECUTION_OBSERVATION.md) | Measured execution data |
| [PREDICTION_VS_OUTCOME.md](PREDICTION_VS_OUTCOME.md) | Error and interval analysis |
| [CLOSED_LOOP_LEARNING.md](CLOSED_LOOP_LEARNING.md) | Evidence promotion policy |
| [FALLBACK_AND_FAILURES.md](FALLBACK_AND_FAILURES.md) | Bounded fallback |
| [QUALITY_GUARANTEES.md](QUALITY_GUARANTEES.md) | Promotion and quality safeguards |
| [CLI.md](CLI.md) | Commands |
| [PERSISTENCE_AND_MIGRATION.md](PERSISTENCE_AND_MIGRATION.md) | Store extension |
| [TESTING.md](TESTING.md) | Tests |
| [REAL_BENCHMARKS.md](REAL_BENCHMARKS.md) | Real adaptive runs |
| [PERFORMANCE_OVERHEAD.md](PERFORMANCE_OVERHEAD.md) | Measured costs |
| [LIMITATIONS.md](LIMITATIONS.md) | Limits and deferred work |
| [R5_FINAL_REPORT.md](R5_FINAL_REPORT.md) | Completion report |

## Quick start

```sh
ramforge execution plan MODEL.gguf --objective balanced --max-tokens 16 \
  --performance-profile profiles.json

ramforge execution apply PLAN_ID --performance-profile profiles.json \
  --confirm --policy confirm --prompt "The capital of France is" \
  --max-tokens 16 --runs 2 --warmup 1 --quality-expected Paris

ramforge execution inspect SESSION_ID --performance-profile profiles.json
ramforge execution history --performance-profile profiles.json
ramforge execution compare SESSION_A SESSION_B --performance-profile profiles.json
```

Apply requires explicit confirmation. A plan is not an application. A successful
load is not automatically valid evidence.
