# R10.6 — Multi-Dimensional Optimization, Predictive Correction & Reversible Execution

Date: 2026-12-09
Campaign baseline: RAMforge `f336d57`
Native pin: `7fe450e19305b828c199d602c23a8337aaa1f03b`
Native diff hash: `d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`

## 1. Executive summary

R10.6 extends the R10.5 one-axis optimizer into a bounded multi-dimensional,
multi-objective, reversible optimization system.

Delivered:

- typed parameter descriptors for prefill budget, batch-token limit and active
  sequence limit;
- deterministic bounded candidate generation (single-dimension and pairwise
  interaction candidates, duplicate/rejection suppression);
- a real pairwise interaction experiment over prefill × active concurrency;
- prediction-error corrections with minimum evidence, shrinkage and caps;
- multi-objective hard constraints and Pareto/trade-off reporting;
- versioned configurations, promotion history and a verified rollback through
  real execution;
- regression signals, rejected-candidate memory and cooldown guards;
- event/replan records and GEP plan identities attached to experiments;
- extended mixed-workload soak and fairness measurements;
- CLI commands for dimensions, candidate preview, interaction experiments,
  history, rollback and the existing cycle.

Real evidence:

- Interaction experiment (release, SmolLM2, 3 trials):
  baseline 131.11 tok/s, prefill-only 148.44, active-only 145.56, combined
  176.73 tok/s. Combined effect +34.79%; additive expectation +24.23%;
  interaction +10.56%, detected. Quality exact. Rejected because peak logical
  memory rose from 11.80 MB to 17.69 MB (>20% hard bound) and TTFT worsened.
- Prediction correction activated after three observations: throughput raw
  43.13 → corrected 46.14 tok/s vs observed 48.29 (raw error 10.68%, corrected
  ~4.45%); TTFT raw 178.03 → corrected 164.29 ms vs observed 152.46 (raw error
  16.77%, corrected ~7.76%).
- Promotion: prefill 64→128, quality exact, promoted as a versioned config.
- Verified rollback: active prefill 128 restored to parent prefill 64; a real
  verification session observed prefill 64 and the rollback was recorded
  `verified`.
- Regression detection: a slower candidate (-10.87% throughput) produced a real
  regression signal and was rejected.
- 128-request mixed soak, two sessions: 128/128 completed, 0 failed, 0 rejected,
  ledger 0, sequences 0, priority queue-wait medians 1767.5 / 1199.5 / 650 / 0 ms.

Verdict: **complete with limitations**. The optimizer is still bounded to one
pairwise interaction and three parameters; GEP per-event re-arbitration,
automatic regression-triggered rollback, formal statistics and shared-context
R9-C integration remain incomplete.

## 2. Initial and final repository state

| Repository | Initial | State |
| --- | --- | --- |
| root `forge` | `1ff9cdac…` | dirty (pre-existing work preserved) |
| `forgeCORE` | `a58f8d73…` | clean |
| `RAMforge` | `f336d57` | clean |

Native pin and protected hash were re-verified before and after the campaign
and are unchanged.

## 3. Architecture delivered

```text
workload + active version
  -> parameter descriptors / bounded candidate generation
  -> baseline evidence + prediction (raw + correction)
  -> comparable trials (baseline / components / combined)
  -> continuous observations (events, replans, reservations)
  -> quality + hard constraints + Pareto/trade-offs
  -> decision: promote / reject / abstain
  -> versioned promotion (parent retained)
  -> later continuous run via --use-promoted
  -> optional verified rollback to parent
```

Existing ownership is preserved: continuous scheduler owns request execution;
controller owns session lifecycle; GEP gates sessions; profiling owns evidence;
quality owns output comparison. The optimizer coordinates them.

## 4. Parameter model

`ParameterDescriptor` defines identity, unit, min/max, step, default, runtime
changeability, new-session requirement, reversibility, resource implication,
workload applicability and evidence requirement.

Supported dimensions:

| Parameter | Range | Step | Effect |
| --- | --- | --- | --- |
| `max_prefill_tokens_per_iteration` | 1..native batch | 16 | prefill latency/work per iteration |
| `max_batch_tokens` | 1..native batch | 16 | native batch size/transient compute |
| `max_active_sequences` | 1..32 | 1 | KV/reservation concurrency and fairness |

All require a new session; all are reversible by stopping the session and using
a previous version.

## 5. Candidate generation and interaction

`generate_candidates` emits, within a hard candidate bound:

- single-dimension up/down steps for each parameter;
- pairwise prefill+active candidates in both directions;
- pairwise prefill+batch candidate;
- deterministic IDs and signatures;
- deduplication;
- suppression of recently rejected signatures until new evidence exists;
- explicit proposal identity/autonomy/reversibility metadata.

No Cartesian product and no arbitrary combinations are generated.

Interaction experiment design:

```text
baseline:      active=A0, prefill=P0
prefill-only:  active=A0, prefill=P1
active-only:   active=A1, prefill=P0
combined:      active=A1, prefill=P1
```

Effects are measured against the baseline; interaction is combined effect minus
the additive expectation. A 3% absolute interaction threshold marks detection.

Real result (SmolLM2, release, 3 trials):

```text
baseline 131.11 tok/s
prefill-only 148.44 (+13.21%)
active-only 145.56 (+11.02%)
combined 176.73 (+34.79%)
additive expectation +24.23%
interaction +10.56% (detected)
quality exact
decision reject: memory +50% hard constraint; TTFT worsened
```

This is measured interaction evidence, not a claim that the same interaction
generalizes to other models/workloads.

## 6. Predictive correction and uncertainty

Raw predictions are retained. Corrections are stored separately by metric and
changed-parameter scope.

Rules:

- no correction below 3 observations;
- shrinkage `n / (n + 3)`;
- applied correction capped at ±25%;
- raw and corrected values both exposed;
- sample count exposed;
- no cross-scope or cross-metric reuse.

Real correction activation:

| Cycle | Metric | Raw | Corrected | Observed | Raw error | Corrected error |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | throughput | 42.51 | 42.51 | 48.69 | 12.69% | 12.69% |
| 2 | throughput | 42.51 | 42.51 | 48.27 | 11.94% | 11.94% |
| 3 | throughput | 42.51 | 42.51 | 48.38 | 12.14% | 12.14% |
| 4 | throughput | 43.13 | 46.14 | 48.29 | 10.68% | ~4.45% |
| 4 | TTFT | 178.03 ms | 164.29 ms | 152.46 ms | 16.77% | ~7.76% |

The correction improved the point estimate in this scope; it is not a general
accuracy guarantee. Confidence is still the existing empirical estimate and is
not inflated by correction sample count.

## 7. Multi-objective decisions

`ObjectiveSummary` exposes hard constraints, Pareto status and deltas for:

- throughput;
- TTFT;
- p95 completion latency;
- peak logical memory;
- quality/completion comparability.

Hard constraints: quality, comparable completion, p95 within +10%, memory within
+20%.

Real multi-dimensional candidate (prefill 128 + active 3):

```text
throughput +34.39%
p95 improved +26.72%
TTFT worsened -323.08%
memory worsened -50.00%
quality exact
pareto = tradeoff
hard constraints failed on memory
decision = reject
```

A candidate that improves aggregate throughput but worsens TTFT/memory is not
silently promoted.

## 8. Experiment methodology

- Separate processes with fresh model/context per trial.
- One warmup baseline run.
- Same model, prompts, sampling, context, backend, trial count.
- Repeated trials; raw values retained.
- Medians, TTFT, p95, peaks and completed/failed counts.
- Quality groups use the same request positions across trials.
- Decision overhead measured separately.

Experiments are explicitly confirmed and bounded by candidate/trial/experiment
limits.

## 9. Quality gates

R6.1 quality comparison is reused unchanged. Exact quality was required for the
promotion and interaction examples. The interaction candidate was rejected on
memory despite exact quality, demonstrating that quality is necessary but not
sufficient.

No lexical similarity is treated as semantic equivalence.

## 10. Promotion, versioning and verified rollback

Promotion creates a versioned `VersionedConfiguration` with:

- version id and parent;
- config values;
- experiment id(s);
- quality status;
- throughput/TTFT/p95 evidence;
- timestamp and rationale;
- status (baseline/promoted/superseded/rolled back/failed).

The active version is never overwritten by a new promotion; the previous version
becomes `Superseded`.

Verified rollback:

1. `prepare_rollback` checks active version, parent, cooldown and marks
   `RollbackPending`.
2. The CLI runs a real continuous verification session with the parent config.
3. `complete_rollback` verifies the observed config equals the target config.
4. Only then is the parent marked `Promoted`, the old version `RolledBack`, the
   rollback `Verified`, and `promoted` updated for future runs.

Real rollback:

```text
from: prefill 128
to:   prefill 64
observed_config: active=2 batch=512 prefill=64 balanced
state: verified
```

If the verification session fails or the observed config differs, state becomes
`RollbackFailed` and the CLI returns an error.

## 11. Regression detection and oscillation protection

Regression signals are recorded for:

- throughput regression >5%;
- p95 regression >10%;
- quality failure.

Real signal:

```text
baseline 48.11 tok/s -> candidate 42.88 tok/s
delta -1087 bps
decision reject
regression_signal recorded
```

Guards:

- experiment/promotion/rollback cooldown fields;
- rejected-candidate signatures with evidence epoch;
- bounded experiment/version/rollback history;
- no immediate re-promotion of a recently rejected signature without new
  evidence.

The CLI defaults cooldowns to zero for local experimentation but exposes flags;
library tests enforce nonzero cooldowns.

## 12. GEP and event integration

Optimization child sessions are GEP-gated. Experiments persist:

- GEP plan IDs from baseline/candidate/integration reports;
- replan record counts;
- dropped event counts.

Continuous sessions retain bounded events/replans. The optimizer does not re-run
the entire GEP per event; it evaluates proposals at safe experiment boundaries.
Per-event GEP re-arbitration remains partial.

## 13. Continuous fairness and soak

128-request mixed workload (max 8 generated tokens, priorities 0-3, staggered
arrivals), two release sessions:

| Run | Completed | Failed | Rejected | Iterations | Active peak | Queue peak | Ledger | Sequences |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 128 | 0 | 0 | 630 | 4 | 101 | 0 | 0 |
| 2 | 128 | 0 | 0 | 712 | 4 | 101 | 0 | 0 |

Adaptations: 12 per run. Queue wait median ~1.0 s; max ~2.0 s.

Priority fairness (run 1):

| Priority | Requests | Queue-wait median | Max |
| --- | --- | --- | --- |
| 0 | 32 | 1767.5 ms | 2011 ms |
| 1 | 32 | 1199.5 ms | 1522 ms |
| 2 | 32 | 650.0 ms | 1016 ms |
| 3 | 32 | 0.0 ms | 300 ms |

Higher priority receives materially lower waiting time. This is measured bounded
behavior, not a formal starvation-freedom proof.

## 14. R9-C coexistence

R10.5 process-level result remains the evidence: 1.5B overlap benchmark while a
separate continuous session runs. Temporal overlap stayed ~93.8% and outputs
matched, but wall time rose from ~332 ms to ~1009 ms overlapped (~3×). R10.6 did
not integrate prefetch into the continuous scheduler; no shared-context or GPU
overlap claim is made.

## 15. Benchmarks and raw results

Raw data and exact experiment summaries:
`docs/handoff/R10_6_BENCHMARKS_2026-12-09.json`.

Key runs used release builds, SmolLM2-135M, CPU/forgeCORE, explicit trials and
retained raw values.

## 16. Tests

```text
cargo test --workspace
1049 passed; 0 failed; 70 ignored
```

Explicitly executed ignored real tests with Qwen2.5-1.5B Q4_0:

- all **18** `ramforge-cli --test runtime_real` tests passed;
- `ramforge-cli --test kv_sequences_real` passed.

New R10.6 coverage: parameter bounds, bounded candidate generation, rejection
suppression, correction evidence/caps, objective trade-offs, interaction
detection, versioned promotion/rollback, cooldown, regression signals, candidate
preview/dimensions, interaction CLI and verified rollback CLI.

Clippy was run on `ramforge-runtime` and `ramforge-cli`; touched code is clean.

## 17. Limitations

- Only three parameters and one pairwise interaction per experiment; no full
  multi-dimensional search or response-surface model.
- No automatic regression-triggered rollback; rollback is explicit/authorized.
- Cooldowns are implemented but default to zero in local CLI runs.
- No formal confidence intervals/power analysis; sample counts are small.
- Prediction correction is a conservative scalar bias per metric/parameter
  scope, not a calibrated model.
- GEP is not re-arbitrated per event; optimization proposals are not yet full
  GEP proposals.
- Fairness is priority/aging/fair-share; no formal starvation proof.
- R9-C coexistence is process-level, not integrated.
- No GPU/multi-device or multi-hour claim.

## 18. Roadmap reconciliation and next work

Updated objectives: R10-F-02/F-04/F-06, R10-G-02/G-03/G-04/G-06/G-07/G-08,
R10-H-08, R10-E-09, R10-008 and related evidence fields.

Next:

1. Expand candidate generation to budgeted multi-step search with interaction
   models learned from valid evidence.
2. Add automatic regression-triggered rollback with sustained observation
   windows and hysteresis.
3. Add formal uncertainty intervals and calibration coverage.
4. Route optimization proposals through explicit GEP proposal contracts and
   bounded per-event arbitration.
5. Add weighted cost fairness and longer mixed-workload soak.
6. Decide whether R9-C overlap can be integrated with continuous decode without
   starving active requests.
