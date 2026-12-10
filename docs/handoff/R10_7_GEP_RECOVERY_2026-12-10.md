# R10.7 — Global Optimization Orchestration & Multi-Workload Recovery

Date: 2026-12-10
Campaign baseline: RAMforge `4694f92`
Native pin: `7fe450e19305b828c199d602c23a8337aaa1f03b`
Native diff hash: `d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`

## 1. Executive summary

R10.7 integrates optimization into the real Global Execution Planner decision
path, adds priority-aware event processing and policy-controlled recovery, and
validates prediction corrections with a leakage-resistant split.

Delivered:

- first-class `OptimizationProposal` with identity, workload scope, base/candidate
  versions, changes, predicted intervals, confidence, quality/resource
  requirements, autonomy, reversibility and constraints;
- `UnifiedPlanner::arbitrate_optimization` as the GEP decision point, with
  feasibility, conflict detection, objective arbitration and abstention;
- experiment-stage and promotion-stage GEP decisions stored with each
  experiment; a selected proposal is still not an applied configuration;
- priority-aware bounded event queue and optimization events/replans
  (`experiment_completed → after_experiment → replan_optimization`,
  regression → rollback candidate);
- versioned recovery policy, regression journal and GEP-gated automatic
  recovery through the controller with observed-config verification and cooldown;
- workload-scoped promotions; incompatible `--use-promoted` reuse is rejected;
- chronological prediction validation with raw vs corrected MAE/MAPE and
  interval coverage;
- extended real soak and priority fairness evidence.

Real results:

- GEP promotion: candidate 42.22→47.84 tok/s (+13.31%), TTFT improved 27.95%,
  p95 improved 11.75%, memory unchanged, quality exact; experiment and
  promotion GEP decisions both selected, no conflicts.
- GEP multi-dimensional rejection: candidate 116.88→169.97 tok/s (+45.42%) but
  memory +50% and TTFT worsened; promotion GEP abstained and the candidate was
  rejected.
- Automatic recovery: first monitor signal p95 +54.6% (awaiting second
  observation); second signal TTFT +45.0% triggered GEP-selected automatic
  rollback, verified by a real session observing prefill 16; cooldown then
  blocked immediate repeat recovery.
- Prediction validation: throughput MAE 3.215→2.802 (MAPE 6.63%→5.93%);
  TTFT MAE 20.32M→11.50M ns (MAPE 14.41%→8.16%); interval coverage 100% / 66.6%.
- Soak: 128/128 requests completed twice, 0 failed, ledger/sequences 0; priority
  queue-wait medians 2007 / 1501.5 / 729 / 0 ms.

Verdict: **complete with limitations**. GEP arbitration is real but occurs at
experiment/promotion/recovery boundaries, not per token. Automatic recovery is
policy-driven and verified but triggered by an explicit monitor command, not a
background daemon. Statistical evidence remains small-sample. Workload reuse is
exact-scope only. Fairness is measured, not proven starvation-free.

## 2. Repository and native state

| Repository | Initial | State |
| --- | --- | --- |
| root `forge` | `1ff9cdac…` | dirty with pre-existing work preserved |
| `forgeCORE` | `a58f8d73…` | clean |
| `RAMforge` | `4694f92` | campaign commit below |

Native pin and protected diff hash were re-verified before and after the
campaign and are unchanged.

## 3. First-class optimization proposals and GEP arbitration

`OptimizationProposal` carries:

- stable proposal/candidate identity and source;
- workload key and base version;
- candidate configuration and parameter changes;
- predicted throughput/TTFT intervals, confidence and evidence count;
- quality requirement/readiness;
- host/VRAM requirements;
- hard constraints and soft objectives;
- autonomy, reversibility, new-session requirement, rationale, expiry.

`UnifiedPlanner::arbitrate_optimization`:

- rejects unsupported capability or a pending rollback boundary;
- checks host/VRAM feasibility using per-sequence KV, transient batch bytes and
  current reservations;
- checks quality and confidence requirements;
- rejects hard-constraint violations;
- detects conflicting proposals that change the same parameter to different
  values;
- ranks feasible proposals by expected gain × confidence;
- returns selected/rejected/abstained decisions, conflicts, planning time and
  `committed_operations_unchanged = true`.

The optimizer calls this at two safe boundaries:

1. **experiment** — may the candidate experiment run at all?
2. **promotion** — may the observed candidate be applied?

A selected proposal is never treated as an applied configuration.

Real GEP promotion:

```text
baseline 42.22 tok/s -> candidate 47.84 tok/s (+13.31%)
TTFT improved 27.95%, p95 improved 11.75%, memory unchanged
quality exact
experiment GEP: selected
promotion GEP: selected
conflicts: 0
```

Real GEP abstention:

```text
baseline 116.88 tok/s -> candidate 169.97 tok/s (+45.42%)
p95 improved 32.76%
TTFT worsened 244.63%
memory 11.80 MB -> 17.69 MB (+50%)
promotion GEP: abstained (hard memory constraint)
decision: reject
```

## 4. Event-driven replanning

New event classes:

- `experiment_completed`;
- `candidate_promoted`;
- `regression_detected`;
- `rollback_completed`.

Safe-boundary actions:

- experiment completion → `after_experiment` → `replan_optimization`;
- candidate promoted/rollback completed → no-op (already applied);
- regression detected → rollback candidate evaluation.

The event queue now has explicit priority. Overflow drops the lowest-priority
event; an incoming event below all queued priorities is dropped. Safety-relevant
events (regression 220, promotion 200, memory pressure 200) survive ordinary
events (adaptation 80, arrivals 100). Unit tests cover priority saturation.

Real optimization cycle events/replans:

```text
experiment_completed priority=180
candidate_promoted    priority=200
replan: experiment_completed -> after_experiment -> replan_optimization
committed_operations_unchanged=true
```

Event processing remains bounded: the 128-request soak emitted 396 events,
retained 128 and dropped 268 by the explicit bound; accurate drop accounting is
reported.

## 5. Controlled automatic recovery

Recovery policy includes:

- enabled/disabled;
- minimum observations;
- severity threshold;
- observation window;
- cooldown;
- maximum automatic recoveries;
- autonomy class A/B/C/D;
- confirmation requirement;
- allowed metrics.

Defaults are conservative: disabled, C, confirmation required, 2 observations,
10% severity, 15-minute cooldown, one automatic recovery.

Real path:

```text
monitor observes p95 +54.6% vs recorded active evidence
-> signal recorded, 1/2 observations, awaiting
monitor observes TTFT +45.0%
-> 2/2 observations
-> GEP recovery proposal: selected
-> prepare rollback to parent
-> real verification session observes prefill 16
-> complete_rollback state=verified
-> recovery journal automatic_rollback verified=true
-> cooldown active; next regression returns decision=cooldown
```

The regression was induced by sustained CPU contention under the same workload
identity. It is a real measured regression, not a fabricated configuration
change; the rollback itself was executed and verified through the controller.

## 6. Prediction validation

Chronological split: earlier experiments train the correction; later
experiments validate it. No validation observation is used to fit the
correction.

Result over 3 training / 3 validation experiments:

| Metric | Raw MAE | Corrected MAE | Raw MAPE | Corrected MAPE | Coverage |
| --- | --- | --- | --- | --- | --- |
| throughput | 3.215 tok/s | 2.802 tok/s | 6.63% | 5.93% | 100% |
| TTFT | 20.315M ns | 11.501M ns | 14.41% | 8.16% | 66.6% |

Correction applied +698 bps for throughput and -772 bps for TTFT. Small sample
counts prevent statistical-significance claims; interval coverage is reported
for the raw interval and is weak for TTFT.

## 7. Multi-workload isolation

Promotions now carry a workload key covering scheduling dimensions, prompt
tokens and output limit. `schedule continuous --use-promoted` computes the
requested workload key and refuses incompatible reuse.

Real evidence:

- same workload: promoted prefill 128 applied, run completed;
- different workload: command failed with
  `promoted configuration is scoped to a different workload; refusing incompatible reuse`.

Only exact-scope reuse is supported in R10.7. Compatible-family transfer is not
implemented.

## 8. Fairness and reliability

128-request mixed workload, two release sessions:

| Run | Completed | Failed | Rejected | Iterations | Active peak | Queue peak | Ledger | Sequences |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 128 | 0 | 0 | 595 | 4 | 101 | 0 | 0 |
| 2 | 128 | 0 | 0 | 662 | 4 | 101 | 0 | 0 |

Queue wait median ~1.01 s; max 2.11–2.28 s. Adaptations: 12 per run.

Priority medians (run 1):

| Priority | Requests | Queue-wait median | Max |
| --- | --- | --- | --- |
| 0 | 32 | 2007 ms | 2108 ms |
| 1 | 32 | 1501.5 ms | 2000 ms |
| 2 | 32 | 729 ms | 1018 ms |
| 3 | 32 | 0 ms | 342 ms |

This is measured bounded behavior, not a formal starvation-freedom proof.

## 9. Benchmarks and raw results

Raw data: `docs/handoff/R10_7_BENCHMARKS_2026-12-10.json`.

Release build, SmolLM2-135M, CPU/forgeCORE, repeated trials, explicit GEP
decisions and recovery journal included.

## 10. Tests

```text
cargo test --workspace
1055 passed; 0 failed; 71 ignored
```

Explicitly executed ignored real tests with Qwen2.5-1.5B Q4_0:

- all **19** `ramforge-cli --test runtime_real` tests passed;
- `ramforge-cli --test kv_sequences_real` passed.

New coverage includes GEP proposal arbitration, feasibility/quality/confidence
rejection, parameter conflicts, rollback boundary, event priority saturation,
recovery policy decisions, correction validation, workload-scoped promotion,
automatic recovery journal and real workload-isolation rejection.

Clippy was run on `ramforge-runtime` and `ramforge-cli`; touched code is clean.

## 11. CLI and documentation

Commands:

- `optimize-continuous cycle` (now records GEP experiment/promotion decisions,
  events and replans);
- `optimize-continuous interaction`;
- `optimize-continuous history`;
- `optimize-continuous validation`;
- `optimize-continuous monitor` (regression detection + policy-controlled
  recovery);
- `optimize-continuous rollback`;
- `schedule continuous --use-promoted` (workload-scoped).

Documents:

- this handoff;
- `R10_7_BENCHMARKS_2026-12-10.json`;
- `docs/handoff/README.md`;
- canonical roadmap.

## 12. Limitations

- GEP arbitration runs at experiment/promotion/recovery boundaries, not per
  token or per iteration.
- Automatic recovery is policy-driven and verified but invoked by `monitor`,
  not a background daemon.
- The demonstrated regression was contention-induced; no config-caused
  regression was manufactured.
- Prediction validation uses 3/3 samples; no significance or universal accuracy
  claim.
- Workload scope is exact only; family transfer is unsupported.
- Fairness has no formal starvation proof.
- Soak is 128 requests, not multi-hour.
- R9-C coexistence remains process-level (~3× slowdown under CPU contention).
- No GPU/multi-device or native migration claims.

## 13. Next work

1. Run GEP arbitration for declared event classes at per-iteration safe
   boundaries with measured overhead.
2. Add a persistent recovery daemon/loop with crash-safe journal replay.
3. Add compatible workload-family scope with confidence ceilings.
4. Expand validation sample counts and interval calibration.
5. Add weighted cost fairness and longer multi-hour soak.
6. Integrate or explicitly reject R9-C overlap inside the continuous scheduler.
