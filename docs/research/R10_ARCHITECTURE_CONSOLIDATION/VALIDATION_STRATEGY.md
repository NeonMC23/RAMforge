# R10 Validation Strategy

No gate below has passed. This document defines what future R10 implementation
campaigns must prove, and how.

## 1. Evidence classes

Every result records one of:

1. Designed — schema/contract only.
2. Structural — implementation exists but no native path.
3. Executable — a native path performs the operation.
4. Measured — a real workload produced numbers.
5. Validated — correctness/quality checked.
6. Improved — end-to-end benefit against a baseline.

A gate cannot pass on classes 1–3 alone. Gate 1 may pass at class 3/4
(planning without execution); resource gates require class 4/5; improvement
gates require class 6.

## 2. Common evidence record

```text
ValidationRecord {
    gate_id, schema_version,
    model_fingerprint, hardware_fingerprint, backend, device(s),
    policy_id/version, plan_id, execution_id,
    fixture_id, command, environment,
    metrics, intervals, sample_count,
    reservations, observed native state, reconciliation,
    quality evidence,
    failures/injections,
    evidence_class, verdict, limitations,
    started_at, finished_at,
}
```

All raw logs and JSON are retained with the record. Synthetic fixtures must be
labelled; they cannot substitute for real-model evidence where a gate requires
it.

## 3. Gate 1 — Global planning

**Type:** integration/unit.

**Preconditions:** at least three specialized planners produce proposals;
capability and policy registries are populated.

**Fixture:** synthetic proposals with:
- a feasible candidate;
- a budget-sum conflict;
- a capability-unknown candidate;
- a stale-evidence candidate;
- a quality-failing candidate.

**Procedure:** run the GEP; inspect the plan, conflicts, rejected alternatives
and abstention paths.

**Expected:** one explainable selection or a reasoned abstention; deterministic
tie-break; no domain proposal silently mutated; all candidates bounded.

**Failure criteria:** non-deterministic selection; hidden conflict; plan claims
an unsupported action; no reason for rejection.

**Evidence:** plan JSON, conflict table, candidate scores, timing.

## 4. Gate 2 — Resource correctness

**Type:** integration + native observation.

**Preconditions:** global ledger and resource adapters implemented; at least
one real model/backend.

**Fixture:** reserve/allocate/release sequences, KV growth, staging buffer,
transfer, failed reservation, canceled execution.

**Procedure:** compare requested/reserved/native-accepted/observed values at
each step; force failures and cancellation.

**Expected:** no double count; no leaked reservation; transition peak includes
coexistence; native release verified; mismatch is reported, not hidden.

**Failure criteria:** reservation leak; ledger says released but native memory
unchanged; double count; success without observation.

**Evidence:** ledger snapshots, native memory breakdown, reconciliation report,
failure injection log.

## 5. Gate 3 — Dynamic execution

**Type:** hardware-gated integration (CPU first).

**Preconditions:** iteration-level running set and boundary-safe KV removal;
R7 invariants preserved.

**Fixture:** 3–8 requests with different prompt/output lengths, arrivals,
completions, one cancellation and one error.

**Procedure:** run sequential and dynamic batches with deterministic sampling;
compare per-request outputs; inspect KV and reservations.

**Expected:** identical outputs per request; completed sequences removed;
new sequences isolated; no native limit violation; bounded state.

**Failure criteria:** output divergence; cross-sequence KV leakage; stuck
slot; leaked reservation; crash on removal.

**Evidence:** per-iteration batch trace, outputs, KV bytes, terminal audit.

**Current limitation:** mid-graph preemption is not part of this gate. It is
Gate 9/blocker work only after a forgeCORE abort contract.

## 6. Gate 4 — I/O and compute integration

**Type:** real inference measurement.

**Preconditions:** a pipeline that actually consumes model data during compute.

**Fixture:** 1.5B and 7B local models; legacy CPU path first; ForgeCore only if
a supported pipeline exists.

**Procedure:** run serial vs double-buffered/prefetched inference; instrument
read, wait, transfer, compute and end-to-end time; repeat with warm/cold
labelled cache state.

**Expected:** separated phase timings; buffer bounds; no budget violation;
overlap claimed only if wall time or phase data proves it; negative results
reported.

**Failure criteria:** synthetic consumer used as proof; async API treated as
overlap; phase times do not reconcile; budget exceeded.

**Evidence:** raw traces, phase totals, throughput, latency, memory/transfer
peaks, quality equality.

## 7. Gate 5 — Heterogeneous execution

**Type:** hardware-gated.

**Preconditions:** at least two usable devices with per-device accounting; or a
documented decision to keep the gate blocked.

**Fixture:** static layer split and single-device/CPU baselines.

**Procedure:** run identical workloads; compare TTFT, decode, total latency,
memory, transfer bytes, quality and stability.

**Expected:** fair comparison; no multi-GPU speed claim without measurement;
fallback/rejection is explicit; per-device budgets respected.

**Failure criteria:** comparing different workloads/settings; hiding transfer
cost; claiming tensor parallelism without support.

**Evidence:** per-device memory/time series, topologies, commands, quality.

**Current status:** blocked by hardware availability; the gate must report
`blocked`, not pass.

## 8. Gate 6 — Quality preservation

**Type:** integration.

**Preconditions:** quality policy and compatible evidence for model/backend/KV
scope.

**Fixture:** baseline and candidate strategies; deterministic prompts; at least
one negative-control strategy expected to fail.

**Procedure:** run both; compare outputs/quality; attempt promotion.

**Expected:** quality-failing candidate cannot be promoted; unknown evidence
cannot authorize; regressions are reported.

**Failure criteria:** promotion from lexical-only or stale evidence; ignored
policy; silent quality change.

**Evidence:** quality records, gate decision, baseline/candidate outputs.

## 9. Gate 7 — Controlled autonomy

**Type:** integration/audit.

**Preconditions:** policy schema, action classes, authorization and audit.

**Fixture:** one action from each class A/B/C/D, including a forged attempt to
expand a budget.

**Procedure:** execute/deny each; inspect audit; attempt policy escalation.

**Expected:** A executes within bounds; B passes strict preflight; C requires
confirmation; D is refused; no silent expansion; every decision auditable.

**Failure criteria:** C executes without confirmation; D simulates success;
policy version changes silently; audit missing.

**Evidence:** decision audits, authorization records, policy versions.

## 10. Gate 8 — Self-optimization

**Type:** end-to-end.

**Preconditions:** controller, observation, prediction, experiments, promotion/
rollback.

**Fixture:** a strategy with a plausible but unproven benefit and a negative
control.

**Procedure:** observe → diagnose → alternatives → estimate → validate →
authorize → apply → measure → compare → promote/reject/rollback; repeat.

**Expected:** reproducible improvement against a baseline; quality preserved;
experiment budget respected; rollback works; oscillation blocked.

**Failure criteria:** single-run promotion; quality regression; budget overrun;
rollback failure; repeated oscillation.

**Evidence:** experiment records, repeated measurements, confidence intervals,
promotion/rollback audit.

## 11. Gate 9 — Failure resilience

**Type:** integration + fault injection.

**Preconditions:** controller and observation.

**Fixture:** cancellation, timeout, transfer short read, `seq_rm` refusal,
native decode error, reservation failure, persistence corruption, panic in a
worker.

**Procedure:** inject each at a defined boundary; verify terminal state.

**Expected:** no leaked reservation; no corrupted other-request state; error is
visible; recovery is bounded; abandoned native state is reconciled or marked.

**Failure criteria:** hung execution; leaked memory/VRAM; silent success;
cross-request corruption; unbounded retry.

## 12. Gate 10 — End-to-end orchestration

**Type:** realistic end-to-end.

**Preconditions:** Gates 1–9 at their declared scope.

**Fixture:** Scenario 1 (out-of-core pressure), Scenario 2 (dynamic arrivals),
Scenario 3 (migration refusal/protocol).

**Procedure:** run each scenario with real models where possible; capture plan,
actions, observations, quality and resource state.

**Expected:** multiple subsystems collaborate through the GEP; the plan is
explainable; blocked operations are refused; user policy is enforced.

**Failure criteria:** any subsystem bypasses the GEP; unsupported action
executes; plan and observation disagree without being reported.

## 13. Gate summary

| Gate | Scope | Can pass now? | Blocker |
|---|---|---|---|
| 1 Global planning | shadow | yes, after R10.1 | none |
| 2 Resource correctness | integration | yes, after R10.0/2 | native observation granularity |
| 3 Dynamic execution | CPU | yes, after R10.4 | none for iteration-level |
| 4 I/O/compute integration | real model | partially | ForgeCore streaming |
| 5 Heterogeneous | hardware | no | no multi-GPU |
| 6 Quality preservation | integration | yes | local evaluator/data limits |
| 7 Controlled autonomy | integration | yes, after R10.0/2 | none |
| 8 Self-optimization | e2e | later | controller/prediction maturity |
| 9 Failure resilience | injection | yes, partially | abort/async contracts |
| 10 End-to-end | e2e | later | Gates 1–9 |

## 14. What must not be claimed

- A synthetic fixture is not a real-model gate.
- A plan is not an execution.
- A ledger entry is not native residency.
- An async call is not overlap.
- A static placement is not migration.
- A single run is not a reproducible improvement.
- A blocked gate is not a pass.
