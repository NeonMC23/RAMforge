# R10 Dependency Graph and Implementation Sequence

## 1. Ordering principles

1. Contracts before behavior.
2. Observation before adaptation.
3. Shadow planning before execution authority.
4. Low-risk reversible actions before persistent changes.
5. Static placement before dynamic movement.
6. Boundary-safe scheduling before interruption/preemption.
7. Quality gates before promotion.
8. Blocked native capabilities are not “worked around” with simulation.

## 2. Dependency graph

```text
R10-FND-01 Resource identity ─┬─► R10-FND-02 Ledger/reservations ─┐
R10-FND-03 Capability registry ─┤                                  │
R10-FND-04 Planner contract ─────┤                                  │
R10-FND-05 Evidence provenance ──┤                                  │
R10-FND-06 Constraint/objective ─┤                                  │
R10-FND-07 Autonomy policy ──────┤                                  │
R10-FND-08 Controller lifecycle ─┘                                  │
                                                                    ▼
                                                     R10-H-01 Workload descriptor
                                                                    │
                    ┌───────────────────────────────────────────────┤
                    ▼                                               ▼
       R10-H-02 Proposal aggregation                     R10-H-03 Conflict detection
                    │                                               │
                    └──────────────► R10-H-04 Global feasibility ◄──┘
                                              │
                                              ▼
                                    R10-H-05 Objective arbitration
                                              │
                                              ▼
                                    R10-H-06 Explainable plan/abstention
                                              │
                                              ▼
                                    R10-H-07 Bounded planning (shadow)
                                              │
                    ┌─────────────────────────┼─────────────────────────┐
                    ▼                         ▼                         ▼
          R10-H-08 Replanning       R10-H-09 Controller integration   R10-H-10 Persistence
                    │                         │
                    ▼                         ▼
          R10-E Scheduling          R10-A Residency / R10-D I/O / R10-B Placement / R10-C MoE
                    │                         │
                    └──────────────┬──────────┘
                                   ▼
                        R10-F Prediction / R10-G Self-optimization
                                   │
                                   ▼
                        R10-VAL Gates 1–10
```

## 3. Phases

### R10.0 — Runtime orchestration foundations

Scope: contracts, resource identity/ledger views, capability registry,
autonomy schema, evidence provenance, controller lifecycle extension.

Exit criteria:

- no runtime behavior change;
- all existing tests pass;
- contract schemas validate and round-trip;
- resource adapters cover R4/R6/R8/R9 views without double counting;
- capability registry distinguishes supported/unsupported/unknown;
- autonomy policy is versioned and cannot silently expand.

### R10.1 — Unified execution planning (shadow mode)

Scope: GEP phases, candidate composition, conflict detection, feasibility,
objective arbitration, explainability, abstention, bounded planning.

Exit criteria:

- shadow plans produced for real 1.5B/7B workloads;
- no native operation is changed;
- deterministic selection and stable snapshots;
- conflict and abstention fixtures pass;
- planner is bounded at decode and model-load boundaries;
- plan can be persisted/replayed.

### R10.2 — Controller and observation integration

Scope: authorized plan application for low-risk actions, reservations,
observation/reconciliation, audit, replanning triggers.

Exit criteria:

- class A actions execute through the controller without regressions;
- class B actions pass preflight and verification;
- class C actions require explicit authorization;
- D actions are refused with exact blockers;
- partial failures release reservations and reconcile.

### R10.3 — Dynamic residency and pipeline

Scope: resource lifetime enforcement, transition peaks, static staging,
legacy CPU prefetch/double-buffer overlap, event-driven replanning.

Exit criteria:

- real inference shows separated read/wait/compute/transfer time;
- overlap improvement is measured or honestly reported as negative;
- no migration claim without native capability;
- dynamic weight/KV/expert objectives remain blocked.

### R10.4 — Continuous adaptive scheduling

Scope: running set, iteration-level batch assembly, arrivals, sequence removal,
token-budget scheduling, cancellation, failure isolation.

Exit criteria:

- batched vs sequential output identity under joins/removals;
- KV release is native-verified;
- no batch exceeds native limits;
- cancellation releases resources at boundaries;
- soak run has bounded queues/memory/evidence.

### R10.5 — Heterogeneous and MoE execution

Scope: static multi-device placement, per-device accounting, static MoE
placement, routing evidence, topology-aware planning.

Exit criteria:

- static multi-device plan is validated on available hardware or explicitly
  blocked;
- no multi-GPU speed claim without measurements;
- static MoE placement is executable only with a forgeCORE override contract;
- dynamic expert movement remains blocked.

### R10.6 — Predictive and self-optimizing runtime

Scope: global prediction targets, calibrated intervals, prediction error,
bounded experiments, strategy promotion/rollback, hysteresis.

Exit criteria:

- predictions abstain on stale/incompatible evidence;
- experiment budgets are enforced;
- promotion requires quality and performance gates;
- rollback works;
- oscillation is blocked;
- at least one reproducible improvement over baseline.

### R10.7 — Integration and hardening

Scope: cross-subsystem scenarios, soak, failure injection, reproducibility,
documentation, final validation.

Exit criteria: all ten gates in `VALIDATION_STRATEGY.md` pass at their declared
scope, or are explicitly reported as blocked.

## 4. Parallel tracks

| Track | Can start after | Independent of |
|---|---|---|
| Contracts/ledger | now | everything |
| Shadow planner | FND-01..07 | controller authority |
| Legacy I/O overlap | FND-01/02, D-01 | ForgeCore streaming |
| Iteration scheduling | FND-01/04, E-01 | dynamic residency |
| Static placement | FND-03, B/C capability | dynamic migration |
| Prediction | FND-05, existing R2 | controller |
| Self-optimization | controller + prediction | dynamic migration |

## 5. Hard blockers and deferred work

- Dynamic weight/layer/tensor migration: native API absent.
- KV block paging/migration: native paged KV absent.
- Expert paging/movement: native expert API absent.
- Mid-graph interruption: forgeCORE abort contract absent (native callback
  exists).
- Multi-GPU validation: no second discrete GPU.
- Tensor split: experimental, architecture-limited.
- 177B execution: architecture/quantization gate + no expert movement + no
  validated quality.
- Semantic quality: local evaluator/data limits.

## 6. First implementation campaign

**Name:** R10.0 Foundations + R10.1 Shadow Planning.

**Exact scope:**

1. Add versioned contract types for workload, resource identity, capability,
   proposal, plan, action, reservation and policy.
2. Add adapters from existing R4/R6/R8/R9 structures; no replacement.
3. Implement the global ledger view with explicit requested/reserved/observed
   values.
4. Implement the capability registry view that unifies support/device/residency/
   movement status without hiding disagreements.
5. Implement autonomy policy schema and classification lookup.
6. Implement GEP phases in shadow mode: collect, compose, filter, conflict,
   score, abstain, explain, persist.
7. Add a CLI/reporting surface that prints a shadow plan without applying it.
8. Add deterministic fixtures and schema round-trip tests.
9. Run shadow planning against real 1.5B and 7B workloads; record evidence.

**Prerequisites:**

- R9 baseline tests pass (963/0/59).
- No native or forgeCORE change.
- No model download.
- No runtime behavior change.

**Acceptance criteria:**

- all existing tests pass unchanged;
- shadow planner never mutates resources or emits native operations;
- the same input produces the same plan (deterministic ordering and tie-break);
- conflict, infeasibility, stale evidence and abstention fixtures pass;
- resource adapters show no double counting on the 1.5B/7B fixtures;
- planning stays within the configured bound at a decode boundary;
- plans persist/load and explain accepted/rejected alternatives;
- no claim of implementation beyond “designed/structural/shadow”.

## 7. Second campaign

**R10.2 Controller for class A actions + observation/reconciliation.**

Scope: apply scheduler ordering/batch size/KV growth/release and bounded
prefetch through the controller, with reservations, audit and rollback. No
class C actions, no migration, no interruption.

Acceptance: zero regressions; every action has audit and observed outcome;
failure injection releases reservations; class C/D are refused.

## 8. Third campaign

**R10.3/R10.4 measured pipeline and iteration scheduling**, in parallel where
safe. Evidence must separate read, transfer, wait, compute and end-to-end time.
