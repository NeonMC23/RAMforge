# R10 Target Architecture

Title: **R10 — Adaptive Runtime & Intelligent Resource Orchestration**

This document defines the target architecture. It is a design specification,
not an implementation claim.

## 1. Design goals

1. One coherent runtime that observes, plans, executes, reconciles and adapts.
2. Specialized planners keep domain ownership; a central planner arbitrates.
3. Every executable action is capability-checked, budget-checked and auditable.
4. Automatic behavior stays inside explicit user policy.
5. Predictions and adaptations are evidence-based and can abstain.
6. Resource safety and quality gates precede optimization.
7. No capability is claimed without native execution evidence.

## 2. Non-goals

R10 is runtime-only. It excludes fine-tuning, training, pruning, abliteration,
distillation, model merging, transformation pipelines, a model-engineering GUI
and general artifact editing. It also excludes:

- replacing llama.cpp/ggml as the execution substrate;
- direct `forge-sys`/llama.cpp FFI in RAMforge;
- changing the native pin or protected native files;
- claiming dynamic migration where the native API does not exist;
- a generic autonomous agent or opaque end-to-end ML optimizer.

## 3. Layered architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│ User policy and workload intent                                      │
│ budgets, objectives, quality gates, permissions, deadlines           │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
┌───────────────────────────────▼──────────────────────────────────────┐
│ Workload Intelligence                                                │
│ model identity/architecture · request mix · context/output sizes     │
│ concurrency/arrivals · latency/throughput/quality objectives         │
│ environment/backend capabilities · user constraints                  │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ WorkloadDescriptor
┌───────────────────────────────▼──────────────────────────────────────┐
│ Specialized planners (domain ownership)                              │
│ Scheduler · Residency · I/O · KV · Hardware/Placement ·              │
│ Quality/Policy · Performance Prediction                              │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ PlanProposal + constraints + confidence
┌───────────────────────────────▼──────────────────────────────────────┐
│ Global Execution Planner (hybrid arbitration)                        │
│ compose candidates · detect conflicts · global feasibility ·         │
│ objective arbitration · reserve · explain · abstain                 │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ GlobalPlan (authorized actions)
┌───────────────────────────────▼──────────────────────────────────────┐
│ Autonomy Policy Engine                                               │
│ class A/B/C/D · budget/permission/quality/confidence checks          │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ AuthorizedPlan
┌───────────────────────────────▼──────────────────────────────────────┐
│ Execution Controller                                                 │
│ validate → authorize → preflight → reserve → apply → observe →       │
│ reconcile → evaluate → adapt → promote/reject/rollback               │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ native operations
┌───────────────────────────────▼──────────────────────────────────────┐
│ forgeCORE / forge-staging / pinned llama.cpp                         │
│ model · context · batch · decode · KV memory · staging · observations│
└───────────────────────────────┬──────────────────────────────────────┘
                                │ observations
┌───────────────────────────────▼──────────────────────────────────────┐
│ Observation, Evidence and Feedback                                   │
│ resource usage · residency · I/O/transfer · scheduler · latency ·    │
│ quality · errors · prediction error · decision provenance            │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
                    ┌───────────┴────────────┐
                    │ Prediction calibration │
                    │ Controlled adaptation  │
                    └───────────┬────────────┘
                                │ replan triggers at safe boundaries
                                └──────────────► Global Execution Planner
```

## 4. Why hybrid

A fully centralized planner would need to duplicate scheduler, KV, residency
and I/O expertise and would become an opaque monolith. A fully decentralized
system would let specialized planners make contradictory decisions about the
same host/device budget.

The hybrid model:

- preserves domain ownership and existing code;
- makes cross-domain constraints explicit;
- keeps the global planner small enough to explain and test;
- supports plugin-style extension without a generic agent;
- allows shadow-mode planning before any execution authority is granted.

The pattern is intentionally close to the Kubernetes scheduling framework
(Filter/Score/Reserve/Permit/Bind) and to two-level scheduling. It is not a
generic constraint solver.

## 5. Core runtime objects

### 5.1 WorkloadDescriptor

Normalized, immutable for one planning epoch:

- `workload_id`, arrival time, requests, prompts, output limits, deadlines;
- model fingerprint, architecture, quantization, tensor layout, shard layout;
- model/backend capability identity;
- context/sequence/concurrency intent;
- objectives and quality policy;
- resource budgets and forbidden operations;
- environment identity and freshness.

It must reference existing R2/R3 identities rather than invent new ones.

### 5.2 ResourceId and ResourceRecord

A stable global identity with domain adapters (see `RESOURCE_MODEL.md`).

### 5.3 PlanProposal

A specialized planner's proposal:

- domain and planner version;
- proposed actions (typed, with resource deltas);
- required reservations;
- hard constraints and assumptions;
- confidence and evidence references;
- advisory vs executable declaration;
- unsupported operations;
- feasibility notes.

A proposal is not a command. It may be rejected, combined or deferred.

### 5.4 GlobalPlan

- plan id, workload id, execution id, parent plan id;
- candidate strategy and objective vector;
- ordered actions with action class and reversibility;
- reservations and transition peaks;
- conflicts and how they were resolved;
- rejected alternatives and reasons;
- feasibility result and infeasibility reasons;
- confidence, abstention state and evidence freshness;
- policy id/version and authorization requirements;
- explanations, limitations, expiry and replan triggers.

### 5.5 ActionRecord

The execution record for one action:

- requested, authorized, applied and observed states;
- native operation identity and return code;
- reservation id;
- start/end timestamps;
- byte counts and resource deltas;
- verification method and result;
- failure class and recovery action;
- audit record id.

### 5.6 ObservationRecord

Timestamped, execution-scoped evidence:

- source (native, process, host, estimator, quality evaluator);
- scope (request/sequence/execution/device/model);
- metric, value, unit, provenance, freshness;
- reconciliation status;
- bounded retention.

## 6. Execution lifecycle

The controller extends R5's `ApplicationState` rather than replacing it.

```text
Received
  → Validated
  → Authorized | AwaitingConfirmation | Rejected | Unsupported
  → PreflightPassed | PreflightFailed
  → Reserved
  → Applying
  → Applied
  → Observing
  → Reconciled | ReconciliationRequired
  → Evaluated
  → Promoted | RejectedAfterEvaluation | RolledBack
  → Terminal
```

Rules:

- authorization precedes reservation;
- reservation precedes any resource mutation;
- apply is idempotent per action id;
- failure releases reservations and attempts compensation;
- observed state is required before success for class B/C actions;
- a partially applied plan is never reported as fully applied;
- a rollback is a new action with its own audit record.

## 7. Planning epochs and safe boundaries

The planner may revise a plan only at a **safe boundary**:

- before model load;
- between decode iterations;
- after a batch completes;
- after a transfer completes and is verified;
- after KV sequence change;
- after an explicit quiescence point.

The planner must not claim mid-graph mutation unless forgeCORE exposes a
contract that proves it.

Replan triggers:

- request arrival or completion;
- memory/pressure threshold crossing;
- prediction error above threshold;
- action failure or reconciliation mismatch;
- quality gate change;
- deadline risk;
- cooldown expiry;
- user policy change.

## 8. Observation and feedback

Evidence classes are explicit:

1. **Designed** — a schema or interface exists.
2. **Structural** — data structures/plans exist.
3. **Executable** — a native path can perform it.
4. **Measured** — a real workload produced numbers.
5. **Validated** — correctness/quality was checked.
6. **Improved** — end-to-end behavior improved against a baseline.

R10 must never collapse these classes into “implemented”.

Observation requirements:

- associate every measurement with an execution/plan/action id;
- record model, hardware, backend, placement, context and policy versions;
- separate requested, reserved, native-accepted and observed values;
- timestamp at the source and at persistence;
- bound retention and prune deterministically;
- quarantine corrupt stores instead of silently discarding;
- mark stale or incompatible evidence and prevent it from authorizing actions.

## 9. Persistence and provenance

Reuse `PerformanceProfileStore` and its domains. Add a new bounded
`autonomy`/`planning` domain, for example:

- policies and versions;
- global plans and revisions;
- action records;
- reservation/reconciliation records;
- strategy experiments and promotion decisions;
- authorization records.

Do not create a second profile store. Do not store unbounded traces. Every
record must validate its schema and bounded collection size.

## 10. Safety invariants

1. No action without a capability contract and a policy decision.
2. No resource mutation without a reservation and an owner.
3. No eviction of active, pinned, shared or non-reconstructable state.
4. No success claim without observed native state for class B/C actions.
5. No quality-regressing strategy promotion.
6. No silent budget expansion.
7. No silent fallback to a different backend.
8. No unbounded queue, buffer, retry, trace or decision history.
9. No mid-graph mutation without a proven native contract.
10. No staged-layer commit or eviction while a graph/execution may reference
    it; staging commit requires invalidation and quiescence.
11. No stale/incompatible evidence authorizing execution.

## 11. What R10 reuses

| Existing system | Reuse |
|---|---|
| R2 profile store/prediction | identities, confidence, abstention, persistence |
| R3 onboarding/validation | model/hardware identity, quality scenarios |
| R4 memory intelligence | estimates, hierarchy, placement views |
| R5 execution lifecycle | authorization, preflight, apply, reconcile, promote |
| R6 KV intelligence | KV formats, allocation estimates, quality gates |
| R7 scheduler | request lifecycle, admission, bounded batches |
| R8 residency | capability contracts, transition ledger, dual budgets |
| R9 streaming | access taxonomy, movement matrix, bounded reads, evidence |

## 12. What R10 must not do

- Create a second scheduler, residency model or profile store.
- Treat `UnifiedPlanner` as already global; it is a sequential aggregator.
- Treat a transition ledger as native ownership.
- Treat an async API return as overlap.
- Treat static placement as dynamic movement.
- Treat mmap demand paging as controlled streaming.
- Promote a strategy from a single noisy run.
