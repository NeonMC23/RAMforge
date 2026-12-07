# R10 Subsystem Contracts

This document defines the responsibilities and interfaces of the specialized
planners and the execution controller. It avoids adding a new subsystem for
every existing module: a planner is a **role**, not necessarily a new crate.

## 1. Common contract

Every planner declares:

| Field | Meaning |
|---|---|
| `domain` | Scheduler, Residency, I/O, KV, Hardware/Placement, Quality/Policy, Prediction |
| `version` | Stable contract version |
| `inputs` | Required workload/resource/evidence views |
| `outputs` | `PlanProposal` list |
| `resource_requirements` | Reservations and transition peaks |
| `constraints` | Hard and soft constraints |
| `evidence_required` | Capability, measurement, quality records |
| `confidence` | Per-proposal confidence and basis |
| `supported` | Operations it can propose as executable |
| `unsupported` | Operations it must never propose |
| `dependencies` | Other domains/actions |
| `authority` | `Advisory` or `Executable` |
| `can_authorize` | Always false; authorization belongs to policy/controller |

Planner outputs are proposals. Only the Global Execution Planner and Autonomy
Policy Engine can authorize a plan.

## 2. Scheduler Planner

**Current implementation:** `runtime_intel/scheduler.rs`,
`inference_service.rs`, `scheduler_policy.rs`.

**Owns:** request lifecycle, ordering, admission, batch composition, deadlines,
fair-share, stopping and cancellation policy.

**Inputs:** queued/running requests, prompt/output costs, priorities,
deadlines, host/VRAM reservations, KV capacity, context limits.

**Outputs:** selected requests, batch membership, token budget per request,
admission/deferral/rejection decisions, expected prompt/decode cost.

**Supported operations:**

- ordering changes within policy;
- admission/deferral/rejection;
- batch-size and token-budget adjustment within bounds;
- iteration-level batch reconstruction at safe boundaries;
- sequence removal after completion/cancellation;
- deadline-aware admission.

**Unsupported in R10:**

- mid-decode batch mutation without a native contract;
- preemption that discards non-reconstructable state;
- silent priority inflation beyond policy.

**Authority:** executable for queue/batch decisions; cannot authorize resource
movement.

**Required change:** introduce a `running` set and per-iteration scheduling;
preserve R7 terminal-state and reservation release invariants.

## 3. Residency Planner

**Current implementation:** `runtime_intel/residency.rs`,
`residency_plan.rs`, `dense_residency.rs`.

**Owns:** tier placement, transition eligibility, eviction advice, capability
classification, transition ledger.

**Inputs:** resource graph, tier capacity/pressure, active/pinned state,
reconstructability, capability matrix, reservation ledger.

**Outputs:** placement decisions, transition requests, eviction candidates,
infeasibility reasons, transition peaks.

**Supported operations:**

- static placement advice;
- staging allocation and pending/commit for supported layer operations;
- eviction of inactive, unpinned, reconstructable scratch/staging/prefix;
- transition begin/complete/fail/cancel bookkeeping.

**Unsupported:**

- dynamic weight/layer/tensor/KV-block/expert migration;
- native reclaim claims without before/after evidence;
- eviction of active/shared/non-reconstructable state.

**Authority:** advisory/executable only for operations with a verified native
path; ledger is not native ownership.

## 4. I/O Planner

**Current implementation:** `runtime_intel/io.rs`,
`runtime_intel/streaming.rs`, `layer_read.rs`, `host_staging.rs`.

**Owns:** access mechanism, chunk/queue/prefetch window, buffer pool, read
prioritization, pipeline plan, storage-class assumptions.

**Inputs:** model/tensor ranges, storage descriptor, measured bandwidth, free
buffers, layer dependency order, compute cost estimate.

**Outputs:** bounded I/O plan, buffer ownership, expected read/transfer time,
overlap claim (only if proven), cancellation/failure policy.

**Supported:**

- bounded positional reads;
- buffered/mmap/prefetch/readahead classification;
- staging and H2D/D2H for authorized data;
- double-buffer/prefetch in the legacy CPU loop;
- cancellation and failure propagation at boundaries.

**Unsupported:**

- controlled ForgeCore weight streaming;
- general transfer/compute overlap (staging is whole-layer, CUDA-only,
  boundary-committed, one in-flight transfer, and native reports no general
  overlap contract);
- cache eviction guarantees;
- O_DIRECT as a default.

## 5. KV Planner

**Current implementation:** `kv_intel/`, `kv_cache.rs`, `context_config.rs`.

**Owns:** KV format/type selection, allocation estimate, unified/split mode,
sequence capacity, prefix reuse policy, KV release.

**Inputs:** architecture, context/sequence plan, KV type, native capacity,
quality evidence, active sequences.

**Outputs:** KV budget and reservation, format recommendation, growth/release
plan, quality gate status.

**Supported:**

- KV format/type recommendation;
- allocation/growth within reservation;
- sequence removal at boundaries via `Memory::remove_range`;
- prefix copy/keep where native supports it;
- quality-gated format changes.

**Unsupported:**

- paged KV block tables (no native support);
- KV tier paging/migration;
- format changes without quality evidence;
- partial removal on caches that refuse it.

## 6. Hardware and Placement Planner

**Current implementation:** `execution.rs`, `machine_profile/`,
`multi_gpu.rs`, `gpu_observability.rs`, `forgecore.rs` device options.

**Owns:** device discovery, capability envelope, static placement, split mode,
per-device budgets, topology/transfer cost.

**Inputs:** device inventory, free memory, backend capabilities, model layer
sizes, per-device evidence, interconnect data.

**Outputs:** static placement, split mode/proportions, per-device reservations,
fallback/rejection, evidence requirements.

**Supported:**

- static CPU/GPU layer placement;
- static layer split across devices;
- per-device memory accounting;
- device compatibility evidence.

**Unsupported:**

- dynamic re-split without reload;
- tensor split as a default;
- multi-GPU claims without hardware validation;
- peer-to-peer assumptions without measurement.

## 7. Quality and Policy Evaluator

**Current implementation:** `validation/`, `execution_intel/preflight.rs`,
`execution_intel/observe.rs`, `intelligence/quality.rs`, user quality policy.

**Owns:** quality evidence status, quality gates, policy compatibility,
promotion/rejection recommendation.

**Inputs:** quality records, scenario/suite results, policy thresholds,
candidate strategy, baseline.

**Outputs:** pass/fail/unknown, reasons, confidence, required evidence.

**Supported:**

- deterministic quality gates;
- baseline/candidate comparison;
- scope compatibility (model/backend/KV);
- promotion veto.

**Unsupported:**

- semantic equivalence from lexical comparison;
- quality claims from a single prompt;
- universal quality transfer across models/backends.

## 8. Performance Prediction Planner

**Current implementation:** `intelligence/predict.rs`,
`prediction_planner.rs`, `prediction_sim.rs`, `residency_prediction.rs`.

**Owns:** prediction of latency, throughput, memory pressure, queue wait, KV
growth, I/O/transfer pressure, migration cost, contention.

**Inputs:** compatible evidence, current observations, candidate plan,
workload features, hardware identity.

**Outputs:** prediction with interval, confidence, basis, extrapolation class,
abstention reason.

**Supported:**

- evidence-based interpolation within validated envelopes;
- interval/confidence reporting;
- abstention on stale/incompatible/extrapolated cases;
- prediction-error feedback.

**Unsupported:**

- new opaque ML predictor without dataset/baseline/validation;
- universal cross-hardware transfer;
- guarantees under distribution shift.

## 9. Execution Controller

**Current implementation:** `execution_intel/lifecycle.rs`,
`execution_intel/observe.rs`, `execution_intel/reconcile.rs`,
`resource_lifetime.rs`, `forgecore.rs`.

**Owns:** the action lifecycle and the transition from requested to applied to
observed state.

**States:** Validate → Authorize → Preflight → Reserve → Apply → Observe →
Reconcile → Evaluate → Adapt → Promote/Reject/Rollback.

**Inputs:** authorized `GlobalPlan`, action records, native handles.

**Outputs:** action outcomes, reconciliation reports, observations, promotion
decisions, audit records.

**Rules:**

- idempotent apply per action id;
- reservations released on failure;
- native return code recorded;
- observed state required for class B/C success;
- partial failure is explicit;
- rollback is a new action;
- no success without reconciliation for resource mutations.

## 10. Observation and Evidence Service

**Current implementation:** `runtime_measurement.rs`, `telemetry.rs`,
`profiling.rs`, `gpu_observability.rs`, `memory_report.rs`,
`observation_contract.rs`, `runtime_intel/registry.rs`.

**Owns:** timestamped, scoped, bounded observations and provenance.

**Inputs:** native counters, process metrics, scheduler events, quality results,
planner decisions.

**Outputs:** normalized observation records, freshness/compatibility status,
evidence ids, reconciliation inputs.

**Rules:**

- bounded retention and deterministic pruning;
- no unbounded per-token telemetry by default;
- source and scope explicit;
- requested/reserved/observed separated;
- corrupt persistence quarantined.

## 11. Contract matrix

| Planner | Advisory | Executable now | Needs new forgeCORE contract | Native blocker |
|---|---|---|---|---|
| Scheduler | no | queue/batch, static | abort callback for interruption | mid-graph mutation |
| Residency | partly | staging/layer ops | better release/reclaim | dynamic migration |
| I/O | partly | bounded reads, legacy prefetch | async/stream contract for ForgeCore overlap | controlled weight streaming |
| KV | partly | allocation/seq removal | paged KV if ever | no KV tier paging |
| Hardware | partly | static placement | multi-device scheduling | hardware + tensor-split limits |
| Quality | no | gates/veto | none | semantic evaluator/data |
| Prediction | yes | intervals/abstention | none | data coverage |
| Controller | no | R5 lifecycle | abort/async contracts | partial native observability |
