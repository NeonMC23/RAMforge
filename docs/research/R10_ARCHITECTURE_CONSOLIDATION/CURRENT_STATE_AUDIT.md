# R10 Current State Audit

> **Implementation update (2026-12-07):** the gaps below led to the R10.0/R10.1
> implementation in `docs/handoff/R9_R10_2026-12-07.md`. A canonical resource/
> capability/proposal/autonomy contract and a shadow-only global planner now
> exist. This audit remains the pre-implementation evidence record; it does not
> claim that execution authority, dynamic residency or full legacy migration was
> completed.

This audit reconciles the canonical roadmap, the actual RAMforge source, the
forgeCORE boundary and the pinned native substrate. It distinguishes what is
designed, structurally implemented, executable, measured and validated.

## 1. Repository state at campaign start

| Repository | HEAD | Branch | Origin | Working tree |
|---|---|---|---|---|
| Root forge | `1ff9cda` | `main` | `NeonMC23/forge` | 42 pre-existing entries; untouched |
| RAMforge | `29b3d74` | `main` | `NeonMC23/RAMforge` | clean |
| forgeCORE | `a58f8d7` | `main` | `NeonMC23/forgeCORE` | clean |
| Native llama.cpp | `7fe450e19305b828c199d602c23a8337aaa1f03b` | detached/pinned | upstream | 12 protected modifications |

Protected native diff SHA-256:
`d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`.

The reported R9 commit matches the checkout. No user work was reset, stashed or
discarded. Only RAMforge documentation and roadmap files were changed by this
campaign.

## 2. R9 verification

### 2.1 Code present

`crates/ramforge-runtime/src/runtime_intel/streaming.rs` contains:

- `AccessMechanism` and `access_mechanisms()` — controlled vs OS-owned paths.
- `MovementSupport` and `movement_matrix()` — per-resource direction support.
- `StreamingPolicyInfo` and `streaming_policies()` — sequential layer streaming
  validated; prefetch/window/pressure/storage policies planned.
- `StreamingPlan` and `plan_legacy_layer_streaming()` — analytical peak and
  feasibility.
- `OutOfCoreEvidence` — versioned record with a mandatory `out_of_core` flag.
- `OverlapMode`, `OverlapConfig`, `OverlapReport`,
  `run_overlap_pipeline_controlled()` — serial vs bounded pipelined
  read/consume with recycled buffers, cancellation and injected failure.

CLI surfaces are present in `crates/ramforge-cli/src/main.rs`:
`io streaming`, `io overlap`, and `run --streaming-evidence/--streaming-baseline`.

### 2.2 Evidence verified

The evidence files under `docs/research/R9_OVERSIZED_MODEL_IO/results/` were
read and validated as JSON. The reported 7B 2 GiB run records:

- model bytes 4,677,120,000; budget 2,147,483,648;
- managed peak 2,138,904,544;
- logical/physical reads 23,540,858,880;
- output ` beğen beğen` matching the resident baseline.

This campaign independently re-ran the 1.5B legacy path under 512 MiB:

```text
out_of_core=true
model_bytes=1,060,276,736
ram_budget_bytes=536,870,912
managed_peak_bytes=527,567,920
logical_bytes=physical_bytes=3,879,232,000
exit=0
```

**Conclusion:** R9 out-of-core execution is real for the legacy CPU engine. It
is not a ForgeCore capability, not a GPU capability, and not a compute/read
overlap result.

### 2.3 R9 limitations that remain true

- ForgeCore weights, tensors and KV are static.
- mmap/demand paging is OS-controlled.
- No VRAM out-of-core execution.
- No model-compute/read overlap; the R9 overlap consumer is synthetic hashing.
- No dynamic weight/layer/KV/expert migration.
- 32B was planned, not executed. 177B was inspected, not executed.

## 3. R2–R9 subsystem audit

| Milestone | Actual implementation | State | Strongest evidence | Gap for R10 |
|---|---|---|---|---|
| R2 performance intelligence | `profiling.rs`, `intelligence/predict.rs`, `calibration.rs`, `execution_profile.rs` | validated for isolated configurations | persistent stores, prediction/confidence/abstention, validation reports | predictions are per configuration, not per coordinated action; no global pressure/queue/migration model |
| R3/R3.1 onboarding and validation | `onboarding/`, `model_architecture.rs`, `support.rs`, `validation/` | validated | model/hardware identity, scenario/suite quality evidence, user policies | no unified workload descriptor; capability registry duplicated with execution/residency |
| R4 memory/residency intelligence | `memory_intel/`, `memory_hierarchy.rs`, `residency_plan.rs`, `host_staging.rs`, `moe_routing.rs` | validated for estimation/planning | estimates, placement feasibility, transfer primitives, routing observations | multiple resource models; page-cache and staging peaks not reconciled |
| R5 adaptive execution | `execution_intel/`, `plan.rs`, `plan_compiler.rs`, `adaptive/`, `optimization_loop.rs` | validated | compiled plans, preflight, authorization, apply/observe/reconcile/promote | one plan at a time; no cross-planner arbitration; partial-failure transaction model limited |
| R6/R6.1 KV intelligence | `kv_intel/`, `kv_cache.rs`, `context_config.rs` | validated | formats, allocation estimates, unified/split KV, quality gates | no paged KV pool; no KV tier migration; dynamic sequence lifecycle absent |
| R7 core scheduler | `runtime_intel/scheduler.rs`, `inference_service.rs` | validated | lifecycle, admission, independent stopping, bounded batches | batch formed once per run; no running set, arrivals, removal or preemption |
| R8 residency/transfers | `runtime_intel/residency.rs`, `runtime_intel/io.rs`, `forgecore.rs`, `gpu_observability.rs` | partially implemented | capability matrix, transition ledger, dual budgets, transfer verification | no native reclaim/migration; static placement only; no end-to-end policy benefit proof |
| R9 streaming/out-of-core | `runtime_intel/streaming.rs`, `runtime_intel/io.rs`, `layer_read.rs`, `inference.rs`, `streaming_model.rs` | partially implemented | legacy 7B/1.5B out-of-core evidence; read/consume benchmark | no ForgeCore streaming; no GPU pipeline; no real compute overlap |

## 4. Existing "planner" inventory

The word "planner" currently covers several different responsibilities:

| Component | File | What it decides | Advisory or executable |
|---|---|---|---|
| `plan_model` | `plan.rs` | legacy memory plan under RAM budget | executable input to legacy engine |
| `PlanCompiler` | `plan_compiler.rs` | validates an `ExecutionPlan` into `RuntimeConfig` | executable |
| `ExecutionPlanCandidate` | `execution_candidate.rs` | compares candidate configurations | advisory |
| `AdaptivePlan` | `adaptive/` | candidate strategies, budget, compatibility | requires confirmation to apply |
| `RuntimeOrchestrator` | `orchestration.rs` | analyze/orchestrate/compile/activate | executable |
| `ResidencyPlanner` | `runtime_intel/residency.rs` | tier placement, transitions, eviction advice | advisory/partially apply |
| `plan_io_pipeline` / `plan_oversized` | `runtime_intel/io.rs` | I/O strategy and placement | advisory |
| `Scheduler` | `runtime_intel/scheduler.rs` | queue → one batch | executable |
| `UnifiedPlanner` | `runtime_intel/unified.rs` | residency + admission + I/O aggregation | advisory/partially executable |
| `PredictionPlanner` | `prediction_planner.rs` | predictive staging from profile | advisory; release not authorized |
| `optimization_loop` | `optimization_loop.rs` | profile-guided optimization recommendation | advisory |

**Finding:** R10 must not add a tenth independent planner. It must add a
composition and arbitration layer over these responsibilities, and retire or
wrap overlapping interfaces.

## 5. Conflict and duplication findings

### 5.1 Resource models

- `memory_intel::MemoryEstimate` / `MemoryPlan` — analytical model memory.
- `memory_hierarchy::PlacementModel` — tier placement and feasibility.
- `residency_plan::ResidencyPlan` — tier allocation and admission.
- `runtime_intel::residency::ResourceDescriptor` — live resource graph,
  capability, state, transitions.
- `runtime_intel::streaming::MovementRow` — movement support per resource.
- `forgecore::TensorStorageInfo` / `BufferMemory` — observed native buffers.

These use different identities, units and evidence classes. R10 needs one
global `ResourceId` namespace and explicit mapping adapters, without deleting
the domain views.

### 5.2 Capability registries

- `support.rs` — architecture/quantization execution support.
- `execution.rs` — device/backend capabilities.
- `runtime_intel::residency::CapabilityMatrix` — residency operations.
- `runtime_intel::streaming::MovementSupport` — movement directions.
- forgeCORE device/model/context capabilities.

They answer different questions but can disagree. R10 needs one operation
contract registry with derived views.

### 5.3 Persistence

`PerformanceProfileStore` already contains distinct domains:

- `records`, `hardware_profiles`, `model_profiles`, `calibration_runs`;
- `validation` (`ValidationRegistry`);
- `memory` (`MemoryRegistry`);
- `execution` (`ExecutionRegistry`);
- `kv` (`KvRegistry`);
- `runtime` (`RuntimeRegistry`).

R10 decisions need a new provenance domain, but must reuse the same versioned
store, corruption quarantine and bounded-collection rules.

### 5.4 Scheduling

`runtime_intel::scheduler::Scheduler::form_batch` selects from queued records
once, transitions them to `Selected`/`Preparing`, and returns a `BatchPlan`.
There is no `running` set or per-iteration re-scheduling. `scheduler_policy.rs`
contains a separate policy abstraction. `inference_service.rs` drives
multi-sequence probes. R10-E must unify these without breaking R7 semantics.

### 5.5 Authorization

`ApplicationPolicy` has four modes (`InspectOnly`, `RequireConfirmation`,
`Strict`, `BestEffort`). Authorization is a boolean decision with a reason.
There is no per-action class, no automatic-within-bounds category, no
cooldown/hysteresis, and no policy version persisted with the decision. R10
must extend rather than replace this lifecycle.

Additional R5 gaps found by source audit:

- `ApplicationState::ReconciliationRequired` and `Unsupported` are declared but
  no producer was found;
- there is no rollback state or rollback function; only bounded fallback;
- `CompiledExecutionPlan.memory_plan` is always `None` in the production
  constructor, so the R4 memory plan is not attached to R5;
- no in-tree end-to-end `execution apply` integration test was found; real
  validation is documented rather than encoded as a repeatable test.

### 5.6 Duplicate identity and plan types

| Duplication | Evidence | R10 consequence |
|---|---|---|
| Two `ModelProfile` types | `profiling.rs` vs `planner.rs` | model identity can diverge |
| Two `MachineProfile` types | `machine_profile.rs` vs `planner.rs` | hardware fingerprint lineages can diverge |
| Four execution-plan models | `execution_intel`, `adaptive`, `execution_candidate`, legacy `plan_persistence` | no single plan authority |
| Two `ResidencyPlan` types | `residency_plan.rs` vs `runtime_intel/residency.rs` | same name, different semantics |
| Three memory-tier enums | `memory_intel`, `runtime_intel`, `residency_plan` | tier mapping is manual |
| Three residency-state enums | `memory_intel`, `runtime_intel`, `resource_lifetime` | no shared state mapping |
| Two memory-category enums | `memory_hierarchy` vs `memory_ledger` | reports are not directly comparable |
| Multiple prediction/calibration lineages | R2 predictor vs residency prediction; R2/R3/TUI/hardware/runtime calibration | vocabulary collision and duplicated evidence |
| No default profile store path | `load_intelligence_store(None)` returns an empty store | persistence is opt-in per command; R10 needs a policy |
| `multi_gpu::plan_multi_gpu` has no CLI use | planner and execution accept different inputs | multi-GPU planning is not connected to execution |
| R8/R9 planner inputs assembled in CLI | `runtime_resources`, `runtime_tiers`, `runtime_working_set` | planners are not reusable library APIs and tiers are largely synthetic |
| `controlled_layer_streaming_supported` hardcoded false | `schedule run`, `io plan` | controlled ForgeCore streaming is explicitly not claimed |

## 6. Native and forgeCORE capability audit

### 6.1 Native pin: available at source

Inspected in `/home/neon/Documents/CODE LOCAL/forge/native/src`:

| Capability | Native API / evidence | Status |
|---|---|---|
| KV sequence remove | `llama_memory_seq_rm` (`include/llama.h:1164`) | available |
| KV sequence copy | `llama_memory_seq_cp` (`include/llama.h:1173`) | available |
| KV sequence keep/clear | `llama_memory_seq_keep`, `llama_memory_clear` | available |
| KV range add/div | `llama_memory_seq_add`, `llama_memory_seq_div` | available |
| Abort callback | `llama_set_abort_callback` (`include/llama.h:1437`) | available, **CPU-only** |
| Aborted-ubatch rollback | `src/llama-context.cpp:1955` removes memory entries from the aborted ubatch onward | CPU path only |
| Batch construction | `llama_batch_init`, `llama_batch_get_one` | available; immutable per call |
| Split modes | `LLAMA_SPLIT_MODE_NONE/LAYER/ROW/TENSOR` (`include/llama.h:199`) | available; tensor is experimental |
| Per-device tensors | `llama_model_params.devices`, `tensor_split` | available at load time |
| Static MoE CPU offload | `--cpu-moe`, `--n-cpu-moe` via tensor buffer overrides (`common/arg.cpp:2756`) | available as CLI/common helper, not as a model-param struct field |
| Dynamic expert movement | no API | absent |
| Dynamic weight/layer relocation | no API | absent |

The pin is from 2026-09-23 and includes `qwen4exp`
(`src/llama-arch.cpp:43`, `src/llama-model.cpp:417`).

### 6.2 forgeCORE exposure

| Capability | forgeCORE API | Executable by RAMforge today |
|---|---|---|
| Model load with devices/split/tensor split | `ModelOptions` (`model.rs:312`) | yes, static |
| Context creation with batch/ubatch/seq/KV types | `ContextOptions` (`context.rs:1773`) | yes |
| Decode a batch of independent sequences | `Context::decode` (`context.rs:2964`) | yes |
| KV sequence removal/copy/shift | `Memory::{remove_range,copy_seq,keep_seq,shift_positions}` (`memory.rs:179+`) | API present; not used by the R7 runner |
| Abort callback | only `forge-sys` carries the parameter; no `Context` setter found | **no** |
| Staging pending/commit/evict | `Context::{stage_layer_pending_cuda,commit_pending_cuda,evict_layer_cuda}` | yes, static/staged layers |
| Memory breakdown | `Context::memory_breakdown`, `Model::memory_breakdown` | yes |
| Expert routing observation | `ExpertRoutingOptions` + `routing_observations` | yes, read-only CPU |
| Expert movement | none | **no** |
| Dynamic multi-GPU re-split | none (split fixed at load) | **no** |

### 6.3 Native boundary conclusions

1. Iteration-level continuous batching is feasible at the decode boundary:
   rebuild a `Batch` each iteration with current sequences and positions. This
   needs no native change and no mid-decode mutation.
2. Safe cancellation can be built on the native abort callback and the
   automatic ubatch rollback, but the callback is CPU-only and forgeCORE does
   not expose it. In-flight CUDA interruption requires new native code. Until
   then, mid-decode interruption is blocked.
3. KV sequence removal is available and is the correct primitive for completed
   or cancelled sequences at iteration boundaries. The memory APIs require
   `&mut Context` and do not synchronize; on GPU the caller must synchronize
   before KV surgery.
4. Static MoE expert placement is feasible only if forgeCORE exposes tensor
   buffer overrides (or an equivalent). It is a load-time placement, not
   dynamic expert paging.
5. Dynamic weight/layer/tensor/KV-block/expert migration is not available at
   the pin. It must remain blocked.
6. Multi-GPU execution is API-possible and layer split has forgeCORE evidence
   on a two-GPU machine, but RAMforge has not validated it locally; tensor split
   is experimental and architecture-limited.
7. Staging is **boundary-based, whole-layer and CUDA-only**. A pending layer can
   be prepared while compute runs, but commit requires graph invalidation and
   quiescence. The native staging state reports
   `transfer_compute_overlap_supported = false`; measured overlap from
   `forge-staging` is staging-local, not a general compute/transfer contract.
8. `memory_breakdown` is an overlapping per-buffer-type/device snapshot, not a
   unique physical ledger, and it has no per-sequence KV breakdown. Staging
   buffers are not included.

## 7. The 177B exploratory model

Read-only inspection of
`/mnt/ssd-2tb/models/Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M`:

| Property | Value |
|---|---|
| Total size | 80,086,292,992 bytes (74.6 GiB) |
| Shards | 2 (44,775,849,152 + 35,310,443,840) |
| Tensors | 1,224 |
| Architecture | `qwen4exp` |
| Layers | 48 |
| Experts | 512 total, 10 routed + shared |
| Context | 262,144 |
| Embedding | 2,560 |
| Heads / KV heads | 24 / 2 |
| Vocab | 248,320 |
| Quantization | IQ2_S, IQ3_S, IQ4_NL, Q4_K, Q5_K, Q6_K, Q8_0, F32, F16, BF16 |
| Estimated active weight bytes | 32,577,233,920 (metadata arithmetic, not a working-set guarantee) |
| Largest tensor | `per_layer_token_embd.weight`, 28,800,138,240 bytes |
| License | Apache-2.0 (model card) |
| RAMforge execution | inspect/plan only; `forgecore_execution_supported=false` |

Why it is blocked:

- `support.rs` does not list `qwen4exp`; even if it did, the quantization gate
  rejects IQ2_S/IQ3_S/IQ4_NL for legacy execution.
- There is no expert movement API, so the 48.4 GB routed-expert payload cannot
  be streamed by RAMforge even though the model is sparse.
- The model card requires a native build at/after 2026-08-27; the pin is
  2026-09-23 and contains the architecture, but RAMforge has not validated
  execution, KV behavior, tokenizer or quality.

It is a future exploratory target, not an R10 acceptance test.

## 8. Audit conclusions for R10

1. R10 must start with contracts and a global ledger, not with new runtime
   behavior.
2. The planner must compose existing specialized proposals, not replace them.
3. The controller must extend the R5 lifecycle and R8 capability discipline.
4. Dynamic migration objectives must stay blocked until native evidence exists.
5. Iteration-level scheduling and static placement are the nearest executable
   wins.
6. Any claim of overlap, migration or multi-device benefit requires measured
   end-to-end evidence under quality gates.
