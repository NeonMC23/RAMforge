# RAMforge Development Roadmap

Status: canonical roadmap and persistent TODO
Last consolidated: 2026-12-06
Last R9 update: 2026-12-07
Native pin: `7fe450e19305b828c199d602c23a8337aaa1f03b`
forgeCORE: `a58f8d7`
Root forge: `1ff9cda`

This document is the single source of truth for RAMforge's current state,
development sequence, validated capabilities, remaining work, dependencies and
long-term engineering intent. It must remain usable by a new contributor
without access to historical conversations.

---

# 1. Project Vision and Engineering Principles

RAMforge is a local inference runtime focused on making large language models
usable under real memory, storage and hardware constraints. Its defining
direction is not merely "run a model", but:

- understand the model artifact, architecture and hardware;
- measure behavior instead of assuming it;
- plan execution around real host/device/storage limits;
- adapt selection to evidence, quality and workload;
- preserve correctness and resource safety under failure;
- explain what is planned, what was executed and what was observed;
- expand from inference into model engineering without losing runtime
  reliability.

## 1.1 Engineering principles

1. **Native truth over convenience.** forgeCORE and the pinned native substrate
   are authoritative for execution capabilities. RAMforge must not invent
   capabilities or bypass the abstraction boundary.
2. **Measure, then claim.** Analytical estimates, native allocations, observed
   residency and end-to-end performance are distinct evidence classes.
3. **Safety before sophistication.** Resource correctness, lifecycle integrity
   and failure isolation precede dynamic optimization.
4. **Quality is a gate, not a footnote.** Performance evidence from a
   quality-regressing configuration is not promotable.
5. **No hidden fallback.** Unsupported operations must fail explicitly or
   degrade through a documented, bounded path.
6. **Bounded systems.** Queues, caches, buffers, records and retries have
   explicit limits.
7. **Reproducibility.** Evidence records model, hardware, backend, context,
   settings, timestamps and provenance.
8. **One roadmap.** No parallel TODO lists or competing planning documents.
9. **No false dynamic movement.** Static placement, transfer primitives,
   advisory eviction and dynamic migration are different capabilities.
10. **Long-term maintainability.** Prefer explicit state machines, typed
    contracts, stable identities and versioned persistence.

## 1.2 Repository boundaries

- **forgeCORE** owns safe native abstractions, FFI/ABI boundaries, device and
  buffer primitives, staging/transfer primitives and native capability
  discovery.
- **RAMforge** owns orchestration, model/hardware intelligence, planning,
  scheduling, calibration, performance intelligence, quality validation,
  persistence, CLI and explainability.
- **Root forge** is the surrounding project repository and must not receive
  RAMforge code accidentally.
- **llama.cpp/ggml** remains the execution substrate through forgeCORE. RAMforge
  must not acquire direct llama.cpp or forge-sys dependencies.

---

# 2. Current Validated Project State

## 2.1 Milestone status

| Milestone | Status | Notes |
|---|---|---|
| R1 — Runtime architecture research | validated | Comparative runtime/native research |
| R2 — Performance intelligence | validated | Persistent evidence, prediction, confidence, planner |
| R3 / R3.1 — Onboarding and validation | validated | Model/hardware identity, scenarios, quality evidence |
| R4 — Unified memory and residency intelligence | validated | Memory snapshots, estimates, placement, transfers, MoE advisory |
| R5 — Adaptive execution | validated | Executable plans, preflight, authorization, apply/reconcile/promote |
| R6 / R6.1 — KV and context intelligence | validated | Formats, allocation, quality gates, unified/split KV, multi-prompt |
| R7 — Core scheduler stabilization | validated | Lifecycle, bounded batching, admission, independent stopping |
| R8 — Residency correction/stabilization | partially implemented | Supported/advisory scope corrected; native reclaim/migration absent |
| R9 — Oversized I/O | partially implemented | Legacy CPU out-of-core execution and evidence; ForgeCore streaming and VRAM paths blocked |
| R10 — Future runtime | deferred | Not started |

## 2.2 Current test and evidence baseline

At R8 correction close:

```text
cargo test --workspace
952 passed; 0 failed; 56 ignored
```

At R9 implementation:

```text
cargo test --workspace
963 passed; 0 failed; 59 ignored
```

R7-relevant ignored tests were executed and passed. R8 real transfers were
executed on the local RTX 3050. R9 access/movement models, bounded coordination
and genuine legacy CPU out-of-core runs are validated; ForgeCore controlled
weight streaming and VRAM out-of-core execution remain blocked.

Current local evidence references:

- R5: `docs/research/R5_ADAPTIVE_EXECUTION/`
- R6/R6.1: `docs/research/R6_ADVANCED_KV_CONTEXT_INTELLIGENCE/`,
  `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/`
- R7: `docs/research/R7_MULTI_SEQUENCE_CONTEXT_ORCHESTRATION/`,
  `docs/handoff/R7_CORRECTION_2026-12-06.md`
- R8: `docs/research/R8_ADAPTIVE_MEMORY_RESIDENCY/`,
  `docs/handoff/R8_CORRECTION_2026-12-06.md`
- R9: `docs/research/R9_OVERSIZED_MODEL_IO/`

## 2.3 Validated capabilities (must not be overstated)

- Real multi-sequence batched prefill/decode through forgeCORE.
- Independent per-request sampling, EOS, stop tokens, max length and context.
- Partial-failure isolation and bounded scheduler admission.
- Host/VRAM analytical admission and reservation release.
- R6.1 KV allocation/quality evidence with exact scope.
- Unified and split KV modeling and native validation.
- Static layer/KV placement observation and host/device KV split.
- Pinned/pageable H2D/D2H transfer primitives with verification.
- Bounded read pipeline and physical/logical I/O distinction.
- Static staged-layer execution through the existing forgeCORE path.
- Persistent versioned evidence with corruption quarantine.

## 2.4 Explicit non-capabilities

- No dynamic weight, layer, KV or expert migration.
- No native eviction/reclaim guarantee.
- No continuous batching or in-flight native interruption.
- No production multi-request daemon.
- No controlled CPU out-of-core streaming through ForgeCore.
- No full oversized-model inference execution evidence.
- No multi-GPU residency validation.
- No executable MoE expert movement.
- No semantic equivalence claim from lexical token comparison.
- No backend evidence transfer between CPU/CUDA/Vulkan without compatibility.

---

# 3. Active Development Sequence

1. **R9 — Controlled Streaming and Genuine Out-of-Core Execution** is the
   active milestone. The supported legacy CPU path and its evidence are
   implemented; ForgeCore streaming, VRAM out-of-core execution and dynamic
   movement remain blocked.
2. R9 must be followed by an R9 correction/stabilization campaign.
3. R10 remains deferred until R8 and R9 correction campaigns have reconciled
   their gaps.
4. R7.x hardening may proceed in parallel where it does not depend on R8/R9
   native reconciliation.
5. R7.next dynamic scheduling is blocked by forgeCORE/native execution
   contracts and must not be represented as current functionality.

The sequence is dependency-driven, not merely numerical.

---

# 4. R7 — Core Runtime and Scheduler

## R7-CORE — Core Stabilization

- **Status:** validated
- **Priority:** P0
- **Phase:** R7
- **Description:** Explicit request lifecycle, validation/isolation, bounded
  queues, policies, analytical dual admission, reservations, independent
  sampling/stopping, real batched execution and partial-failure isolation.
- **Rationale:** Provides the request/batch substrate for all later runtime
  work.
- **Dependencies:** R5 execution lifecycle, R6.1 KV evidence.
- **Acceptance:** 945+ tests at R7 close; real CPU/CUDA multi-sequence runs;
  batched/sequential greedy equivalence; reservation release; invalid-request
  and deadline isolation.
- **Evidence:** `docs/handoff/R7_CORRECTION_2026-12-06.md`,
  `docs/research/R7_MULTI_SEQUENCE_CONTEXT_ORCHESTRATION/`.
- **Blockers/limits:** synchronous bounded runner; no preemption, continuous
  batching or in-flight cancellation.
- **References:** R7 audit, stress and ignored-test documents.

## R7-HARDEN — Scheduler Hardening Phase

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Harden the validated scheduler for longer runs, weighted
  fairness, adaptive admission, reservation reconciliation and broader
  workload mixes.
- **Rationale:** R7 validation is bounded; long-running reliability and fairness
  need stronger evidence.
- **Dependencies:** R7-CORE; R8-FUT-01/02 for native accounting.
- **Acceptance:** aggregate acceptance defined by child objectives R7X-001..007.
- **Evidence required:** soak results, fairness traces, allocation-error
  distributions, failure-recovery tests.
- **Blockers/limits:** no production daemon scope.
- **References:** R7 stress report.

### R7X-001 — Long-duration scheduler soak testing

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Multi-hour bounded runs with repeated batches, arrivals,
  failures and persistence growth.
- **Rationale:** Current endurance is minutes, not a soak.
- **Dependencies:** R7-CORE.
- **Acceptance:** no leaked reservations/non-terminal records; bounded store
  and memory; stable latency percentiles over the defined run.
- **Evidence required:** time series, final store audit, failure counts.
- **Blockers/limits:** runtime cost; no native preemption.
- **References:** `STRESS_AND_ENDURANCE.md`.

### R7X-002 — Cost-aware weighted fair-share

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Weighted fairness accounting prompt/output cost, not only
  served count and priority.
- **Rationale:** Current fair-share is selection-level and approximate.
- **Dependencies:** R7-CORE.
- **Acceptance:** weighted share bounds and starvation bound under
  heterogeneous token budgets.
- **Evidence required:** policy comparison with per-request latency/fairness.
- **Blockers/limits:** fairness metric definition.
- **References:** R7 policy semantics.

### R7X-003 — Adaptive memory admission

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Update admission and headroom from observed allocations and
  prior allocation failures.
- **Rationale:** Analytical admission can over/underestimate native use.
- **Dependencies:** R7X-004, R8-FUT-01.
- **Acceptance:** no increase in allocation failures; no stale reservations;
  bounded overcommit policy.
- **Evidence required:** reconciliation error distribution and admission
  outcomes.
- **Blockers/limits:** hidden runtime buffers.
- **References:** R7 admission audit.

### R7X-004 — Reservation/actual reconciliation

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Compare per-request reservations with process/device memory
  at batch boundaries.
- **Rationale:** Reservations are analytical, not physical guarantees.
- **Dependencies:** R8-FUT-01/02.
- **Acceptance:** error distributions recorded per model/backend/placement;
  uncertainty visible.
- **Evidence required:** native observation reconciliation.
- **Blockers/limits:** native reporting granularity.
- **References:** R8 reconciliation audit.

### R7X-005 — Queue-wait and model-load accounting

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Separate submission, model-load, queue, prefill and decode
  time in scheduler reporting.
- **Rationale:** Current queue wait includes model-load time in CLI runs.
- **Dependencies:** R7-CORE.
- **Acceptance:** phase timestamps reconcile; no double counting.
- **Evidence required:** timestamp trace and latency report.
- **Blockers/limits:** none technical.
- **References:** R7 CLI contract.

### R7X-006 — Workload-mix and contention benchmarks

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.x
- **Description:** Evaluate policy behavior under mixed prompt lengths, token
  budgets, priorities, deadlines and concurrent CPU/GPU pressure.
- **Rationale:** Current workload matrix is narrow.
- **Dependencies:** R7-CORE, R7X-002.
- **Acceptance:** per-policy comparison with medians/dispersion and tail
  latency.
- **Evidence required:** raw workload files and results.
- **Blockers/limits:** machine time.
- **References:** R7 stress report.

### R7X-007 — Concurrent failure and recovery accounting

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Exercise multi-request failure, cancellation, panic recovery
  and persistence failure without losing terminal state.
- **Rationale:** R7 covers isolated failures, not broad concurrent failure.
- **Dependencies:** R7-CORE, CORE-FUT-01.
- **Acceptance:** every request terminal, reservations released, no cross-request
  corruption.
- **Evidence required:** failure-injection traces.
- **Blockers/limits:** safe native failure injection.
- **References:** R7 failure report.

## R7-NEXT — Advanced Dynamic Scheduler Phase

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Continuous batching, dynamic sequence lifecycle and safe
  native interruption.
- **Rationale:** Needed for sustained arrival streams and lower tail latency.
- **Dependencies:** R7-CORE, R7-HARDEN, safe forgeCORE execution contract.
- **Acceptance:** child objectives R7N-001..008.
- **Evidence required:** dynamic batch traces and output identity.
- **Blockers/limits:** native substrate cannot safely mutate/interrupt an active
  decode at the pin.
- **References:** R7 limitations.

### R7N-001 — Continuous batching

- **Status:** blocked
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Admit/remove sequences during an active decode loop.
- **Rationale:** Improves utilization under arrivals.
- **Dependencies:** R7N-008, R7N-004.
- **Acceptance:** per-request output identity/isolation under joins/removals.
- **Evidence required:** real native dynamic batch test.
- **Blockers/limits:** no validated native mid-batch mutation contract.
- **References:** R7 next-phase scope.

### R7N-002 — Safe native interruption

- **Status:** blocked
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Cooperative/backend-supported cancellation during decode.
- **Rationale:** Current cancellation stops only before native execution.
- **Dependencies:** forgeCORE native capability.
- **Acceptance:** no corrupted KV/state; measured cancellation latency.
- **Evidence required:** native interruption experiment.
- **Blockers/limits:** synchronous native decode cannot be safely interrupted.
- **References:** R7 cancellation boundaries.

### R7N-003 — Dynamic arrivals

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Queue and admit requests arriving while a batch runs.
- **Rationale:** Current scheduler forms batches from an existing queue only.
- **Dependencies:** R7N-001.
- **Acceptance:** bounded latency/fairness under arrivals.
- **Evidence required:** arrival-stream benchmark.
- **Blockers/limits:** continuous batching.
- **References:** R7 architecture.

### R7N-004 — Independent sequence removal

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Remove completed/cancelled sequences without ending the batch.
- **Rationale:** Prevents completed work from wasting decode slots.
- **Dependencies:** R7N-001, KV sequence lifecycle.
- **Acceptance:** remaining outputs identical; KV release verified.
- **Evidence required:** native sequence surgery test.
- **Blockers/limits:** no validated active-decode sequence removal.
- **References:** R7/R6.1 sequence model.

### R7N-005 — Dynamic batch reconstruction

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Rebuild batch membership after completion, cancellation or
  priority change.
- **Rationale:** Static batch membership limits utilization.
- **Dependencies:** R7N-001/003/004.
- **Acceptance:** deterministic membership and no request duplication/loss.
- **Evidence required:** transition trace.
- **Blockers/limits:** native dynamic batching.
- **References:** scheduler hardening.

### R7N-006 — Scheduler-aware KV allocation/release

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Couple sequence admission/removal to KV allocation/free.
- **Rationale:** Prevents stale or overlapping KV ownership.
- **Dependencies:** R7N-004, R8 active-KV protection.
- **Acceptance:** KV accounting balances across dynamic lifecycle.
- **Evidence required:** native KV observation.
- **Blockers/limits:** no dynamic KV release contract.
- **References:** R6.1 KV model.

### R7N-007 — Dynamic sequence admission and context management

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Admit sequences with different remaining context and reserve
  capacity safely.
- **Rationale:** Static sequence count wastes context capacity.
- **Dependencies:** R7N-001, R7X-003.
- **Acceptance:** context exhaustion isolated; no overcommit.
- **Evidence required:** mixed-context dynamic workload.
- **Blockers/limits:** native dynamic context management.
- **References:** R6.1 context budgets.

### R7N-008 — Safe native execution-boundary contract

- **Status:** blocked
- **Priority:** P0
- **Phase:** R7.next
- **Description:** Define explicit forgeCORE/native contracts for mutation,
  interruption, synchronization and ownership at decode boundaries.
- **Rationale:** All advanced scheduler features depend on it.
- **Dependencies:** forgeCORE design and native evidence.
- **Acceptance:** documented API and tests for allowed operations.
- **Evidence required:** native source/runtime proof.
- **Blockers/limits:** pinned native substrate lacks the contract.
- **References:** forgeCORE boundary.

---

# 5. R8 — Residency, Transfers and Resource Planning

## R8-CORE — Adaptive Memory & Residency Scheduling

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Unified resource/tier model, capability contracts, residency
  planning, transition ledger, transfer measurements, persistence and R7
  integration.
- **Rationale:** Provides the memory-safety foundation for streaming and
  multi-device work.
- **Dependencies:** R4, R6.1, R7.
- **Acceptance:** R8-001..014 and R8-FUT objectives.
- **Evidence:** `docs/handoff/R8_CORRECTION_2026-12-06.md`,
  `docs/research/R8_ADAPTIVE_MEMORY_RESIDENCY/`.
- **Blockers/limits:** no native reclaim, dynamic migration, multi-GPU or
  end-to-end policy proof.
- **References:** R8 audit and roadmap entries.

### R8-001 — Unified resource model

- **Status:** validated
- **Priority:** P0
- **Phase:** R8
- **Description:** Weights, layers, tensors, KV, prefix, experts, scratch,
  staging and I/O buffers with identity, size, tier, state, activity and
  reconstructability.
- **Rationale:** Consistent accounting across planners.
- **Dependencies:** R4/R6.1.
- **Acceptance:** no double counting; active/pinned protection; tests.
- **Evidence:** residency unit tests, R8 audit.
- **Blockers/limits:** GGUF-name-derived resource graph.
- **References:** `runtime_intel::residency`.

### R8-002 — Dual host/VRAM budget enforcement

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Simultaneous host/VRAM constraints including KV, scratch,
  staging, headroom and concurrent requests.
- **Rationale:** Fitting one tier can exceed the other.
- **Dependencies:** R8-001, R7 admission.
- **Acceptance:** infeasible plans rejected; boundary/overflow tests.
- **Evidence:** planner feasibility, CLI budget tests.
- **Blockers/limits:** staging peak and native reconciliation.
- **References:** R8 dual-budget report.

### R8-003 — Capability contracts

- **Status:** validated
- **Priority:** P0
- **Phase:** R8
- **Description:** Static placement, KV creation placement, page release,
  staging, transfers, dynamic movement and prefix-state classification.
- **Rationale:** Prevent advisory features being executed.
- **Dependencies:** pinned native audit.
- **Acceptance:** capability matrix tests; unsupported transition rejection.
- **Evidence:** `CapabilityMatrix::pinned`, ledger tests.
- **Blockers/limits:** pinned native limitations.
- **References:** `residency.rs`.

### R8-004 — Residency planner objectives

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R8
- **Description:** Latency, throughput, memory, transfer, feasibility and
  balanced objectives with distinct heuristics.
- **Rationale:** Prior objectives were effectively identical.
- **Dependencies:** R8-001/002.
- **Acceptance:** objective-specific decisions and infeasibility reasons.
- **Evidence:** objective unit tests.
- **Blockers/limits:** no end-to-end policy performance proof.
- **References:** R8 dual-budget/eviction report.

### R8-005 — Eviction safety

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Only inactive, unpinned, reconstructable scratch/staging/
  I/O/prefix resources may be considered for eviction.
- **Rationale:** Unsafe eviction destroys active execution state.
- **Dependencies:** R8-001/003.
- **Acceptance:** active KV/weights/layers/experts/transfers/pinned protected.
- **Evidence:** eviction unit tests.
- **Blockers/limits:** no native reclaim proof.
- **References:** R8 eviction audit.

### R8-006 — Transition lifecycle

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Capability-aware begin/complete/fail/cancel with active,
  pinned and resident-state validation.
- **Rationale:** False residency is a safety defect.
- **Dependencies:** R8-003.
- **Acceptance:** invalid/duplicate/unsupported transitions rejected; failure
  recorded.
- **Evidence:** ledger tests and transfer CLI.
- **Blockers/limits:** ledger does not own native resources.
- **References:** `TransitionLedger`.

### R8-007 — Transfer and pinned-memory correctness

- **Status:** validated
- **Priority:** P0
- **Phase:** R8
- **Description:** Explicit H2D/D2H transfers with waits, byte verification,
  buffer lifetime safety and warmup.
- **Rationale:** Transfer correctness is prerequisite for any streaming.
- **Dependencies:** forge-staging.
- **Acceptance:** pinned/pageable, both directions, verified sizes; no early
  reuse.
- **Evidence:** 64 MiB × 3, 3 warmup; pinned 12.73 GB/s, pageable 8.94 GB/s.
- **Blockers/limits:** microbenchmark is not inference throughput.
- **References:** R8 transfer report.

### R8-008 — Native allocation reconciliation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R8
- **Description:** Compare planner/reservation estimates with native allocation
  observations.
- **Rationale:** Analytical plans can diverge from native reality.
- **Dependencies:** R8-002, R6.1 allocation evidence.
- **Acceptance:** error distributions for host/device and uncertainty recorded.
- **Evidence:** KV estimate vs native 0 bps on Qwen2.5-1.5B context 512 F16.
- **Blockers/limits:** full host/device reconciliation absent.
- **References:** R8 reconciliation evidence.

### R8-009 — R7 scheduler integration

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Active KV protection, shared accounting and infeasible
  residency blocking batch admission.
- **Rationale:** Independent schedulers can make contradictory decisions.
- **Dependencies:** R7-CORE, R8-001/002.
- **Acceptance:** R7 regressions pass; no double count; active resources safe.
- **Evidence:** UnifiedPlanner infeasibility test; R7 suite.
- **Blockers/limits:** no shared per-request native reservation ledger.
- **References:** R8 integration report.

### R8-010 — MoE residency

- **Status:** blocked
- **Priority:** P2
- **Phase:** R8
- **Description:** Expert load/unload and prefetch.
- **Rationale:** Potential working-set reduction for MoE models.
- **Dependencies:** native expert transfer API.
- **Acceptance:** verified expert bytes and routing correctness.
- **Evidence:** advisory metadata only (64 experts/6 used for DeepSeek-Coder-V2-Lite).
- **Blockers/limits:** pinned substrate has no expert movement API.
- **References:** `moe_residency_advice`.

### R8-011 — Dynamic weight/KV movement

- **Status:** rejected
- **Priority:** P2
- **Phase:** R8
- **Description:** Runtime relocation of weights or KV.
- **Rationale:** Would enable adaptive residency but requires safe native APIs.
- **Dependencies:** new native capability and ownership contract.
- **Acceptance:** safe move, synchronization, rollback and measured benefit.
- **Evidence:** none; no native API at pin.
- **Blockers/limits:** rejected under current substrate; rc-open only with new
  native evidence.
- **References:** R4/R8 capability audit.

### R8-012 — Multi-device residency

- **Status:** planned
- **Priority:** P2
- **Phase:** R8-FUT
- **Description:** Multi-GPU placement, per-device budgets and transfers.
- **Rationale:** Current validation is single-GPU.
- **Dependencies:** R8-002/007/008, R8-FUT-05.
- **Acceptance:** per-device accounting and measured execution.
- **Evidence required:** real multi-GPU measurements.
- **Blockers/limits:** hardware/toolchain availability.
- **References:** hardware expansion.

### R8-013 — End-to-end residency impact

- **Status:** planned
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** Compare residency policies against resident/hybrid baselines.
- **Rationale:** Transfer speed is not inference improvement.
- **Dependencies:** R8-004/007/009, R8-FUT-04.
- **Acceptance:** TTFT, prefill, decode, total latency, memory and quality under
  identical workloads.
- **Evidence required:** real benchmarks with quality gates.
- **Blockers/limits:** no current end-to-end policy evidence.
- **References:** R8 benchmark roadmap.

### R8-014 — Residency persistence

- **Status:** validated
- **Priority:** P2
- **Phase:** R8
- **Description:** Bounded plan/run evidence with schema and corruption
  quarantine.
- **Rationale:** Reproducibility and provenance.
- **Dependencies:** R2 store.
- **Acceptance:** plan/transfer records round-trip; legacy stores load.
- **Evidence:** runtime registry tests, plan persistence.
- **Blockers/limits:** history is not current residency.
- **References:** `runtime.residency_plans`.

## R8 Future Objectives

### R8-FUT-01 — Complete Memory Reconciliation

- **Status:** planned
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** Reconcile predicted host/VRAM use with actual native
  allocations and runtime observations, including phase-specific peaks.
- **Rationale:** Analytical estimates cannot guarantee physical safety.
- **Dependencies:** R8-008, R7X-004.
- **Acceptance:** error bounds across models, contexts, backends and placement;
  uncertainty surfaced in plans.
- **Evidence required:** native snapshots vs predictions.
- **Blockers/limits:** reporting granularity and hidden buffers.
- **References:** R8-008.

### R8-FUT-02 — Staging Memory Accounting

- **Status:** planned
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** Account for pinned memory, staging buffers, temporary
  transfer buffers, source+destination coexistence and transition peaks.
- **Rationale:** Transfers can transiently exceed steady-state budgets.
- **Dependencies:** R8-007, R8-FUT-01.
- **Acceptance:** admission/budget includes transition peak without double
  counting.
- **Evidence required:** measured peak staging memory during transfer.
- **Blockers/limits:** native buffer visibility.
- **References:** R8 transfer audit.

### R8-FUT-03 — Native Eviction and Reclamation

- **Status:** blocked
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** Prove supported eviction operations actually release native
  resources and make capacity available.
- **Rationale:** Advisory eviction is not reclamation.
- **Dependencies:** native release API and observability.
- **Acceptance:** before/after native allocation evidence; failed/partial/delayed
  reclaim tracked.
- **Evidence required:** native reclaim experiment.
- **Blockers/limits:** no safe native reclamation contract at pin.
- **References:** R8-005.

### R8-FUT-04 — Residency Strategy Benchmarking

- **Status:** planned
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** End-to-end comparison of residency strategies.
- **Rationale:** Planner choices must prove user-visible benefit.
- **Dependencies:** R8-013, R9-E.
- **Acceptance:** TTFT, prefill, decode, total latency, transfer overhead,
  memory pressure and quality measured under identical workloads.
- **Evidence required:** repeated baselines and policy runs.
- **Blockers/limits:** test time and stable workloads.
- **References:** R8-013.

### R8-FUT-05 — Multi-GPU Residency

- **Status:** planned
- **Priority:** P2
- **Phase:** R8-FUT
- **Description:** Per-device capacity, topology, bandwidth, transfer cost and
  placement.
- **Rationale:** Single-GPU planning cannot generalize.
- **Dependencies:** R8-012, HW-001.
- **Acceptance:** real multi-GPU execution and accounting.
- **Evidence required:** multi-device benchmark.
- **Blockers/limits:** hardware availability.
- **References:** R8-012.

### R8-FUT-06 — Executable MoE Residency

- **Status:** blocked
- **Priority:** P2
- **Phase:** R8-FUT
- **Description:** Move from advisory expert working set to real expert-aware
  loading/unloading.
- **Rationale:** MoE working sets can dominate model size.
- **Dependencies:** native expert visibility/transfer, real routing evidence.
- **Acceptance:** verified expert bytes/load/unload and quality preservation.
- **Evidence required:** real MoE execution, not synthetic routing.
- **Blockers/limits:** no native expert movement API.
- **References:** R8-010.

### R8-FUT-07 — Dynamic Resource Migration

- **Status:** blocked
- **Priority:** P2
- **Phase:** R8-FUT
- **Description:** Safe runtime movement of weights, layers, KV blocks or
  experts between tiers.
- **Rationale:** Long-term adaptive residency.
- **Dependencies:** new native capabilities, ownership, synchronization,
  rollback and performance validation.
- **Acceptance:** demonstrably safe and beneficial migration.
- **Evidence required:** native capability proof and end-to-end benchmark.
- **Blockers/limits:** substrate lacks safe migration; do not simulate.
- **References:** R8-011.

---

# 6. R9 — Controlled Streaming and Genuine Out-of-Core Execution

R9 is the active milestone. The legacy CPU engine has genuine out-of-core
evidence; ForgeCore still provides mmap/demand-paged loading rather than
controlled weight streaming, so no ForgeCore out-of-core claim is made.

## R9-A — Controlled Model Streaming

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9
- **Description:** Distinguish mmap, ordinary reads, page cache, prefetch and
  controlled streaming; implement bounded, observable reads.
- **Rationale:** Current primitives are not a streaming runtime.
- **Dependencies:** R8-FUT-01/02.
- **Acceptance:** know what/when/how much is read; measured bandwidth/read
  amplification/page faults where possible; cancellation/errors handled.
- **Evidence required:** controlled cold/warm I/O traces and stream execution.
- **Evidence:** R9 access-mechanism taxonomy, movement matrix, legacy CPU
  layer-streaming plan and evidence records, bounded read/consume pipeline with
  cancellation and injected failure, warm/cold read traces in
  `docs/research/R9_OVERSIZED_MODEL_IO`.
- **Blockers/limits:** no controlled CPU/GPU weight streaming through
  ForgeCore; the legacy CPU engine is the only validated controlled path;
  model reads are profiled but cannot be cancelled mid-layer.
- **References:** R9 README, I/O primitives.

## R9-B — Out-of-Core Inference

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9
- **Description:** Run real inference when working set exceeds RAM/VRAM.
- **Rationale:** The core R9 objective.
- **Dependencies:** R9-A, R9-C, R9-D.
- **Acceptance:** real model execution, resource accounting, failure handling,
  baseline comparison and quality validation.
- **Evidence required:** end-to-end oversized-model run.
- **Evidence:** Qwen2.5-7B Q4_K_M (4,677,120,000 bytes) executed under a 2 GiB
  managed budget with 1.99 GiB managed peak, and produced output identical to
  the 6 GiB resident run. A 1.5B model executed under 512 MiB. Raw records in
  `docs/research/R9_OVERSIZED_MODEL_IO/results`.
- **Blockers/limits:** valid only in the legacy CPU engine and only beyond host
  RAM; no VRAM out-of-core execution; repeated per-token layer reads make it
  slow; 32B model planned but not executed.
- **References:** R9-002.

## R9-C — I/O and Execution Coordination

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9
- **Description:** Coordinate reads, staging, pinned memory, H2D, compute,
  layer/tensor consumption, prefetch and release.
- **Rationale:** Asynchronous APIs do not prove overlap.
- **Dependencies:** R8-007, R9-A.
- **Acceptance:** measured overlap, buffer ownership, backpressure and failure
  recovery.
- **Evidence required:** serial vs pipelined comparison.
- **Evidence:** `ramforge io overlap` measures serial and bounded pipelined
  read/consume runs with recycled buffers, peak in-flight bytes, cancellation
  and injected failure tests. Staged-layer reports still show no
  transfer/compute overlap.
- **Blockers/limits:** no model-compute/read overlap; the coordination consumer
  is synthetic work; staged layers report no transfer/compute overlap.
- **References:** R9 staged-layer evidence.

## R9-D — Dynamic Residency Foundations

- **Status:** blocked
- **Priority:** P1
- **Phase:** R9
- **Description:** Determine which resources can safely move at runtime.
- **Rationale:** Avoid inventing dynamic movement.
- **Dependencies:** R8-FUT-07, forgeCORE capability.
- **Acceptance:** per-resource native operation, synchronization, rollback and
  measured benefit.
- **Evidence required:** native capability proof.
- **Evidence:** per-resource movement matrix records which directions are
  validated, static-only, advisory, unsupported or require context
  reconstruction at the pin.
- **Blockers/limits:** no safe weight/KV/expert migration at pin.
- **References:** R8-011.

## R9-E — End-to-End Validation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9
- **Description:** Validate storage→RAM→VRAM→execution with throughput, latency,
  quality, memory/transfer peaks and failure recovery.
- **Rationale:** A useful out-of-core runtime, not primitives.
- **Dependencies:** R9-A/B/C/D, QUAL objectives.
- **Acceptance:** full pipeline evidence and comparison against best existing
  baseline.
- **Evidence required:** raw end-to-end results.
- **Evidence:** storage→RAM→CPU execution validated for 7B under 2 GiB with
  quality equality against a resident baseline, managed/RSS peaks and
  logical/physical read counts. Failure and cancellation are tested in the
  coordination pipeline, not in mid-model execution.
- **Blockers/limits:** no storage→VRAM→execution pipeline; R9-C model overlap
  absent; R9-D dynamic movement blocked.
- **References:** R9 final report.

## R9 Legacy Work-Item Registry

These IDs are retained for continuity and are subordinate to R9-A..E.

### R9-001 — Controlled CPU out-of-core streaming through ForgeCore

- **Status:** blocked
- **Priority:** P1
- **Phase:** R9 legacy
- **Description:** Controlled CPU layer/data streaming through ForgeCore.
- **Rationale:** Required for true out-of-core inference.
- **Dependencies:** R8-FUT-01/02, R9-A.
- **Acceptance:** bounded observable streaming with recovery.
- **Evidence required:** native streaming path.
- **Blockers/limits:** no safe path at pin.
- **References:** R9-A/R9-D.

### R9-002 — Full oversized model execution

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9 legacy
- **Description:** Real inference beyond RAM/VRAM.
- **Rationale:** R9 goal.
- **Dependencies:** R9-A/B/C/D.
- **Acceptance:** end-to-end oversized run.
- **Evidence required:** real measurement.
- **Evidence:** legacy CPU 7B execution under a 2 GiB managed budget; 1.5B
  execution under 512 MiB.
- **Blockers/limits:** host-RAM overcommit only; no VRAM out-of-core run.
- **References:** R9-B.

### R9-003 — Read/compute overlap validation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9 legacy
- **Description:** Prove actual I/O/compute overlap.
- **Rationale:** Async APIs are not proof.
- **Dependencies:** R9-C.
- **Acceptance:** serial vs pipelined comparison.
- **Evidence required:** pipeline trace.
- **Evidence:** serial vs bounded pipelined read/consume runs with buffer
  counts, in-flight peaks, cancellation and injected failure.
- **Blockers/limits:** consumer is synthetic; no model-compute overlap.
- **References:** R9-C.

### R9-004 — Dual host+VRAM I/O planning

- **Status:** planned
- **Priority:** P1
- **Phase:** R9 legacy
- **Description:** I/O planning under simultaneous host/VRAM budgets.
- **Rationale:** Staging can transiently overcommit.
- **Dependencies:** R8-FUT-02.
- **Acceptance:** feasible plan with transition peaks.
- **Evidence required:** budget tests.
- **Blockers/limits:** staging accounting.
- **References:** R9-A/R9-E.

### R9-005 — Cache eviction/control experiments

- **Status:** deferred
- **Priority:** P2
- **Phase:** R9 legacy
- **Description:** Controlled page-cache experiments.
- **Rationale:** Understand cache effects.
- **Dependencies:** R9-A.
- **Acceptance:** reproducible warm/cold methodology.
- **Evidence required:** experiment.
- **Blockers/limits:** no destructive cache control.
- **References:** R9-A.

### R9-006 — Expert I/O

- **Status:** blocked
- **Priority:** P2
- **Phase:** R9 legacy
- **Description:** Expert-level storage/transfer.
- **Rationale:** MoE out-of-core.
- **Dependencies:** R8-FUT-06.
- **Acceptance:** real expert I/O evidence.
- **Evidence required:** MoE execution.
- **Blockers/limits:** no expert API.
- **References:** R8-FUT-06.

### R9-007 — Vulkan I/O validation

- **Status:** planned
- **Priority:** P2
- **Phase:** R9 legacy
- **Description:** Validate I/O/placement on Vulkan.
- **Rationale:** Backend coverage.
- **Dependencies:** HW-004.
- **Acceptance:** real Vulkan measurement.
- **Evidence required:** backend tests.
- **Blockers/limits:** toolchain.
- **References:** R9-C/HW-004.

---

# 7. R10 — Future Runtime and Execution Capabilities

R10 is deferred until R8 and R9 correction campaigns.

### R10-001 — Advanced dynamic residency

- **Status:** planned
- **Priority:** P2
- **Phase:** R10
- **Description:** Integrate safe dynamic movement into runtime policy.
- **Rationale:** Long-term adaptive execution.
- **Dependencies:** R8-FUT-07, R9-D.
- **Acceptance:** safe, measured migration benefit.
- **Evidence required:** end-to-end dynamic workload.
- **Blockers/limits:** native capability.
- **References:** R8/R9.

### R10-002 — Multi-GPU execution and placement

- **Status:** planned
- **Priority:** P2
- **Phase:** R10
- **Description:** Multi-GPU inference, placement and transfer.
- **Rationale:** Scale and capacity.
- **Dependencies:** R8-FUT-05/HW-001.
- **Acceptance:** real multi-GPU inference and accounting.
- **Evidence required:** hardware measurements.
- **Blockers/limits:** hardware.
- **References:** R8-012.

### R10-003 — Real MoE expert-aware execution

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10
- **Description:** Expert-aware execution/residency.
- **Rationale:** Large MoE feasibility.
- **Dependencies:** R8-FUT-06.
- **Acceptance:** real routing and expert residency evidence.
- **Evidence required:** real MoE model.
- **Blockers/limits:** native expert APIs.
- **References:** R8-010.

### R10-004 — Continuous batching and native interruption integration

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10
- **Description:** Integrate R7.next capabilities.
- **Rationale:** Production arrival streams.
- **Dependencies:** R7N-001..008.
- **Acceptance:** dynamic batch correctness and cancellation.
- **Evidence required:** real dynamic scheduler.
- **Blockers/limits:** native execution contract.
- **References:** R7.next.

### R10-005 — Advanced I/O scheduling

- **Status:** planned
- **Priority:** P2
- **Phase:** R10
- **Description:** Runtime-aware read/transfer/compute scheduling.
- **Rationale:** Storage becomes part of the execution pipeline.
- **Dependencies:** R9-C/E.
- **Acceptance:** measured overlap and priority/failure behavior.
- **Evidence required:** pipeline benchmark.
- **Blockers/limits:** R9.
- **References:** R9.

### R10-006 — Runtime-aware storage hierarchy and caching

- **Status:** planned
- **Priority:** P2
- **Phase:** R10
- **Description:** Cache/policy across NVMe/SSD/HDD/host/device.
- **Rationale:** Model data placement and reuse.
- **Dependencies:** R9-A/C, R8 tiers.
- **Acceptance:** cache hit/eviction evidence and workload benefit.
- **Evidence required:** storage hierarchy experiments.
- **Blockers/limits:** R9.
- **References:** R9.

### R10-007 — Cross-model/hardware performance intelligence

- **Status:** planned
- **Priority:** P2
- **Phase:** R10
- **Description:** Scale evidence and prediction across models and machines.
- **Rationale:** Persistent intelligence is a core differentiator.
- **Dependencies:** PERF-FUT-01..12.
- **Acceptance:** compatibility-aware evidence and calibrated uncertainty.
- **Evidence required:** multi-machine dataset.
- **Blockers/limits:** data availability.
- **References:** R2.

### R10-008 — Workload-aware adaptive execution

- **Status:** planned
- **Priority:** P3
- **Phase:** R10
- **Description:** Dynamically adapt scheduling, residency, I/O and model
  selection to workload.
- **Rationale:** Unified runtime optimization.
- **Dependencies:** R7/R8/R9/R10-001..007.
- **Acceptance:** measurable improvement without quality/resource regressions.
- **Evidence required:** end-to-end adaptive runs.
- **Blockers/limits:** foundation maturity.
- **References:** R10 vision.

---

# 8. Cross-Cutting Runtime and Reliability Objectives

### CORE-FUT-01 — Runtime Resource Invariants

- **Status:** planned
- **Priority:** P0
- **Phase:** Cross-cutting
- **Description:** Invariants for success, failure, cancellation, timeout, panic,
  partial execution and cleanup.
- **Rationale:** Prevent silent leaks/corruption.
- **Dependencies:** R7/R8/R9.
- **Acceptance:** property/invariant tests and failure injection.
- **Evidence required:** audit + tests.
- **Blockers/limits:** complex native failure paths.
- **References:** R7/R8 audits.

### CORE-FUT-02 — Long-Running Runtime Reliability

- **Status:** planned
- **Priority:** P1
- **Phase:** Cross-cutting
- **Description:** Prolonged sessions, repeated load/unload, memory pressure,
  concurrent work and recovery.
- **Rationale:** Local runtime must be stable.
- **Dependencies:** R7X-001, R8-FUT-01.
- **Acceptance:** soak results with bounded memory/evidence.
- **Evidence required:** long run.
- **Blockers/limits:** time.
- **References:** R7/R8.

### CORE-FUT-03 — Capability-Driven Execution

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** Cross-cutting
- **Description:** Discovery→planning→authorization→execution→observed
  completion for every advertised operation.
- **Rationale:** Prevent false capability claims.
- **Dependencies:** R8-003.
- **Acceptance:** no executable path without verified capability.
- **Evidence required:** capability contract tests.
- **Blockers/limits:** incomplete native observability.
- **References:** R8 capability matrix.

### CORE-FUT-04 — Unified Lifecycle and Recovery

- **Status:** planned
- **Priority:** P1
- **Phase:** Cross-cutting
- **Description:** Ownership/recovery across requests, batches, models, KV,
  transitions, transfers and persistence.
- **Rationale:** Consistent failure semantics.
- **Dependencies:** CORE-FUT-01.
- **Acceptance:** documented state machines and recovery tests.
- **Evidence required:** lifecycle audit.
- **Blockers/limits:** no native transaction boundary.
- **References:** R7/R8.

### CORE-FUT-05 — Resource Contention Intelligence

- **Status:** planned
- **Priority:** P2
- **Phase:** Cross-cutting
- **Description:** Contention across CPU/GPU/RAM/VRAM/storage/concurrent work.
- **Rationale:** Local systems are shared and noisy.
- **Dependencies:** PERF-FUT.
- **Acceptance:** measured contention model and adaptive policy.
- **Evidence required:** contention benchmarks.
- **Blockers/limits:** measurement.
- **References:** R1/R2.

### CORE-FUT-06 — Observability and Diagnostics

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Cross-cutting
- **Description:** Explain scheduling, residency, transfer, execution and
  failures without confusing estimates/measurements.
- **Rationale:** Trust and debuggability.
- **Dependencies:** R7/R8.
- **Acceptance:** evidence classes explicit in CLI/JSON.
- **Evidence required:** contract audit.
- **Blockers/limits:** missing native fields.
- **References:** R7/R8 CLI docs.

---

# 9. Performance Intelligence and Adaptive Planning

### PERF-FUT-01 — Multi-machine performance evidence

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Evidence from multiple machines with hardware identity.
- **Rationale:** Generalization.
- **Dependencies:** R2.
- **Acceptance:** compatibility-aware dataset.
- **Evidence required:** multi-machine runs.
- **Blockers/limits:** hardware access.
- **References:** R2.

### PERF-FUT-02 — Cross-hardware compatibility and transfer validation

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Determine when evidence transfers between GPUs/backends.
- **Rationale:** CPU/CUDA/Vulkan are not interchangeable.
- **Dependencies:** HW objectives.
- **Acceptance:** compatibility model validated.
- **Evidence required:** cross-device comparisons.
- **Blockers/limits:** hardware.
- **References:** R2.

### PERF-FUT-03 — Cross-architecture prediction validation

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Validate predictors across model families.
- **Rationale:** Avoid Qwen-only conclusions.
- **Dependencies:** model inventory.
- **Acceptance:** error bounds per family.
- **Evidence required:** benchmarks.
- **Blockers/limits:** local models.
- **References:** R2.

### PERF-FUT-04 — Multi-device performance identity

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Identity/evidence for multi-device execution.
- **Rationale:** Multi-GPU needs distinct records.
- **Dependencies:** R8-FUT-05.
- **Acceptance:** no cross-device evidence leakage.
- **Evidence required:** multi-GPU.
- **Blockers/limits:** hardware.
- **References:** R2/R8.

### PERF-FUT-05 — Confidence and uncertainty calibration

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Improve intervals/abstention/coverage.
- **Rationale:** Prediction trust.
- **Dependencies:** R2.
- **Acceptance:** calibrated coverage.
- **Evidence required:** held-out validation.
- **Blockers/limits:** sample count.
- **References:** R2.

### PERF-FUT-06 — Active calibration value-of-information

- **Status:** planned
- **Priority:** P2
- **Phase:** R10+
- **Description:** Choose calibration measurements by expected information gain.
- **Rationale:** Reduce calibration cost.
- **Dependencies:** PERF-FUT-05.
- **Acceptance:** improved confidence per measurement.
- **Evidence required:** experiments.
- **Blockers/limits:** cost model.
- **References:** R2/R5.

### PERF-FUT-07 — Energy measurement and prediction

- **Status:** planned
- **Priority:** P2
- **Phase:** R10+
- **Description:** Measure/predict energy when hardware exposes it.
- **Rationale:** Local efficiency.
- **Dependencies:** telemetry.
- **Acceptance:** provenance and accuracy.
- **Evidence required:** power measurements.
- **Blockers/limits:** sensor availability.
- **References:** R1/R2.

### PERF-FUT-08 — Complete latency prediction

- **Status:** planned
- **Priority:** P2
- **Phase:** R10+
- **Description:** TTFT, prefill, decode, queueing and end-to-end.
- **Rationale:** User-visible latency.
- **Dependencies:** R7X-005, PERF-FUT-05.
- **Acceptance:** metric-specific intervals.
- **Evidence required:** workload benchmarks.
- **Blockers/limits:** queue dynamics.
- **References:** R2/R7.

### PERF-FUT-09 — Online observation with user-controlled policies

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Explicit opt-in observation/calibration policies.
- **Rationale:** Evidence freshness without hidden behavior.
- **Dependencies:** R2.
- **Acceptance:** no background daemon; policy visible.
- **Evidence required:** policy tests.
- **Blockers/limits:** user controls.
- **References:** R2.

### PERF-FUT-10 — Resource-estimate validation

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Validate model/KV/scratch estimates across architectures.
- **Rationale:** Planning depends on estimates.
- **Dependencies:** R8-FUT-01.
- **Acceptance:** error distributions.
- **Evidence required:** native comparisons.
- **Blockers/limits:** metadata gaps.
- **References:** R4/R6.1/R8.

### PERF-FUT-11 — Workload-aware plan selection

- **Status:** planned
- **Priority:** P2
- **Phase:** R10+
- **Description:** Choose plans by workload, not only peak throughput.
- **Rationale:** Different workloads need different trade-offs.
- **Dependencies:** R5/R7.
- **Acceptance:** workload-conditioned selection.
- **Evidence required:** scenario benchmarks.
- **Blockers/limits:** workload model.
- **References:** R5/R7.

### PERF-FUT-12 — Evidence lifecycle and provenance

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Invalidation, freshness, reproducibility and import/export.
- **Rationale:** Persistent intelligence must remain trustworthy.
- **Dependencies:** R2 store.
- **Acceptance:** stale/incompatible evidence never authorizes.
- **Evidence required:** migration/lifecycle tests.
- **Blockers/limits:** none.
- **References:** R2/R6.1.

---

# 10. Advanced Model Storage and Compression

### STORAGE-001 — Lossless model/tensor storage compression

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Reduce disk footprint with exact recoverability.
- **Rationale:** Storage efficiency without quality loss.
- **Dependencies:** model artifact identities.
- **Acceptance:** byte-exact restore and measured load/storage gain.
- **Evidence required:** compression experiments.
- **Blockers/limits:** license/tooling.
- **References:** storage research.

### STORAGE-002 — Quantization and mixed-precision representations

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Storage/representation selection with quality evidence.
- **Rationale:** Memory/bandwidth reduction.
- **Dependencies:** QUAL objectives.
- **Acceptance:** quality-gated representation comparison.
- **Evidence required:** model evaluations.
- **Blockers/limits:** tooling.
- **References:** model engineering.

### STORAGE-003 — Novel low-bit representations

- **Status:** planned
- **Priority:** P3
- **Phase:** Research
- **Description:** Research low-bit formats beyond current GGUF types.
- **Rationale:** Potential efficiency.
- **Dependencies:** STORAGE-002, quality.
- **Acceptance:** reproducible quality/performance study.
- **Evidence required:** prototype + license review.
- **Blockers/limits:** research maturity.
- **References:** research.

### STORAGE-004 — Tensor-aware compression/decompression

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Compression aware of tensor structure and access.
- **Rationale:** Better than opaque file compression.
- **Dependencies:** STORAGE-001.
- **Acceptance:** throughput and load-time gain.
- **Evidence required:** benchmark.
- **Blockers/limits:** format support.
- **References:** storage research.

### STORAGE-005 — Storage-aware representation selection

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Choose representation by storage/bandwidth/quality.
- **Rationale:** Different devices benefit differently.
- **Dependencies:** STORAGE-001..004.
- **Acceptance:** planner evidence.
- **Evidence required:** device comparison.
- **Blockers/limits:** hardware.
- **References:** storage research.

### STORAGE-006 — Model artifact provenance and integrity

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Future
- **Description:** Stable artifact fingerprints, shard identity, corruption
  detection and provenance.
- **Rationale:** Evidence must bind to exact artifact.
- **Dependencies:** R2 identities.
- **Acceptance:** full artifact identity.
- **Evidence required:** migration/integrity tests.
- **Blockers/limits:** shard hash coverage.
- **References:** R2/R3.

### STORAGE-007 — Compression throughput and quality validation

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Measure decompression overhead, memory and quality.
- **Rationale:** Compression can slow inference.
- **Dependencies:** STORAGE-001..005.
- **Acceptance:** end-to-end evidence.
- **Evidence required:** benchmarks.
- **Blockers/limits:** implementations.
- **References:** storage research.

### STORAGE-008 — Third-party compression license and compatibility gate

- **Status:** planned
- **Priority:** P0
- **Phase:** Future
- **Description:** Audit licenses and compatibility before adopting codecs.
- **Rationale:** MIT project obligations and legal safety.
- **Dependencies:** any proposed implementation.
- **Acceptance:** documented license review.
- **Evidence required:** audit.
- **Blockers/limits:** none.
- **References:** project licensing.

---

# 11. Model Transformation and Engineering Studio

Long-term lifecycle: `Inspect → Transform → Evaluate → Train/Fine-tune → Validate → Deploy`.

### STUDIO-001 — Model inspection and structural analysis

- **Status:** validated
- **Priority:** P2
- **Phase:** Studio foundation
- **Description:** GGUF metadata/tensor/architecture inspection.
- **Rationale:** Basis for transformations.
- **Dependencies:** R1/R3.
- **Acceptance:** deterministic inspection and identity.
- **Evidence:** inspect/profile commands/tests.
- **Blockers/limits:** metadata-poor models.
- **References:** R1/R3.

### STUDIO-002 — Quantization and representation conversion

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Convert models between representations with quality gates.
- **Rationale:** Deployment efficiency.
- **Dependencies:** QUAL objectives.
- **Acceptance:** reproducible artifacts and quality evidence.
- **Evidence required:** conversion + evaluation.
- **Blockers/limits:** external tooling.
- **References:** storage/quality.

### STUDIO-003 — Pruning and structured sparsity

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Prune models with structural validation.
- **Rationale:** Reduce size/compute.
- **Dependencies:** STUDIO-001, QUAL.
- **Acceptance:** artifact integrity and quality gate.
- **Evidence required:** benchmarks.
- **Blockers/limits:** tooling.
- **References:** model engineering.

### STUDIO-004 — Ablation and component-contribution analysis

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Measure component contributions.
- **Rationale:** Understanding transformations.
- **Dependencies:** STUDIO-001.
- **Acceptance:** reproducible ablation methodology.
- **Evidence required:** experiments.
- **Blockers/limits:** compute.
- **References:** research.

### STUDIO-005 — Model merging

- **Status:** planned
- **Priority:** P3
- **Phase:** Studio
- **Description:** Merge compatible models with provenance.
- **Rationale:** Model composition.
- **Dependencies:** STUDIO-001, QUAL.
- **Acceptance:** merged artifact + quality report.
- **Evidence required:** evaluation.
- **Blockers/limits:** compatibility.
- **References:** research.

### STUDIO-006 — Distillation workflows

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Integrate distillation with evaluators.
- **Rationale:** Smaller models.
- **Dependencies:** training tooling, QUAL.
- **Acceptance:** reproducible pipeline.
- **Evidence required:** experiments.
- **Blockers/limits:** compute.
- **References:** research.

### STUDIO-007 — Fine-tuning and adapters

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Fine-tune/adapters with provenance and evaluation.
- **Rationale:** Customization.
- **Dependencies:** training tooling.
- **Acceptance:** artifact + quality/performance evidence.
- **Evidence required:** experiments.
- **Blockers/limits:** compute.
- **References:** research.

### STUDIO-008 — Behavioral transformations with validation

- **Status:** planned
- **Priority:** P3
- **Phase:** Studio
- **Description:** Abliteration and similar behavioral transformations with
  provenance and explicit behavioral tests.
- **Rationale:** Model behavior engineering.
- **Dependencies:** QUAL, STUDIO-001.
- **Acceptance:** documented method, severe quality/behavior review.
- **Evidence required:** behavioral evaluation.
- **Blockers/limits:** methodology.
- **References:** research.

### STUDIO-009 — Transformation resource planning

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** RAM/VRAM/storage/time planning for transformations.
- **Rationale:** Avoid unsafe jobs.
- **Dependencies:** R8.
- **Acceptance:** estimated vs observed.
- **Evidence required:** workloads.
- **Blockers/limits:** tooling.
- **References:** R8.

### STUDIO-010 — Reproducible model artifact generation

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Versioned manifests, hashes, seeds and environment.
- **Rationale:** Reproducibility.
- **Dependencies:** STORAGE-006.
- **Acceptance:** bit-reproducible where possible or documented variance.
- **Evidence required:** rebuild test.
- **Blockers/limits:** nondeterminism.
- **References:** research.

### STUDIO-011 — Integration with mature external tools

- **Status:** planned
- **Priority:** P1
- **Phase:** Studio
- **Description:** Reuse existing training/quantization frameworks rather than
  reimplementing.
- **Rationale:** Engineering efficiency.
- **Dependencies:** license review.
- **Acceptance:** documented integration and ownership.
- **Evidence required:** adapter tests.
- **Blockers/limits:** ecosystem compatibility.
- **References:** research.

---

# 12. Model Quality and Evaluation Intelligence

### QUAL-001 — Multi-prompt evaluation

- **Status:** validated
- **Priority:** P0
- **Phase:** Quality
- **Description:** Grouped multi-prompt evaluation with per-prompt determinism.
- **Rationale:** Single-prompt claims are unsafe.
- **Dependencies:** R3.1/R6.1.
- **Acceptance:** grouped quality evidence.
- **Evidence:** R6.1 quality corpus.
- **Blockers/limits:** small suite.
- **References:** R6.1.

### QUAL-002 — Task-specific evaluation suites

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Quality
- **Description:** Scenario/suite-based validation.
- **Rationale:** Task behavior matters.
- **Dependencies:** R3.1.
- **Acceptance:** reusable suites with expected/quality criteria.
- **Evidence:** validation scenarios.
- **Blockers/limits:** task coverage.
- **References:** R3.1.

### QUAL-003 — Semantic and factual quality evaluation

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Move beyond lexical similarity.
- **Rationale:** Token overlap is not correctness.
- **Dependencies:** QUAL-002.
- **Acceptance:** validated evaluator with provenance.
- **Evidence required:** semantic benchmark.
- **Blockers/limits:** local evaluator availability.
- **References:** quality research.

### QUAL-004 — Retrieval and long-context evaluation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Quality
- **Description:** Needle/retrieval and long-context tests.
- **Rationale:** Context behavior changes with length.
- **Dependencies:** R6.1.
- **Acceptance:** position-sensitive retrieval suite.
- **Evidence:** R6.1 retrieval results.
- **Blockers/limits:** narrow.
- **References:** R6.1.

### QUAL-005 — Determinism and reproducibility analysis

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** Quality
- **Description:** repeated-run determinism and seed analysis.
- **Rationale:** Exact gate validity.
- **Dependencies:** R3.1.
- **Acceptance:** per-prompt determinism and variance report.
- **Evidence:** grouped quality.
- **Blockers/limits:** sampling modes.
- **References:** R6.1.

### QUAL-006 — Perplexity and log-probability evaluation

- **Status:** planned
- **Priority:** P2
- **Phase:** Quality
- **Description:** Where native logits support it.
- **Rationale:** Distributional quality signal.
- **Dependencies:** forgeCORE logits.
- **Acceptance:** reproducible metric.
- **Evidence required:** implementation/tests.
- **Blockers/limits:** native API.
- **References:** R2.

### QUAL-007 — Long-output and stop-condition correctness

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Length, EOS, stop tokens and truncation.
- **Rationale:** Current evidence is short.
- **Dependencies:** R7.
- **Acceptance:** long-output suites.
- **Evidence required:** runs.
- **Blockers/limits:** time.
- **References:** R6.1/R7.

### QUAL-008 — Model/backend/quantization comparison

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Quality
- **Description:** Scoped comparison across model/backend/KV.
- **Rationale:** Avoid universal claims.
- **Dependencies:** R6.1.
- **Acceptance:** scoped evidence.
- **Evidence:** R6.1 CPU/CUDA.
- **Blockers/limits:** one model family.
- **References:** R6.1.

### QUAL-009 — Regression detection across transformations

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Baseline promotion/demotion for model transformations.
- **Rationale:** Studio safety.
- **Dependencies:** STUDIO, QUAL-003.
- **Acceptance:** regression block.
- **Evidence required:** transformation suite.
- **Blockers/limits:** evaluator.
- **References:** studio.

### QUAL-010 — Quality/performance trade-off analysis

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Joint reports; no throughput claim without quality.
- **Rationale:** Prevents unsafe optimization.
- **Dependencies:** QUAL-001..009.
- **Acceptance:** trade-off report.
- **Evidence required:** benchmarks.
- **Blockers/limits:** time.
- **References:** R5/R6.1.

### QUAL-011 — Reference datasets and evaluation provenance

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Local reference sets with licenses/provenance.
- **Rationale:** Reproducibility.
- **Dependencies:** none.
- **Acceptance:** versioned dataset manifest.
- **Evidence required:** dataset audit.
- **Blockers/limits:** no downloads; local assets.
- **References:** validation.

### QUAL-012 — Statistical confidence and repeated-run analysis

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** medians, dispersion, confidence, sample sufficiency.
- **Rationale:** Avoid single-run conclusions.
- **Dependencies:** QUAL-001.
- **Acceptance:** statistical report.
- **Evidence required:** repeated runs.
- **Blockers/limits:** sample size.
- **References:** R6.1.

### QUAL-013 — User-defined quality policies

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Quality
- **Description:** User thresholds/allow-similar/scenario policies.
- **Rationale:** Safety should be explicit.
- **Dependencies:** R3.1/R6.1.
- **Acceptance:** policy visible and persisted.
- **Evidence:** quality config.
- **Blockers/limits:** policy model narrow.
- **References:** R6.1.

---

# 13. Adaptive Inference Systems

### ADAPT-001 — Adaptive model routing

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Route requests to suitable models.
- **Rationale:** Cost/quality/latency trade-offs.
- **Dependencies:** QUAL, PERF.
- **Acceptance:** measured routing benefit.
- **Evidence required:** multi-model workload.
- **Blockers/limits:** models/evidence.
- **References:** R1/R2.

### ADAPT-002 — Cascaded inference

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** small→large model cascade.
- **Rationale:** Efficiency.
- **Dependencies:** ADAPT-001/003/004.
- **Acceptance:** latency/quality trade-off.
- **Evidence required:** benchmark.
- **Blockers/limits:** quality evaluator.
- **References:** research.

### ADAPT-003 — Small-model-first execution

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Start small, escalate only when needed.
- **Rationale:** Reduce cost.
- **Dependencies:** routing/quality.
- **Acceptance:** measured escalation correctness.
- **Evidence required:** workload.
- **Blockers/limits:** models.
- **References:** research.

### ADAPT-004 — Escalation on insufficient confidence

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Confidence-based escalation.
- **Rationale:** Preserve quality.
- **Dependencies:** QUAL-003, ADAPT-001.
- **Acceptance:** escalation precision/recall evidence.
- **Evidence required:** evaluation.
- **Blockers/limits:** confidence metric.
- **References:** quality research.

### ADAPT-005 — Speculative decoding improvements

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** Future
- **Description:** Improve existing draft/target speculative path.
- **Rationale:** Latency.
- **Dependencies:** R5.
- **Acceptance:** end-to-end speedup + output equality.
- **Evidence:** R5 experiments.
- **Blockers/limits:** draft compatibility.
- **References:** R5/speculative.

### ADAPT-006 — Adaptive draft-model selection

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Choose draft/model/K by evidence.
- **Rationale:** Speculation efficiency.
- **Dependencies:** ADAPT-005, PERF.
- **Acceptance:** measured adaptive benefit.
- **Evidence required:** runs.
- **Blockers/limits:** models.
- **References:** R5.

### ADAPT-007 — Draft/target placement optimization

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** Future
- **Description:** Place draft/target across CPU/GPU by evidence.
- **Rationale:** Resource-aware speculation.
- **Dependencies:** R5/R8.
- **Acceptance:** measured placement comparison.
- **Evidence:** R5.
- **Blockers/limits:** residency.
- **References:** R5.

### ADAPT-008 — Conditional execution and early exit

- **Status:** planned
- **Priority:** P3
- **Phase:** Research
- **Description:** Skip computation where safe.
- **Rationale:** Efficiency.
- **Dependencies:** model/native support.
- **Acceptance:** output preservation proof.
- **Evidence required:** research.
- **Blockers/limits:** architecture-specific.
- **References:** research.

### ADAPT-009 — Workload-aware model selection

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Select model by workload/quality/latency.
- **Rationale:** User experience.
- **Dependencies:** ADAPT-001, PERF.
- **Acceptance:** measured improvement.
- **Evidence required:** scenarios.
- **Blockers/limits:** models.
- **References:** research.

### ADAPT-010 — Quality-constrained latency optimization

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Optimize latency under quality constraints.
- **Rationale:** Safe adaptation.
- **Dependencies:** QUAL.
- **Acceptance:** no quality regression.
- **Evidence required:** joint benchmark.
- **Blockers/limits:** metrics.
- **References:** R5/R6.1.

### ADAPT-011 — Multi-model resource coordination

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Shared memory/residency across models.
- **Rationale:** Multi-model local runtime.
- **Dependencies:** R8/R9.
- **Acceptance:** measured concurrency.
- **Evidence required:** multi-model workload.
- **Blockers/limits:** memory.
- **References:** R8.

---

# 14. Hardware, Backend and Ecosystem Expansion

### HW-001 — Multi-GPU support and validation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Hardware
- **Description:** Real multi-GPU execution/placement and validation.
- **Rationale:** Capacity/scale.
- **Dependencies:** R8-FUT-05.
- **Acceptance:** measured multi-GPU runs.
- **Evidence required:** hardware.
- **Blockers/limits:** no local multi-GPU.
- **References:** R5 multi-GPU scaffolding.

### HW-002 — CPU/GPU heterogeneous execution

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Hardware
- **Description:** Hybrid layer/CPU/GPU scheduling.
- **Rationale:** Fit larger models.
- **Dependencies:** R5/R8.
- **Acceptance:** measured hybrid baselines.
- **Evidence:** R5/R6.1.
- **Blockers/limits:** native placement.
- **References:** R5.

### HW-003 — Hardware-aware placement and allocation

- **Status:** planned
- **Priority:** P1
- **Phase:** Hardware
- **Description:** Place by capacity/bandwidth/topology.
- **Rationale:** Performance/feasibility.
- **Dependencies:** R8.
- **Acceptance:** measured placement.
- **Evidence required:** benchmarks.
- **Blockers/limits:** topology visibility.
- **References:** R8.

### HW-004 — Additional accelerator backends

- **Status:** planned
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Vulkan/other backends where justified.
- **Rationale:** Hardware coverage.
- **Dependencies:** forgeCORE.
- **Acceptance:** validated capability/performance.
- **Evidence required:** backend tests.
- **Blockers/limits:** toolchain/drivers.
- **References:** R1.

### HW-005 — Runtime capability comparison

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Compare backend capabilities and performance envelopes.
- **Rationale:** Avoid interchangeable assumptions.
- **Dependencies:** HW-004.
- **Acceptance:** per-backend matrix.
- **Evidence:** R1/R5.
- **Blockers/limits:** coverage.
- **References:** R1.

### HW-006 — Model architecture compatibility expansion

- **Status:** planned
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Expand validated architectures.
- **Rationale:** Generalization.
- **Dependencies:** model inventory.
- **Acceptance:** per-architecture metadata/KV/execution tests.
- **Evidence required:** real models.
- **Blockers/limits:** local models.
- **References:** R3/R6.1.

### HW-007 — Real MoE execution and expert placement

- **Status:** blocked
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Real MoE routing/execution/placement.
- **Rationale:** MoE feasibility.
- **Dependencies:** R8-FUT-06.
- **Acceptance:** real routing + residency.
- **Evidence required:** MoE model.
- **Blockers/limits:** native expert APIs.
- **References:** R8-010.

### HW-008 — Device topology and interconnect awareness

- **Status:** planned
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Model NVLink/PCIe/USB/network constraints.
- **Rationale:** Transfer cost.
- **Dependencies:** R8-FUT-05.
- **Acceptance:** topology-aware plans.
- **Evidence required:** measurements.
- **Blockers/limits:** hardware.
- **References:** R8.

### HW-009 — Backend-specific performance envelopes

- **Status:** planned
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Keep CPU/CUDA/Vulkan evidence separate.
- **Rationale:** Compatibility.
- **Dependencies:** PERF.
- **Acceptance:** scoped evidence only.
- **Evidence required:** benchmarks.
- **Blockers/limits:** hardware.
- **References:** R2.

---

# 15. Long-Term Exploratory Research

Exploratory objectives are not committed implementation scope. Promotion requires
a written technical/evidence case.

### RES-001 — Novel model representations

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Explore new representations beyond GGUF/current quantization.
- **Rationale:** Potential efficiency.
- **Dependencies:** storage/quality.
- **Acceptance:** evidence before promotion.
- **Evidence required:** prototype/study.
- **Blockers/limits:** research.
- **References:** research.

### RES-002 — More efficient out-of-core execution

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Alternative streaming/placement architectures.
- **Rationale:** Reduce I/O overhead.
- **Dependencies:** R9.
- **Acceptance:** measured benefit.
- **Evidence required:** study.
- **Blockers/limits:** R9.
- **References:** R9.

### RES-003 — Memory/bandwidth-aware computation

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Co-design compute with memory movement.
- **Rationale:** Bandwidth is often the limit.
- **Dependencies:** R9.
- **Acceptance:** evidence.
- **Evidence required:** experiments.
- **Blockers/limits:** research.
- **References:** R1.

### RES-004 — Advanced KV compression and reuse

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Beyond current KV formats/reuse.
- **Rationale:** Context efficiency.
- **Dependencies:** R6.1.
- **Acceptance:** quality-gated evidence.
- **Evidence required:** study.
- **Blockers/limits:** native support.
- **References:** R6.1.

### RES-005 — Expert-aware execution

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Routing-aware compute/residency.
- **Rationale:** MoE efficiency.
- **Dependencies:** R8-FUT-06.
- **Acceptance:** real evidence.
- **Evidence required:** study.
- **Blockers/limits:** native.
- **References:** R8.

### RES-006 — Adaptive runtime specialization

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Specialize runtime paths to model/hardware.
- **Rationale:** Performance.
- **Dependencies:** PERF.
- **Acceptance:** measured benefit.
- **Evidence required:** experiments.
- **Blockers/limits:** complexity.
- **References:** R1/R2.

### RES-007 — New scheduling algorithms

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Explore beyond current policies.
- **Rationale:** Fairness/throughput.
- **Dependencies:** R7-HARDEN.
- **Acceptance:** comparative evidence.
- **Evidence required:** simulation/real runs.
- **Blockers/limits:** R7N.
- **References:** R7.

### RES-008 — Cross-runtime intelligence

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Evidence/model behavior across runtimes.
- **Rationale:** Portability.
- **Dependencies:** PERF/HW.
- **Acceptance:** compatibility model.
- **Evidence required:** multi-runtime study.
- **Blockers/limits:** runtimes.
- **References:** R1/R2.

### RES-009 — Model-architecture-aware optimization

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Optimize by architecture family.
- **Rationale:** Generic assumptions fail.
- **Dependencies:** R3/R6.1.
- **Acceptance:** per-family evidence.
- **Evidence required:** study.
- **Blockers/limits:** models.
- **References:** R3.

### RES-010 — New approaches to low-memory inference

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Explore beyond current offload/streaming.
- **Rationale:** Push feasibility.
- **Dependencies:** R9.
- **Acceptance:** evidence before promotion.
- **Evidence required:** prototype.
- **Blockers/limits:** research.
- **References:** R9.

---

# 16. Dependencies, Blockers and Development Ordering

## 16.1 Hard ordering

1. R7-CORE is validated; R7-HARDEN may proceed without native changes.
2. R7-NEXT requires R7N-008 safe native execution-boundary contract.
3. R8-001..009 are the foundation for R8-FUT work.
4. R8-FUT-01/02 (reconciliation and staging accounting) must precede robust
   streaming or admission claims.
5. R8-FUT-03 (native reclamation) is required before claiming recyclable
   capacity.
6. R9-A controlled streaming precedes R9-B out-of-core inference.
7. R9-C coordination and R9-D residency foundations are required for R9-E.
8. R9-E end-to-end validation requires quality evidence.
9. R10 starts only after R9 correction/stabilization.
10. Model Studio transformations require QUAL regression gates.
11. Multi-GPU residency requires HW-001 and R8-FUT-05.
12. Executable MoE requires R8-FUT-06 and native expert visibility.

## 16.2 Blocking dependencies

- Safe dynamic scheduling: forgeCORE/native execution contract.
- Native eviction/reclaim: native release API and observation.
- Controlled CPU out-of-core streaming: ForgeCore-supported streaming path.
- Dynamic weight/KV migration: native relocation API.
- Expert movement: native expert allocation/transfer API.
- Multi-GPU: real hardware and per-device capability.
- Full resource reconciliation: native reporting granularity.
- Semantic quality: locally available evaluators/data (no unauthorized
  downloads).

## 16.3 Milestone assignment policy

A later milestone is not a dumping ground. If an objective lacks a verified
dependency, keep it `planned`, `blocked`, `deferred` or research rather than
falsely assigning it to R9/R10.

---

# 17. Roadmap Maintenance Rules

1. This file is the single source of truth for RAMforge's development roadmap
   and persistent TODO list.
2. Every new validated requirement, future expectation, discovered limitation
   or accepted engineering idea must be added here.
3. Do not rely on conversation history, model memory or OpenCode context to
   preserve requirements.
4. Every future campaign must read this roadmap before implementation.
5. At campaign start, reconcile relevant objectives against actual code and
   tests.
6. At campaign end, update statuses, evidence, blockers, dependencies and
   implementation references.
7. Never silently remove unfinished objectives.
8. Never mark advisory or theoretical functionality as executable.
9. Keep priorities and milestone ordering meaningful.
10. Consolidate duplicates rather than creating parallel TODO lists.
11. New objectives require stable IDs and acceptance criteria.
12. Completed objectives retain concise validation evidence.
13. Blocked objectives state the exact blocker and unblock condition.
14. Research ideas remain separate from implementation commitments.
15. The roadmap must be understandable by a new contributor without historical
    conversations.

---

# 18. Evidence and Validation References

- R1: `docs/research/R1_RUNTIME_ARCHITECTURE/`
- R2: `docs/research/R2_PERFORMANCE_INTELLIGENCE/`
- R3/R3.1: `docs/research/R3_ADAPTIVE_ONBOARDING/`,
  `docs/research/R3_1_USER_CONTROLLED_VALIDATION/`
- R4: `docs/research/R4_UNIFIED_MEMORY_RESIDENCY/`
- R5: `docs/research/R5_ADAPTIVE_EXECUTION/`
- R6/R6.1: `docs/research/R6_ADVANCED_KV_CONTEXT_INTELLIGENCE/`,
  `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/`
- R7: `docs/research/R7_MULTI_SEQUENCE_CONTEXT_ORCHESTRATION/`,
  `docs/handoff/R7_CORRECTION_2026-12-06.md`
- R8: `docs/research/R8_ADAPTIVE_MEMORY_RESIDENCY/`,
  `docs/handoff/R8_CORRECTION_2026-12-06.md`
- R9: `docs/research/R9_OVERSIZED_MODEL_IO/`
- Unified runtime handoff:
  `docs/handoff/R7_R8_R9_UNIFIED_RUNTIME_2026-12-06.md`

Current verification baseline:

```text
cargo test --workspace
963 passed; 0 failed; 59 ignored
```

R7/R8 real hardware tests and transfer measurements are recorded in their
correction handoffs. R9 has genuine legacy CPU out-of-core evidence; ForgeCore
streaming, VRAM out-of-core execution and dynamic movement remain blocked. See
`docs/handoff/R9_2026-12-07.md`.
