# RAMforge Development Roadmap

Canonical project roadmap and TODO. Every future campaign must reconcile this
document against the actual code, tests and evidence.

Status vocabulary: `completed`, `validated`, `partially_implemented`, `planned`,
`blocked`, `deferred`, `rejected`.

Priority: `P0` correctness/safety, `P1` essential capability, `P2` substantial
enhancement, `P3` optional/exploratory.

---

## R7 — Core Stabilization

**ID:** R7-CORE
**Status:** validated
**Priority:** P0
**Phase:** R7

Scope: request lifecycle, batching, request isolation, scheduling policies,
analytical memory admission, reservations and error handling.

Validated by the R7 correction campaign:
`docs/handoff/R7_CORRECTION_2026-12-06.md`.

Acceptance evidence:

- 945+ workspace tests with 0 failures at the R7 close;
- real CPU/CUDA multi-sequence execution;
- batched/sequential greedy equivalence;
- partial failure, deadlines, invalid requests and low-memory rejection;
- 32-batch endurance and 20-run persistence growth check.

Known boundary: synchronous bounded runner, no preemption or continuous
batching.

---

## R7.x — Scheduler Hardening

**ID:** R7-HARDEN
**Status:** planned
**Priority:** P1
**Phase:** R7.x

### R7X-001 — Long-duration soak testing

- **Status:** planned
- **Priority:** P1
- **Description:** multi-hour bounded scheduler runs with repeated batches,
  failure injection and persistence growth measurement.
- **Why:** current endurance evidence is minutes, not a soak.
- **Dependencies:** R7-CORE.
- **Acceptance:** no leaked reservations, no non-terminal records, bounded store
  and stable latency over the defined run.
- **Evidence required:** raw time series and final store audit.
- **Blockers:** none technical; runtime cost.
- **Links:** R7 stress report.

### R7X-002 — Cost-aware weighted fair-share

- **Status:** planned
- **Priority:** P1
- **Description:** weighted fairness accounting prompt/output cost, not only
  served count and priority.
- **Why:** current fair-share is selection-level and approximate.
- **Dependencies:** R7-CORE.
- **Acceptance:** weighted share bounds tested under heterogeneous token
  budgets; starvation bound demonstrated.
- **Blockers:** none.
- **Links:** R7 audit, policy semantics.

### R7X-003 — Adaptive memory admission

- **Status:** planned
- **Priority:** P1
- **Description:** update admission limits from observed memory and prior
  allocation errors rather than a fixed analytical baseline.
- **Why:** analytical estimates can over- or under-shoot native allocation.
- **Dependencies:** R7-CORE, R8 native reconciliation.
- **Acceptance:** allocation failures do not increase under adaptive policy;
  no stale reservations.
- **Blockers:** needs native allocation reconciliation.

### R7X-004 — Reservation/actual reconciliation

- **Status:** planned
- **Priority:** P1
- **Description:** compare per-request reservations with observed process/device
  memory at batch boundaries.
- **Why:** R7 admission is analytical.
- **Dependencies:** R8 native observations.
- **Acceptance:** error distribution recorded; policy does not claim exact
  memory safety.
- **Blockers:** measurement noise and hidden runtime buffers.

---

## R7.next — Advanced Dynamic Scheduler

**ID:** R7-NEXT
**Status:** planned
**Priority:** P2
**Phase:** R7.next

### R7N-001 — Continuous batching

- **Status:** blocked
- **Priority:** P2
- **Description:** admit/remove sequences during an active decode loop.
- **Why:** improves utilization under arrival streams.
- **Dependencies:** R7-CORE, safe forgeCORE execution contract.
- **Acceptance:** per-request output identity and isolation preserved under
  dynamic joins/removals.
- **Blockers:** no validated native contract for safe mid-batch mutation.
- **Links:** R7 limitations.

### R7N-002 — Safe native interruption

- **Status:** blocked
- **Priority:** P2
- **Description:** cooperative or backend-supported cancellation during decode.
- **Dependencies:** forgeCORE/native capability.
- **Acceptance:** no corrupted KV/state; cancellation latency measured.
- **Blockers:** current synchronous execution cannot be safely interrupted.

### R7N-003 — Dynamic arrivals

- **Status:** planned
- **Priority:** P2
- **Description:** queue requests arriving while a batch is running.
- **Dependencies:** R7N-001.
- **Acceptance:** deterministic fairness and bounded latency under arrivals.
- **Blockers:** continuous batching.

### R7N-004 — Independent sequence removal

- **Status:** planned
- **Priority:** P2
- **Description:** remove completed/cancelled sequences without terminating the
  batch.
- **Dependencies:** R7N-001, sequence KV lifecycle.
- **Acceptance:** remaining sequences continue with identical outputs; KV
  release verified.
- **Blockers:** native sequence surgery during active decode not validated.

---

## R8 — Adaptive Memory & Residency Scheduling

**ID:** R8-CORE
**Status:** partially_implemented
**Priority:** P0
**Phase:** R8

Correction campaign evidence:
`docs/handoff/R8_CORRECTION_2026-12-06.md` (`9529d6d`, `38f895f`).

### R8-001 — Unified resource model

- **Status:** validated
- **Priority:** P0
- **Description:** weights, layers, tensors, KV, prefix, experts, scratch,
  staging and I/O buffers with identity, size, tier, state, activity and
  reconstructability.
- **Why:** consistent accounting across planners.
- **Dependencies:** R4/R6.1.
- **Acceptance:** no double-counting of shared resources; active/pinned
  protection; tests.
- **Evidence:** residency unit tests; audit.
- **Limitations:** model-specific resource graph is derived from GGUF names.

### R8-002 — Dual host/VRAM budget enforcement

- **Status:** partially_implemented
- **Priority:** P0
- **Description:** simultaneous host and VRAM constraints including KV, scratch,
  staging and headroom.
- **Why:** a plan fitting one tier can exceed the other.
- **Dependencies:** R8-001, R7 admission.
- **Acceptance:** infeasible plans rejected; overflow/boundary tests.
- **Evidence:** planner feasibility fields; CLI plan budget tests.
- **Remaining:** native allocation reconciliation; staging overhead not fully
  measured.

### R8-003 — Capability contracts

- **Status:** validated
- **Priority:** P0
- **Description:** static placement, KV placement, page release, staging,
  transfers, unsupported dynamic movement and conditional prefix state.
- **Why:** prevents advisory features being treated as executable.
- **Acceptance:** contract matrix tests; transfer operation rejected unless
  supported.
- **Evidence:** `CapabilityMatrix::pinned`, transition-ledger capability check.

### R8-004 — Residency planner objectives

- **Status:** partially_implemented
- **Priority:** P1
- **Description:** latency, throughput, memory, transfer, feasibility and
  balanced objectives with distinct heuristics.
- **Why:** previous objectives were effectively identical.
- **Dependencies:** R8-001/002.
- **Acceptance:** objective-specific decisions and infeasibility reasons.
- **Evidence:** objective tests.
- **Remaining:** no end-to-end policy performance proof.

### R8-005 — Eviction safety

- **Status:** partially_implemented
- **Priority:** P0
- **Description:** evict only inactive, unpinned, reconstructable scratch/
  staging/I/O/prefix resources.
- **Why:** unsafe eviction can destroy active execution state.
- **Acceptance:** active KV, weights, layers, transfers and pinned resources
  protected; release only after operation.
- **Evidence:** eviction unit tests; no native reclaim measurement.
- **Remaining:** actual reclaim verification.

### R8-006 — Transition lifecycle

- **Status:** partially_implemented
- **Priority:** P0
- **Description:** capability-aware begin/complete/fail/cancel with active,
  pinned and non-resident protection.
- **Why:** false residency is a safety defect.
- **Acceptance:** invalid/duplicate/unsupported transitions rejected; failure
  recorded.
- **Evidence:** ledger tests and transfer CLI.
- **Remaining:** not all transfer error paths are persisted in old histories;
  generic ledger does not own native resources.

### R8-007 — Transfer and pinned-memory correctness

- **Status:** validated
- **Priority:** P0
- **Description:** explicit H2D/D2H transfers with wait and byte verification.
- **Why:** transfer primitive correctness.
- **Acceptance:** pinned/pageable, both directions, verified bytes, bounds.
- **Evidence:** 64 MiB × 3, 12.77 GB/s pinned / 9.85 GB/s pageable on RTX 3050.
- **Remaining:** microbenchmark not end-to-end inference.

### R8-008 — Native allocation reconciliation

- **Status:** partially_implemented
- **Priority:** P1
- **Description:** compare planner and reservation estimates with native
  allocation snapshots.
- **Why:** analytical plans can diverge from actual allocation.
- **Dependencies:** R8-002, R6.1 allocation observations.
- **Acceptance:** error distributions for host/device; uncertainty recorded.
- **Evidence:** matching R6.1 KV allocation is compared in `residency plan`;
  0 bps on Qwen2.5-1.5B context 512 F16.
- **Blockers:** full host/device residency reconciliation and native reporting
  gaps remain.

### R8-009 — R7 scheduler integration

- **Status:** partially_implemented
- **Priority:** P0
- **Description:** active KV protection, shared accounting, infeasible residency
  blocks batch admission.
- **Why:** independent schedulers can disagree.
- **Acceptance:** R7 regressions pass; no double count; active resources
  protected.
- **Evidence:** UnifiedPlanner infeasibility test; R7 suite.
- **Remaining:** no shared per-request native reservation ledger.

### R8-010 — MoE residency

- **Status:** blocked
- **Priority:** P2
- **Description:** expert load/unload and prefetch.
- **Why:** potential large-model working-set reduction.
- **Dependencies:** safe native expert transfer API.
- **Acceptance:** verified expert bytes and routing correctness.
- **Blockers:** pinned native substrate has no safe expert movement API.
- **Evidence:** advisory only; DeepSeek metadata 64 experts/6 used.

### R8-011 — Dynamic weight/KV movement

- **Status:** rejected
- **Priority:** P2
- **Description:** runtime relocation of weights or KV.
- **Why:** would enable adaptive residency.
- **Acceptance:** impossible without safe native API and ownership contract.
- **Blockers:** pinned native substrate lacks safe relocation. Do not re-open
  without new native evidence.

### R8-012 — Multi-device residency

- **Status:** planned
- **Priority:** P2
- **Description:** multi-GPU placement and transfer scheduling.
- **Why:** current validation is single GPU.
- **Dependencies:** R8-002/007.
- **Acceptance:** per-device budgets and transfers; no cross-device double
  counting.
- **Blockers:** hardware/toolchain availability.

### R8-013 — End-to-end residency impact

- **Status:** planned
- **Priority:** P1
- **Description:** compare placement policies against resident/hybrid baselines.
- **Why:** transfer speed is not inference improvement.
- **Dependencies:** R8-004/007/009.
- **Acceptance:** TTFT, prefill, decode, memory and transfer measured under
  identical workloads.
- **Blockers:** time; current evidence is microbenchmark only.

### R8-014 — Residency persistence

- **Status:** validated
- **Priority:** P2
- **Description:** bounded plan/run evidence with schema and corruption
  quarantine.
- **Why:** reproducibility and provenance.
- **Acceptance:** plan and transfer records round-trip; legacy stores load.
- **Evidence:** runtime registry tests, plan CLI persistence.

---

## R9 — Oversized Model I/O (deferred for R9 correction)

**ID:** R9-CORE
**Status:** partially_implemented
**Priority:** P1
**Phase:** R9

Findings from R7/R8 inspection are recorded here but not corrected in this
campaign.

- R9-001: controlled CPU out-of-core streaming through ForgeCore — **blocked**
  (no safe native path).
- R9-002: full oversized model execution — **planned**.
- R9-003: read/compute overlap validation — **planned**.
- R9-004: dual host+VRAM I/O planning — **planned**.
- R9-005: cache eviction/control experiments — **deferred**.
- R9-006: expert I/O — **blocked** with expert movement.
- R9-007: Vulkan I/O validation — **planned**.

R9 must not be treated as stabilized until its own correction campaign.

---

## R10 — Out of Scope

**ID:** R10
**Status:** deferred
**Priority:** P3

No R10 design or implementation starts until R8 and R9 have dedicated
correction/stabilization campaigns and their roadmap entries are reconciled.
