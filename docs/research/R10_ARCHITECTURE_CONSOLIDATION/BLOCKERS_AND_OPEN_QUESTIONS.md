# R10 Blockers and Open Questions

## 1. Native blockers

### B1 — Dynamic weight/layer/tensor migration

- **Evidence:** pinned `llama.h` has no relocation API; forgeCORE exposes load-
  time placement and static staging only. R9 movement matrix marks
  `during_execution=unsupported` for weights/tensors.
- **Impact:** R10-A cannot claim dynamic migration; Scenario 3 must refuse.
- **Unblock condition:** a native ownership/relocation contract plus forgeCORE
  exposure, synchronization, rollback and before/after observation.
- **Interim:** static placement, staging of complete layers where already
  supported, and explicit refusal.

### B2 — Dynamic KV-block paging/migration

- **Evidence:** `Memory::remove_range/copy_seq/keep_seq/shift_positions` exist;
  no paged KV block table or tier migration API.
- **Impact:** no PagedAttention-style KV pool or KV eviction to storage.
- **Unblock condition:** native paged KV/block ownership and transfer APIs.
- **Interim:** sequence removal at boundaries, KV growth within reservation,
  prefix copy/keep.

### B3 — Expert paging/movement

- **Evidence:** read-only CPU routing observation exists; static
  `--cpu-moe/--n-cpu-moe` tensor overrides exist in common CLI; no expert
  load/unload/prefetch API. forgeCORE does not expose tensor overrides.
- **Impact:** R10-C cannot execute expert movement; 177B cannot stream experts.
- **Unblock condition:** forgeCORE tensor-buffer override API for static
  placement, and a native expert movement API for dynamic paging.
- **Interim:** static placement objective, routing evidence, explicit refusal.

### B4 — Mid-graph interruption / preemption

- **Evidence:** the native abort callback exists and rolls back the aborted
  ubatch, but it is **CPU-only**; the CUDA backend has no abort registration.
  forgeCORE has no context setter, and `decode` maps code 2 to “execution
  aborted”.
- **Impact:** R10-E cannot interrupt an in-flight ubatch safely yet, and cannot
  interrupt CUDA at all without new native code.
- **Unblock condition:** forgeCORE abort contract for CPU with callback
  lifetime, thread-safety, return semantics and observation; a separate native
  decision for CUDA.
- **Interim:** cancel at iteration boundaries; do not mutate an in-flight batch.

### B5 — Multi-GPU validation

- **Evidence:** forgeCORE supports devices/split/tensor_split; a layer split is
  documented as physically validated on a two-GPU reference machine, but
  RAMforge has not validated it and the local machine has one discrete GPU plus
  one integrated GPU. Tensor split is experimental and architecture-limited.
- **Impact:** R10-B cannot pass Gate 5; multi-GPU claims are blocked.
- **Unblock condition:** real multi-GPU hardware and repeated measurements.
- **Interim:** static single-device/hybrid placement and per-device accounting.

### B6 — Controlled weight streaming through ForgeCore

- **Evidence:** R9 explicitly records no controlled streaming; ForgeCore loads
  mapped/static weights; staging is whole-layer, CUDA-only and boundary-based;
  a pending layer can be prepared during compute but commit requires graph
  invalidation and quiescence. Native reports no transfer/compute overlap.
- **Impact:** R10-D cannot claim a ForgeCore CPU/GPU out-of-core pipeline or
  general transfer/compute overlap.
- **Unblock condition:** a safe forgeCORE/native execution-boundary contract
  that permits layer/weight replacement and verified overlap.
- **Interim:** legacy CPU layer streaming, static staged layers, and
  staging-local overlap evidence.

### B7 — 177B / `qwen4exp` execution

- **Evidence:** model is 80 GB, `qwen4exp`, 512 experts, IQ2_S/IQ3_S/IQ4_NL;
  RAMforge `support.rs` rejects the architecture and quantization gate.
- **Impact:** cannot be an acceptance test; no quality/tokenizer/KV evidence.
- **Unblock condition:** architecture/quantization validation through forgeCORE
  and a native expert strategy; explicit pin/quality decision.
- **Interim:** inspect/plan only; do not execute.

## 2. Repository/process blockers

### P1 — R9 correction campaign not yet executed

The roadmap says R9 must be followed by a correction/stabilization campaign
before R10 implementation. This planning campaign does not replace it.

**Condition:** either complete a focused R9 correction or explicitly record a
decision that R10.0 contract work may start in parallel because it changes no
runtime behavior. The recommended sequence is: R9 correction → R10.0 → R10.1.

### P2 — forgeCORE API changes need an explicit contract campaign

R10 needs at least:

- abort callback installation and semantics;
- tensor buffer overrides for static MoE placement;
- possibly async transfer/stream identity and completion;
- richer native memory observation.

These are forgeCORE changes, not RAMforge edits. They require their own tests,
reviews and pin decision. R10 must not bypass them with FFI.

### P3 — No second discrete GPU

Gate 5 cannot pass on the current machine. It must be reported as blocked, not
simulated with the integrated GPU as if it were equivalent.

## 3. Open architectural questions

### Q1 — Where does the GEP live?

Options: new module in `ramforge-runtime`, new crate, or extension of
`runtime_intel`. Recommendation: a new `runtime_intel::planner` module first,
with no new crate until the contracts stabilize. Avoid a dependency cycle with
`execution_intel`.

### Q2 — How much of `UnifiedPlanner` survives?

Recommendation: keep it as a compatibility facade and test oracle. The GEP
supersedes it only after shadow plans match or improve its decisions and the
controller path is validated.

### Q3 — Policy storage and versioning

Recommendation: a new bounded domain in `PerformanceProfileStore`, with
immutable policy versions and a hash in every plan. Do not create a second
store.

### Q4 — Action-class defaults

The matrix in `CONTROLLED_AUTONOMY.md` is a proposal. Defaults need user review,
especially for KV format changes, eviction and cancellation.

### Q5 — Experiment budget defaults

No experiment should run without explicit time/bytes/count limits. Defaults
should be conservative and visible. Recommendation: zero experiments unless the
user enables them.

### Q6 — Prediction model choice

Recommendation: keep R2's evidence-based predictor; add intervals/abstention and
prediction-error tracking. Do not add a new ML model without a dataset,
baseline and validation protocol.

### Q7 — Prefix reuse scope

KV copy/keep is available, but cross-request sharing needs ownership and
quality rules. Recommendation: start with same-request/prefix reuse only, then
evaluate cross-request sharing.

### Q8 — Static MoE placement API shape

Options: expose tensor-buffer overrides directly, a curated expert-placement
plan, or both. Recommendation: a typed `ExpertPlacement` plan that forgeCORE
translates to native overrides; RAMforge must not pass arbitrary regexes into
native code.

### Q9 — What counts as “overlap” for Gate 4?

Recommendation: require phase-separated evidence (read busy, transfer busy,
wait, compute busy, wall) and either wall-time improvement or explicit
concurrency evidence. An async API return alone is not evidence.

### Q10 — When is a strategy “promoted”?

Recommendation: only after repeated measurements, quality gate, resource gate
and explicit authorization. Keep a last-known-good baseline and a rollback path.

## 4. Decisions that must remain user-controlled

- host/VRAM/storage budgets and headroom;
- maximum concurrency/queue;
- allowed/forbidden operations;
- quality thresholds and acceptable regressions;
- confidence thresholds;
- experiment budgets;
- confirmation for high-impact actions;
- retention of audit/evidence;
- whether to enable any autonomy beyond observe-only.

## 5. Blocked roadmap objectives

These must stay `blocked`, not `planned` with optimistic wording:

- dynamic weight/layer/tensor migration;
- KV block paging/migration;
- expert paging/movement;
- mid-graph interruption;
- multi-GPU acceptance;
- ForgeCore controlled weight streaming;
- 177B execution.

They may still have design/contract objectives marked `planned` (for the
contract work), but no executable acceptance claim is allowed.
