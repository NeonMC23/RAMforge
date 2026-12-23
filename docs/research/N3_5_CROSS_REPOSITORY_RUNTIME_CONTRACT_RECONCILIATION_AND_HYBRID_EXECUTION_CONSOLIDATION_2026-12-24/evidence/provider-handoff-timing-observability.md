# ForgeCORE handoff — timing, transfer observability and safety-observation atomicity (N3.5)

Status: proposed provider contract refinement / additive observability. RAMforge did
**not** change the forgeCORE pin (`fce6ffce74214aef90be996d4854395aaf85ca02`),
native tree, patches, manifests or artifacts for N3.5. No implementation is
authorized or implied by this record.

This document reconciles the N3.4 per-decode timing handoff
(`n3-4-evidence/provider-handoff-timing-contract.md`) with the provider surfaces
RAMforge now consumes read-only for N3.5.

## 1. What the pinned provider already exposes (verified read-only)

- `Context::decode(&mut self, batch: &Batch) -> Result<()>`
  (`crates/forge-core/src/context.rs:1315`) returns no phase timings.
- `Context::synchronize(&mut self)` (`crates/forge-core/src/context.rs:1162`)
  is void and is a no-op after context quarantine. It cannot report timing or
  failure.
- R15 safety snapshots are available read-only:
  `Context::safety_observation() -> GpuContextSafetyObservation`,
  `Model::safety_observation() -> GpuModelSafetyObservation`, and
  `forge_core::process_safety_observation() -> GpuProcessSafetyObservation`
  (`crates/forge-core/src/gpu/safety.rs:200-239`, `context.rs:742`,
  `model.rs:804`). They expose `health`, `recovery`, `fault_epoch`, `failure`,
  quarantine counters, `can_decode`, `can_destroy_cleanly`,
  `can_open_context`, `can_mutate_mappings`, and per-scope counters.
- Expert transfer accounting is available read-only through
  `GpuRuntime::expert_transfer_stats()` and `expert_transfer_history()`
  (`crates/forge-core/src/gpu/expert_transfer.rs:103-163, 1153-1186`):
  lifetime submitted/completed/failed/unknown bytes/jobs, in-flight,
  unresolved/failed-retained jobs, bounded 64-entry history capacity/entries/
  evictions, and per-job `submitted_ns`, `terminal_ns`, `wait_ns`,
  `duration_ns`, retained/failed flags and `failure`.

## 2. RAMforge N3.5 consumption rules (implemented, no inference)

- Wrapper-boundary timing stays separate and authoritative for what RAMforge
  measures: `provider_decode_call_ns` includes provider `decode` plus selected
  logits materialization; `provider_synchronize_ns` is the explicit
  `synchronize()` wrapper. `provider_timing_available=false`,
  `provider_native_compute_ns=null`, `provider_logits_copy_ns=null`, with an
  explicit source/reason. No proportional split or per-layer inference is used.
- `execution_policy.placement.provider_async_experts` reports provider transfer
  lifetime counters and bounded-history sums separately:
  `provider_transfer_*` fields come from `expert_transfer_stats()`;
  `provider_transfer_history_*` sums and earliest/latest timestamps are over
  only the retained bounded history (currently max 64), never called lifetime
  totals. Sums are omitted/unavailable with explicit notes if the provider API
  rejects observation. `upload_stream_wait_ns_total` is RAMforge bridge
  accounting and is not merged with provider timing.
- `provider_safety` in `status`, `execution_policy`, `provider_safety`
  JSON-lines command and unload reports is a live read-only translation of the
  provider R15 snapshots. Missing context/model observations fail closed in
  RAMforge decisions; RAMforge adds only `sampled_at_unix_ms` as the host
  sampling time. `effective_strategy` additionally requires RAMforge's
  adapter-boundary successful decode counter on the current context.

## 3. Remaining gaps and proposed additive provider API

### 3.1 Explicit per-decode phase timing (extends N3.4 handoff)

Keep the N3.4 proposal: opt-in `Context::decode_timed(&Batch) -> Result<DecodeTiming, Error>`
with non-overlapping provider-measured phases:

```rust
pub struct DecodeTiming {
    pub batch_build_ns: u64,
    pub native_decode_call_ns: u64,       // llama_decode / enqueue boundary
    pub native_synchronize_ns: Option<u64>, // only if provider syncs inside this call
    pub logits_copy_ns: u64,
    pub decode_total_ns: u64,
    pub timing_source: DecodeTimingSource, // provider_measured_explicit
}
```

Required semantics: monotonic provider clock; unmeasurable phases are `None`
or explicitly unavailable (never inferred); async CUDA paths document whether
device completion is inside `native_decode_call_ns`; existing `decode` API,
outputs and errors remain unchanged; timing is opt-in/zero-cost when disabled.
RAMforge maps only explicit provider phases and keeps wrapper fields unchanged.

### 3.2 Transfer queue/copy/synchronization phase breakdown and lifetime timing

Current `wait_ns`/`duration_ns` in `GpuExpertTransferSnapshot` are useful but do
not separate driver queue delay, actual H2D copy, and completion wait, and the
history is bounded to 64 entries. `GpuExpertTransferStats` has lifetime byte/job
counters but no lifetime wait/duration totals or eviction-aware timing summary.

Proposed additive fields/API (keep existing fields):

- `GpuExpertTransferTiming { queue_ns, copy_ns, completion_wait_ns }` on the
  terminal snapshot or an opt-in report, with explicit `None` where the native
  backend cannot isolate a phase.
- lifetime `completed_wait_ns_total`, `completed_duration_ns_total`,
  `failed_wait_ns_total`, and `timing_unavailable_reason` in
  `GpuExpertTransferStats`; these must be clearly distinct from bounded-history
  sums and preserve eviction semantics.
- document the clock domain and reset behavior (tests show timestamps are
  Unix-epoch wall clock nanoseconds; consumers must not use them as monotonic
  duration sources).
- expose retained-failure cleanup outcome/failure cause (beyond the counter) or
  document that failed-retained jobs intentionally persist until process
  restart, so consumers can state whether a bridge can be closed cleanly.

### 3.3 Atomic operation failure + safety observation

`Context::decode` / `synchronize` return no structured failure or safety
snapshot, and `synchronize` is void. A consumer must make a second read-only
safety call after an error to decide whether the context is quarantined. In the
current single-threaded use this is deterministic, but an additive
`decode_timed`/structured error outcome carrying the post-operation
`GpuContextSafetyObservation` (or an explicit sequence/epoch guarantee) would
make failure propagation race-free and machine-checkable without runtime cost
when errors do not occur. Keep existing methods unchanged.

## 4. Acceptance criteria for provider work

1. CPU dense, CPU MoE, CUDA host-resident MoE cache, and external-device expert
   residency all produce explicit phase timing (or explicit partial/unavailable
   markers) with sum of explicit non-overlapping phases <= wrapper total.
2. Transfer stats/history timing is validated under success, failure, retained
   failure, history eviction (>64 jobs), and shutdown; bounded-history sums never
   masquerade as lifetime totals.
3. Safety snapshot ordering after decode failure is deterministic and covered by
   tests for healthy, quarantined, process-latch, and failed-context cases.
4. No change to existing defaults, return types, pins or native behavior until
   separately authorized and validated; RAMforge can then consume additive
   fields with its existing explicit/explicit-unavailable reporting.
