# ForgeCORE handoff — native MoE cache residency/telemetry and staged-layer orchestration observability (N3.6)

Status: focused proposed provider/capability refinement. RAMforge did **not**
change the forgeCORE pin (`fce6ffce74214aef90be996d4854395aaf85ca02`),
native tree, patches, manifests or artifacts for N3.6. Nothing in this record
authorizes provider or native implementation. This is distinct from
FC-N3.5-01 (forgeCORE #19: decode timing, transfer phase/lifetime timing,
atomic safety snapshot), #14 (ExpertStreaming registration ordering/cleanup),
#1 (old dynamic-expert audit) and RAMforge #10 (broad dynamic-expert handoff).

## Verified current provider surfaces (read-only inspection)

- `ContextOptions` exposes `moe_cache_size` and `moe_cache_cpu_share`
  (`crates/forge-core/src/context.rs:284-288`). Native logs report cache
  configuration and hit/miss/direct-I/O counters, but the pinned public Rust
  API exposes no read-only observation of runtime native MoE cache occupancy,
  entries, capacity in use, hits, misses, CPU-share uploads, evictions, upload
  bytes, or direct-I/O bytes. RAMforge N3.6 therefore reports configured/
  projected cache bytes as configuration evidence only and marks runtime cache
  telemetry **unavailable (null), not zero**.
- Host-resident routed-expert tensor placement is verifiable through
  provider model tensor-storage readback (`host_resident_tensor_patterns` +
  tensor storage observations). That confirms static host/file-backed storage,
  not per-expert runtime demand/window residency.
- Staged-layer APIs exist (`stage_layer_pending_cuda`, pending/resident layer
  info, graph invalidation/commit, standby/pool state) and are wrapped by
  RAMforge. Provider state reports `transfer_compute_overlap_supported=false`;
  RAMforge does not claim transfer/compute overlap. Staged transfer timing is
  available only at RAMforge wrapper boundaries; provider-native phased
  timing/completion observation remains covered by #19, not duplicated here.
- External callback-scoped expert residency exposes provider transfer stats/
  history and safety snapshots already consumed by RAMforge; FC-N3.5-01 #19
  remains open and unimplemented at the pinned revision.

## Proposed additive work (independently actionable)

1. **Read-only native MoE cache observation API on `Context` (and optionally
   `Model`/runtime):** return an explicit availability-tagged snapshot, e.g.
   `MoeCacheObservation { contract_version, available: bool,
   unavailable_reason: Option<String>, configured_bytes: u64,
   capacity_bytes: u64, resident_entries: u64, resident_bytes: u64,
   host_entries: u64, host_bytes: u64, device_entries: u64, device_bytes: u64,
   hits: u64, misses: u64, cpu_share_uploads: u64, upload_bytes: u64,
   evictions: u64, evicted_bytes: u64, direct_io_bytes: u64 }`, with optional
   per-request/delta counters or a sequence/epoch so consumers can separate
   lifetime from current readings. Unsupported/unknown fields must be explicitly
   `None`/unavailable, never fabricated as zero.
2. **Native cache lifecycle/residency events (optional read-only):** bounded
   history of cache admission/eviction/upload events or aggregate phase timing
   (queue/fill/upload/sync) so RAMforge can distinguish provider-owned cache
   activity from RAMforge admission/config intent without duplicating cache
   management. Align clock/reset/bounded-history semantics with FC-N3.5-01.
3. **Atomic post-decode observation:** include the cache observation (or an
   explicit epoch/order guarantee) in a structured decode outcome, so
   residency/execution state after decode failure/quarantine cannot be stale.
4. **Native staged-layer completion/overlap contract (separate decision):**
   if transfer/compute overlap is desired later, define explicit overlap and
   completion-progress observation; do not claim overlap until provider-native
   completion dependencies are exposed and tested.

## Suggested acceptance criteria for any separately authorized provider work

- CPU dense (no cache), CPU MoE (if applicable), CUDA host-resident MoE cache
  and external strategy report either an explicit native cache snapshot or
  explicit unavailable state; hit/miss/eviction/upload counters validated
  against native behavior under warm/cold requests, cache-size changes,
  eviction (>capacity), repeated sessions and unload/reload.
- Tests prove unavailable telemetry is not zero and that lifetime vs
  request-scoped/cache-current values cannot be conflated.
- No existing API/return type/native behavior changes until authorized,
  validated and published under the provider's own process; RAMforge can then
  replace current `telemetry_available=false` placeholders with provider facts
  while keeping requested/admitted/verified/effective distinctions.
