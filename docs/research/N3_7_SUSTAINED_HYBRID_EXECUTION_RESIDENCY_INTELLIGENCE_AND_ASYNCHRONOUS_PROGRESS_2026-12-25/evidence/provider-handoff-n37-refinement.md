# FC-N3.6-01 / N3.7 consumer refinement — native residency telemetry, async transfer progress and overlap contract

**Status:** focused refinement of open forgeCORE issue #20 (FC-N3.6-01), based on N3.7 consumer requirements and pinned-source inspection. No forgeCORE/native implementation, branch, pin, patch, manifest or artifact change is authorized or performed by this record. Provider pin `fce6ffce74214aef90be996d4854395aaf85ca02`; native `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c` unchanged. Distinct from open #19 (FC-N3.5-01 decode/transfer phase timing + atomic safety snapshot), #14, #1 and RAMforge #10.

## 1. RAMforge consumer and affected paths

- Provider-native host-resident MoE cache path: `gpu_partial_host_resident_moe_cache` / `InferenceService::hybrid_pipeline_report()`, `ExecutionPolicyReport.placement`, `PipelineCacheSummary`, `SessionPerformanceSummary` and JSON-lines `hybrid_pipeline`/`execution_policy`.
- External callback-scoped expert path: `CudaDynamicExpertHandler` provider-async upload loop, `GpuExpertPendingUpload::query()/wait()`, `ProviderAsyncExpertSummary`, `HybridPipelineReport.transfers.provider_async_experts`, and the bounded drain/progress scheduler added in N3.7.
- Staged-layer path: `InferenceService::prepare_staged_pipeline` / `commit_staged_pipeline` / `abort_staged_pipeline`, `StagingLifecycleStatus`, `StagedLayerTransferSummary` and staged residency entries in `HybridPipelineReport`.

## 2. Verified pinned limitations (read-only inspection)

1. **Native MoE cache state is private/unavailable.** `ContextOptions` exposes `moe_cache_size`/`moe_cache_cpu_share` only (`crates/forge-core/src/context.rs:284-288`). In native `src/src/llama-moe-cache.cpp`, `llama_moe_cache::impl` holds `stats_small` (hits/misses/cpu/bytes), `stats_large`, `stats_copy` and `moe_cache_reader` bytes, and `log_stats()` emits them to logs; no public C header or forgeCORE Rust API returns occupancy, entries, hits/misses, uploads, evictions, upload bytes or direct-I/O bytes. `memory_breakdown()` exposes allocated cache buffers/capacity, not live cache content/activity. RAMforge reports `telemetry_available=false` with null observations and configured/admitted bytes separately.
2. **Expert transfer job progress is terminal-only.** ForgeCORE `GpuRuntime::submit_expert_transfer` returns a provider-owned `GpuExpertTransferJob` on its provider transfer stream + completion fence with `GpuExpertTransferCapabilities { host_to_device: true, in_flight_cancellation: false, provider_owned_stream: true, provider_owned_completion_fence: true, borrowed_host_source: false }`. `query()` reports terminal Completed/Failed/Pending only; `wait()` blocks for terminal proof; `wait_timeout()` polls; there is no copied-bytes/queued/running/phase progress or explicit overlap/order guarantee with native compute. The callback-scoped `GpuExpertDemandHandler` executes synchronously inside the decode callback before native consumption; RAMforge must finish uploads and bind before returning. No cross-layer transfer/compute overlap is claimed. N3.7's progress-aware drain polls `query()` and retires already-completed jobs through `wait()` proof before blocking; this is bounded queue progress, not compute overlap.
3. **Staged-layer overlap is reported unsupported.** Native `llama_staging_state.transfer_compute_overlap_supported` is 0; `stage_layer_pending_cuda` allocates/fills a pending slot that is not referenced by the active graph, but commit requires graph invalidation and no in-flight execution and native exposes no explicit ordering/completion dependency between a RAMforge staging-engine H2D on its private stream and active native compute. RAMforge can observe pending-slot residency and staging-engine `query()` progress (`prepared_without_submitted_transfer`, `host_read_job_pending`, `device_transfer_in_flight_unproven_overlap`, `device_transfer_completed_awaiting_commit`) but does not convert in-flight state into an overlap claim.

## 3. Exact additive provider requirements

### A. Native MoE cache observation API (refine #20 item 1/2/3)

Provide an availability-tagged, read-only `Context` (optionally `Model`/runtime) observation with explicit unavailable/`None` semantics:
`contract_version`, `available`, `unavailable_reason`, `configured_bytes`, `capacity_bytes`, `resident_entries`, `resident_bytes`, `host_entries`, `host_bytes`, `device_entries`, `device_bytes`, `hits`, `misses`, `cpu_share_uploads`, `upload_bytes`, `evictions`, `evicted_bytes`, `direct_io_bytes`, plus an observation epoch/sequence or documented reset/lifetime semantics and atomic post-decode association (or ordering guarantee) so a decode failure/quarantine cannot leave cache state stale. Unsupported fields must be `None`/unavailable, never fabricated as zero. Lifetime vs current/request-scoped values must be distinguishable. Optional bounded cache lifecycle events are useful but lower priority than the snapshot.

### B. Async expert-transfer progress / overlap contract (coordinated with #19)

Add either explicit capability/ordering guarantees or explicit unsupported markers:
- Progress observation per job (queued/copying/completed/failed, bytes copied vs total, optional phase timestamps) without requiring blocking `wait()`;
- Explicit statement and, if supported, contract for independent progress/overlap between provider transfer streams and native compute; explicit readiness/dependency tracking and synchronization boundary before native consumption; no overlap claim from `Pending` submission or elapsed time alone;
- Cancellation/failure semantics with in-flight work (currently `in_flight_cancellation=false`), retained-failure observability and cleanup outcome;
- Lifetime/ownership rules for source/destination retention and safe unload/shutdown while jobs are pending (provider remains sole owner of native lifetime/completion/quarantine).
If overlap is not supported/guaranteed, keep it explicitly unsupported and reject/queue deterministically; RAMforge will not emulate provider completion or overlap.

### C. Staged-layer overlap/completion observability (refine #20 item 4, separate decision)

If transfer/compute overlap for staged layers is desired later, expose an explicit capability plus readiness/completion-dependency observation and ordering contract between pending-slot transfer progress and active graph execution, including failure/cancellation/shutdown behavior. Until then `transfer_compute_overlap_supported=false` remains authoritative and RAMforge reports only pending residency/in-flight progress and commit-time completion proof.

## 4. Ownership, validation and compatibility

- Provider/native remain sole owners of cache content/replacement, transfer streams/fences, completion proof, leases, safety/quarantine and native resource release; RAMforge must not duplicate those mechanisms or infer missing facts.
- Additive semver-compatible API/defaults; no existing return type or native behavior change until separately authorized and published under forgeCORE's own process.
- Acceptance evidence required: CPU dense/no-cache, CPU MoE where applicable, CUDA host-resident cache and external strategy; warm/cold requests, cache-size changes, eviction >capacity, repeated sessions, context reset, unload/reload; unavailable telemetry not zero; lifetime vs bounded/current values distinct; transfer progress/backpressure/failure/retry/unload while work pending; staged pending commit/invalidation/abort and overlap capability truthfully reported.
