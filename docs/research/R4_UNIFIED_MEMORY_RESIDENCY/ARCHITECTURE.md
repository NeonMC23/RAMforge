# Architecture and Memory Model

## Audit result

R4 reuses existing RAMforge systems rather than replacing them:

- `machine_profile` and `profiling::HardwareProfile` for hardware/tier capacity;
- `model_requirements` for exact weight payload and architecture-derived KV;
- `memory_hierarchy` categories and placement concepts;
- `memory_ledger` and `memory_report` for process/memory accounting;
- `page_residency` for mapped-page observation and release;
- `residency_engine` for lifecycle/capability concepts;
- `host_staging` for pinned/staging behavior;
- `moe_routing` for expert layout, routing aggregates and advisory policy;
- R2 predictor and R3/R3.1 persistence for evidence;
- forgeCORE model/context breakdown, tensor storage and tensor transfer APIs.

New code is in `crates/ramforge-runtime/src/memory_intel/`.

## Unified representation

`MemoryTier`:

- DeviceVram
- HostRam
- HostPinned
- MappedFile
- PageCache
- Storage
- Unknown

`ComponentKind`:

- Weights
- KvCache
- ComputeBuffers
- BackendWorkspace
- Staging
- Metadata
- Tokenizer
- MappedFile
- ProcessTotal
- MoeExperts
- Other
- Unaccounted

`MeasurementBasis`:

- Measured
- Allocated
- Reserved
- Mapped
- Estimated
- Inferred

A `MemoryComponent` records kind, tier, device, bytes, basis, source,
confidence, overlap and detail. Overlap is explicit: process totals and mapped
pages are not summed with the components they contain.

## Snapshot

`MemorySnapshot` contains model/hardware/runtime identity, backend, devices,
context and GPU-layer placement, phase (`model-loaded` or `steady-state`),
capacities, components, process RSS/PSS, unaccounted bytes, notes and
limitations.

`accounted_bytes()` excludes overlapping components and `Unaccounted` itself.
The unaccounted component is a derived gap, not a measured allocator category.

## Real snapshot source

`InferenceService::memory_observation()` combines:

- `ForgeCoreModel::memory_breakdown()` — native model bytes by buffer type/device;
- context `memory_breakdown()` — context/KV and compute bytes;
- `tensor_storage()` — tensor-to-buffer ownership, layer, host/file-backed flags
  and tensor/buffer bytes;
- `model_mapping_residency()` — mapped/resident/PSS pages;
- `process_memory_split()` — process RSS/PSS.

A snapshot is built from that observation plus hardware/model identity. No
component is invented from aggregate RSS.

## Accounting method

1. Sum tensor-storage bytes by tier/device as measured weights.
2. Add native model buffer totals as allocated backend workspaces, marked
   overlapping with tensor storage.
3. Add native context `context_bytes` as KV/context allocation.
4. Add native `compute_bytes` as compute buffers.
5. Add mapped resident pages as mapped-file, marked overlapping with RSS.
6. Add process PSS/RSS as process total, marked overlapping.
7. Add structural MoE expert bytes as an estimated, overlapping subset of
   weights.
8. Compute unaccounted = process total − non-overlapping components.
9. Exclude overlap and unaccounted from accounted totals.

This avoids adding RSS + mapped pages + model buffers + tensor bytes as if they
were independent.

## Estimate

`MemoryEstimate` contains weights, KV, compute, runtime overhead, repack
overhead, staging, host requirement, VRAM requirement, per-layer bytes,
confidence, assumptions and unknowns.

- weights use GGUF tensor payload bytes;
- KV uses `ModelRequirements` and KV-type accounting;
- compute is an explicit estimate, not a measurement;
- CPU repack overhead is estimated at 50% of host weights when repacking;
- staging is 64 MiB when GPU layers are used;
- runtime overhead is 512 MiB;
- confidence is lower when metadata or KV is unknown.

## Residency

`ResidencyState` distinguishes unloaded, loading, host resident, pinned, device
resident, partially resident, mapped, storage-backed, evicting, transferring,
unknown and unsupported.

`MemoryPlan` contains candidate placements, estimates, predicted performance,
feasibility, rejection reasons, capabilities, unsupported operations,
explanations and calibration recommendation. It is advisory.

## Persistence

The existing `PerformanceProfileStore` gains a typed `memory` domain:

- snapshots;
- plans;
- memory calibration runs;
- MoE profiles;
- transfer measurements.

Performance records, quality runs, calibration history and memory evidence stay
distinct.
