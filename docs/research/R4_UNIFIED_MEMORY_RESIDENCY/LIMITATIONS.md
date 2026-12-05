# Known Limitations

## Implemented but approximate

- Compute-buffer estimate is not a native allocation.
- CPU repack overhead is a 50% planning assumption.
- Host/VRAM estimates can under- or over-predict; measured error is reported.
- Unaccounted process memory is derived, not a native category.
- Per-layer/tensor placement in the estimate is a ratio, not a native layout.
- Pressure classification does not observe fragmentation.
- Transfer benchmark is raw tensor copy, not model-weight movement or overlap.

## Implemented but not fully validated

- Hybrid KV split is observed in one CUDA configuration; it is not generalized.
- Partial hardware transfer is not tested (one machine).
- Multi-GPU memory snapshots are supported structurally but not demonstrated.
- MoE routing profile CLI was exercised with a synthetic fixture; real routing on
  the available 9.7 GB MoE model was not run due resource constraints.
- Storage-backed execution was not benchmarked; mmap is not claimed fast.

## Unsupported

- Dynamic weight movement.
- Dynamic layer movement.
- Dynamic KV relocation.
- Expert-granular prefetch/eviction.
- Complete native allocator/fragmentation accounting.
- Physics-level bandwidth prediction independent of measurement.
- Guaranteed allocation success from an estimate.

## Deferred

- Applying a memory plan to a live model.
- Automatic pressure actions (evict, reduce context, change KV precision).
- Complete per-tensor residency map for all backends.
- Full out-of-core working-set simulation.
- MoE physical residency prototype.
- Cross-machine memory transfer.
- Continuous memory telemetry service.
