# R9 Architecture

## Working-set derivation

`runtime_working_set` reads GGUF tensor descriptors:

- total tensor payload;
- per-layer bytes by `blk.N.*` or `model.layers.N.*`;
- persistent bytes = total − layer bytes;
- KV from `kv_intel` for context and sequence count;
- scratch allowance (256 MiB) explicitly labelled analytical.

Sharded models are merged through the existing model-set discovery path, so
shard identity and tensor sizes are retained.

## Placement strategies

`plan_oversized` evaluates:

1. fully resident host;
2. fully resident GPU;
3. static hybrid by offloaded layer fraction;
4. controlled layer streaming only when the caller reports a safe path;
5. memory-mapped demand paging;
6. infeasible.

It returns every candidate with feasibility, host/VRAM/storage requirements and
a reason. A feasible plan is not automatically the fastest plan.

For the current ForgeCore path, `controlled_layer_streaming_supported=false`.
The planner therefore reports mmap demand paging for models above memory, with
an explicit warning that it is not controlled streaming.

## I/O planning

`plan_io_pipeline` selects:

- `MinMemory`: one prefetch buffer, sequential policy;
- `MinLatency`: queue-depth windowed prefetch;
- `MaxThroughput`: two windows;
- `Balanced`: pressure-aware window.

The plan records chunk size, queue depth, number of buffers, buffer bytes,
storage descriptor, expected chunk/layer read time and whether overlap is
supported. Overlap is false unless controlled layer streaming is explicitly
supported.

## Real read pipeline

`run_read_pipeline`:

- opens the file read-only;
- clamps requested bytes to file bounds;
- spawns `queue_depth` workers;
- each worker reuses one chunk buffer and performs `pread` at assigned offsets;
- a bounded sync channel carries read completions;
- joins workers, detects short reads and errors;
- records logical bytes, physical `read_bytes`, `rchar`, duration, throughput,
  chunk latency median/max and cache classification.

No writes, cache eviction, filesystem changes or destructive operations occur.

## Staging integration

`schedule run` accepts `--staged-layers`, `--staged-budget` and `--staged-auto`.
It passes a `StagingRequest` to `InferenceService` before load. The resulting
`staged_layers` and `StagingLifecycleStatus` are returned and persisted in the
scheduler run. This is the existing bounded staged-layer path, not dynamic
weight migration.

## Integration with R7/R8

- R7 scheduler decides which requests can execute.
- R8 admission/residency plan informs memory feasibility and static placement.
- R9 working set and I/O plan describe storage pressure and read strategy.
- `UnifiedPlanner` returns one plan containing batch, admission snapshot,
  residency decisions and I/O plan.
- `schedule run` executes that batch and records scheduler, residency and I/O
  evidence.

## Boundary

R9 does not add native FFI. It uses forgeCORE/forge-staging and RAMforge file
APIs. It does not claim controlled out-of-core execution where only mmap or
static staged layers exist.
