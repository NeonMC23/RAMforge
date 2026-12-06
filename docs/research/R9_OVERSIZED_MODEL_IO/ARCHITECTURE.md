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

## Access and movement model (R9-A/R9-D)

`runtime_intel::streaming` records what each access mechanism can and cannot
guarantee:

- ordinary positional reads and buffered reads are application-controlled;
- explicit prefetch and pinned staging are controlled but bounded by budget;
- mmap, page cache, kernel readahead and demand paging are not controlled;
- controlled layer streaming is the only validated out-of-core execution
  mechanism, and only in the legacy CPU engine.

The movement matrix is per resource (weights, layers, tensors, KV blocks,
experts, staging buffers, prefix state) and per direction (storage→RAM,
RAM→VRAM, VRAM→RAM, RAM→storage, during execution, verified release). Unknown
or missing native operations are reported as `unsupported`, `advisory-only`,
`static-placement-only` or `requires-context-reconstruction`, never as
validated movement.

## Out-of-core evidence (R9-B/R9-E)

`ramforge run --backend legacy --streaming-evidence PATH` writes a versioned
record containing:

- model bytes and managed RAM budget;
- managed peak and process RSS;
- logical tensor bytes and physical GGUF bytes;
- generation wall time and output text;
- an `out_of_core` flag that must agree with `model_bytes > ram_budget_bytes`;
- an optional baseline output and equality result.

The record is rejected if the managed peak exceeds the declared budget or if
the out-of-core flag disagrees with the byte comparison. A run whose model fits
in RAM is still recorded, but as resident, never as out-of-core.

## Coordinated read/consume pipeline (R9-C)

`run_overlap_pipeline` implements two modes over the same byte range:

- `Serial`: one buffer, read then consume;
- `Pipelined`: one reader thread, a bounded sync channel of `queue_depth`,
  recycled chunk buffers and a consuming thread.

The report records wall time, read-busy time, consume-busy time, throughput,
allocated/reused buffers, peak in-flight bytes, short reads and cancellation.
The consumer is synthetic hashing, so the result is coordination evidence, not
model inference. Controlled entry points accept a cancellation token and an
injected failure chunk; both are covered by tests.

## ForgeCore boundary

The pinned forgeCORE/native path exposes model load, context creation, batch
decode and staging of complete layers. It does not expose per-layer weight
replacement, KV migration or expert paging during execution. R9 therefore
reports ForgeCore weights/tensors/KV as static or unsupported, and does not
route the legacy layer-streaming engine through forgeCORE merely to claim
uniformity.

