# R9 — Oversized Model Execution and I/O Optimization

R9 adds storage-aware working-set intelligence, a bounded real read pipeline,
an oversized-placement planner and integration with the existing staged-layer
execution path.

## Implemented

- GGUF-derived working set:
  - model, tensor payload, persistent bytes;
  - per-layer tensor bytes and counts;
  - KV and scratch estimates;
  - total required bytes.
- Storage descriptor with class, capacity, measured read/write rate and
  confidence.
- Oversized strategies:
  - fully resident host;
  - fully resident GPU;
  - static hybrid;
  - controlled layer streaming (only when explicitly supported);
  - memory-mapped demand paging;
  - infeasible.
- I/O pipeline plan with chunk size, queue depth, prefetch window, bounded
  buffers, expected read time and overlap flag.
- Real bounded read pipeline using positional reads and concurrent workers.
- Physical read (`/proc/self/io read_bytes`) vs logical/rchar distinction.
- Staged-layer execution integration through the existing forgeCORE staging
  path; real resident layers and graph rebuilds are reported.
- Persistence in `runtime.io_runs`.

## Measured I/O

### Warm/cache-served

Qwen2.5-1.5B file, 64 MiB × 2 iterations:

| Queue depth | Effective throughput | Physical read bytes |
|---:|---:|---:|
| 1 | 7.75 GB/s | 0 |
| 4 | 10.07 GB/s | 0 |

These are cache-served, not physical NVMe claims.

### Cold/physical

Qwen2.5-Coder-32B file, 512 MiB ranges at distinct offsets:

| Queue depth | Offset | Effective throughput | Physical read bytes |
|---:|---|---:|---:|
| 1 | 0 | 3.05 GB/s | 533 MB |
| 4 | 2 GiB | 3.13 GB/s | 537 MB |
| 1 | 4 GiB | 2.80 GB/s | 542 MB |
| 4 | 6 GiB | 3.10 GB/s | 537 MB |

Cold concurrency gave a modest gain; cache-served reads gave a larger gain.
The benchmark does not evict caches and labels cache state from physical reads.

## Oversized plans

- Qwen2.5-7B, 8 GiB host / 2 GiB VRAM: selected fully resident host because the
  working set is about 4.97 GB. Static hybrid was infeasible because VRAM
  required about 2.18 GB against a 2 GiB budget.
- Qwen2.5-Coder-32B, 8 GiB host / 3 GiB VRAM: selected `mmap_demand_paging`
  because controlled CPU layer streaming is unavailable in the ForgeCore path.
  The plan explicitly warns that VM demand paging is not controlled streaming.

## Real staged layers

CUDA scheduler run with `--gpu-layers 5 --staged-layers 6,7 --staged-budget
512MiB`:

- resident staged layers: `[6,7]`;
- resident staged bytes: 52,683,264;
- staging allocations: 2;
- graph rebuilds: 2;
- transfer/compute overlap: false.

This is static staged-layer execution through the existing staging engine, not
dynamic weight migration or CPU out-of-core streaming.

## Raw evidence

`results/io_warm_queue1.json`, `results/io_warm_queue4.json`,
`results/io_cold_queue1.json`, `results/io_cold_queue4.json`,
`results/oversized_plan_7b.json`, `results/oversized_plan_32b.json`,
`results/staged_layers_schedule.json`.

## Limitations

- No controlled CPU out-of-core layer streaming through ForgeCore at the pin.
- No full model streaming execution; the 32B model was not loaded.
- The read pipeline is a bounded prefill/read primitive, not an execution
  pipeline with compute overlap.
- No cache eviction or cache-control experiments.
- No expert-level I/O.
- No Vulkan I/O/placement validation.
- Static staged layers are limited by the existing staging engine and safety
  margin.

## CLI

```bash
ramforge io bench MODEL --bytes 64MiB --chunk 4MiB --queue 4 --iterations 2 --json
ramforge io bench MODEL --offset 2GiB --bytes 512MiB --chunk 4MiB --queue 4 --json
ramforge io plan MODEL --ram 8GiB --vram 3GiB --gpu-layers 10   --context 1024 --chunk 4MiB --queue 4 --json
ramforge io history --performance-profile STORE.json --limit 20
```

Staged execution is available through the R7 command:

```bash
ramforge schedule run MODEL --device auto --gpu-layers 5   --staged-layers 6,7 --staged-budget 512MiB --request "..." --json
```
