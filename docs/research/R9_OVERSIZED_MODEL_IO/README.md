# R9 — Oversized Model Execution and I/O Optimization

R9 turns the existing working-set, read-pipeline and staged-layer primitives
into an explicit controlled-streaming model, and establishes that the legacy
CPU engine performs genuine out-of-core layer streaming. The ForgeCore path
remains mmap/demand-paged and is not reported as controlled streaming.

## R9 correction and stabilization (2026-12-07)

- Out-of-core evidence is schema 2. It now requires hardware, device, artifact
  identity, measurement method, generation conditions, read-accounting scope
  and an explicit evidence class. Contradictory baselines and analytical claims
  are rejected.
- Baseline comparison requires matching model identity and conditions; schema-1
  baselines remain readable but cannot produce a positive v2 match claim.
- Streaming plans validate component consistency, budgets and reason
  consistency.
- Movement rows carry an execution scope and evidence class; legacy CPU layer
  movement cannot be read as ForgeCore movement, and staging transfer overlap
  is explicitly unvalidated.
- The overlap pipeline now handles consumer failure by joining the reader and
  releasing buffers; regression tests cover reader and consumer failures,
  cancellation and buffer bounds.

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
- **R9-A** access-mechanism taxonomy that separates controlled reads,
  application buffers, prefetch, mmap, page cache, demand paging and
  controlled layer streaming.
- **R9-A/B** legacy CPU layer-streaming plan and real out-of-core evidence
  records (`ramforge run --streaming-evidence`).
- **R9-C** bounded producer/consumer overlap benchmark with buffer ownership,
  backpressure, cancellation and injected read failure.
- **R9-D** per-resource movement capability matrix (validated, unsupported,
  static placement, advisory or requires context reconstruction).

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

## Genuine out-of-core execution (legacy CPU path)

The legacy executor loads one layer, computes it and releases it under the
managed RAM budget. This is real execution, not a plan:

| Model | Managed budget | Model bytes | Managed peak | Output check | Evidence |
|---|---:|---:|---:|---|---|
| Qwen2.5-7B Q4_K_M | 2 GiB | 4,677,120,000 | 1.99 GiB | identical to 6 GiB resident run | `results/out_of_core_7b_2g.json` |
| Qwen2.5-7B Q4_K_M | 6 GiB | 4,677,120,000 | 4.41 GiB | baseline | `results/resident_7b_6g.json` |
| Qwen2.5-1.5B Q4_0 | 512 MiB | 1,066,227,232 | 503.24 MiB | run completes | `results/out_of_core_15b_512m.json` |

Observed 7B behaviour under 2 GiB (release build, 2 generated tokens):

- logical tensor bytes read: 21.92 GiB (5.8× the resident run's 3.65 GiB);
- physical GGUF bytes: 21.92 GiB;
- generation 51.84 s versus 44.22 s resident (17% slower);
- layer loading 10.8 s, layer compute 40.6 s, prompt/prefill 43.0 s;
- output ` beğen beğen` matched the 6 GiB resident run byte-for-byte.

This is slow relative to a 4.68 GB model in RAM but it proves feasibility and
accounting, not performance. The 1.5B run completed in 3.04 s with 4.48 GiB of
logical reads for a 1.01 GiB model.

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

## Coordination benchmark

`ramforge io overlap` measures a serial read/consume loop against a bounded
producer/consumer pipeline. Ownership rules:

- the reporter owns the file handle;
- the reader allocates at most `queue_depth + 1` chunk buffers;
- consumed buffers are recycled through a bounded channel;
- cancellation stops both sides without deadlock;
- injected read failure is returned to the caller.

The consumer is synthetic hashing. It measures read/consume overlap, buffer
bounds and failure recovery; it is not model inference throughput.

Measured on a 64 MiB range of the 7B second shard, 4 MiB chunks, queue depth 4,
4 consumer passes (release build):

| Mode | Wall | Read busy | Consume busy | Throughput | Buffers | In-flight |
|---|---:|---:|---:|---:|---:|---:|
| serial | 48.2 ms | 10.0 ms | 37.9 ms | 1.33 GiB/s | 1 | 4 MiB |
| pipelined | 39.7 ms | 15.3 ms | 37.9 ms | 1.61 GiB/s | 6 | 20 MiB |

Observed 21% wall-time reduction and 25% overlap of the serialized busy time.
Buffer allocation stayed at `queue_depth + 2`, confirming bounded ownership.

## Raw evidence

`results/io_warm_queue1.json`, `results/io_warm_queue4.json`,
`results/io_cold_queue1.json`, `results/io_cold_queue4.json`,
`results/oversized_plan_7b.json`, `results/oversized_plan_32b.json`,
`results/staged_layers_schedule.json`,
`results/out_of_core_7b_2g.json`, `results/resident_7b_6g.json`,
`results/out_of_core_15b_512m.json`, `results/overlap_7b_64m.json`,
`results/streaming_plan_7b_2g.json`, `results/streaming_plan_15b_512m.json`.
A schema-2 evidence example is in the R10 dossier:
`../R10_ARCHITECTURE_CONSOLIDATION/results/r9_evidence_15b_512m_schema2.json`.

## Limitations

- No controlled CPU or GPU weight streaming through ForgeCore at the pin.
  ForgeCore weights, tensor placement and KV remain static; mmap/demand paging
  is OS-controlled, not application-controlled streaming.
- Out-of-core execution is validated only in the legacy CPU engine. It is
  token-serial and reads the working set repeatedly per token.
- No overlap of model compute with layer reads. The coordination benchmark
  overlaps reads with synthetic work only.
- No dynamic weight/layer/KV/expert migration during execution.
- No VRAM out-of-core path; staged layers are static and limited by the
  existing staging engine and safety margin.
- No cache eviction or cache-control experiments.
- No expert-level I/O.
- No Vulkan I/O/placement validation.
- The 32B model was planned but not executed; a 19.85 GB run under 2 GiB is
  projected to take hours per token.

## CLI

```bash
ramforge io streaming MODEL --ram 2GiB --vram 4GiB --chunk 4MiB --queue 4 --json
ramforge io overlap MODEL --bytes 64MiB --chunk 4MiB --queue 4 --consumer-passes 1 --json
ramforge io bench MODEL --bytes 64MiB --chunk 4MiB --queue 4 --iterations 2 --json
ramforge io plan MODEL --ram 8GiB --vram 3GiB --gpu-layers 10 --context 1024 --chunk 4MiB --queue 4 --json
ramforge run MODEL --backend legacy --ram 2GiB --prompt "2 + 2 =" --max-tokens 2 \
  --streaming-evidence results/out_of_core_7b_2g.json
ramforge run MODEL --backend legacy --ram 6GiB --prompt "2 + 2 =" --max-tokens 2 \
  --streaming-evidence results/resident_7b_6g.json
ramforge run MODEL --backend legacy --ram 2GiB --prompt "2 + 2 =" --max-tokens 2 \
  --streaming-evidence results/out_of_core_7b_2g_checked.json \
  --streaming-baseline results/resident_7b_6g.json
```

Staged execution is available through the R7 command:

```bash
ramforge schedule run MODEL --device auto --gpu-layers 5 --staged-layers 6,7 --staged-budget 512MiB --request "..." --json
```
