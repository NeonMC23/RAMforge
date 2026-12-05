# Real Results

Environment re-detected on 2026-12-05:

- Intel Core i5-11400H, 6 physical / 12 logical;
- 15 GiB RAM;
- NVIDIA RTX 3050 Laptop 4 GiB, driver 620.85.02;
- Intel integrated GPU via Vulkan inventory;
- CachyOS, kernel 7.3.7-2-cachyos;
- Rust 1.100.1;
- native pin `7fe450e19305b828c199d602c23a8337aaa1f03b`.

Models: Qwen2.5-1.5B Q4_0, Qwen2.5-7B Q4_K_M (2 shards),
DeepSeek-Coder-V2-Lite Q4_K_M (structural MoE).

## CPU snapshots

Qwen2.5-1.5B, ctx256, 4 threads:

| Phase | Weights | KV | Compute | PSS | Accounted | Unaccounted |
|---|---:|---:|---:|---:|---:|---:|
| model-loaded | 1,060,276,736 | 0 | 0 | 2,009,394,176 | 1,060,276,736 | 949,117,440 |
| steady-state | 1,060,276,736 | 7,340,032 | 39,682,304 | 2,010,065,920 | 1,107,299,072 | 902,766,848 |

Qwen2.5-7B, ctx256, 4 threads, steady-state:

| Weights | KV | PSS | Accounted | Unaccounted |
|---:|---:|---:|---:|---:|
| 4,677,120,000 | 14,680,064 | 7,290,919,936 | 4,732,563,712 | 2,558,356,224 |

The 7B load shows large unaccounted host memory likely dominated by CPU repack
and runtime structures. R4 does not invent a category for it.

## CUDA snapshots

Qwen2.5-1.5B, ctx256:

| Placement | VRAM weights | Host weights | VRAM KV | Host KV | VRAM compute | Host compute | PSS | Unaccounted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full 29L | 929,004,032 | 131,272,704 | 7,340,032 | 0 | 39,288,832 | 820,992 | 679,136,256 | 0 |
| hybrid 14L | 533,883,392 | 526,393,344 | 3,407,872 | 3,932,160 | 39,288,832 | 820,992 | 1,421,580,288 | 313,853,696 |

Hybrid KV was split between host and device — a real observed partial residency,
not a plan.

## Estimate vs measurement

| Configuration | Estimated host | PSS | Error |
|---|---:|---:|---:|
| 1.5B CPU | 2,403,069,696 | 2,010,065,920 | +19.6% |
| 7B CPU | 7,835,674,624 | 7,290,919,936 | +7.5% |
| 1.5B CUDA full | 603,979,776 | 679,136,256 | −11.1% |
| 1.5B CUDA 14L | 1,134,118,144 | 1,421,580,288 | −20.2% |

Weights and KV were exact; total host estimates are conservative for CPU and
optimistic for hybrid CUDA. VRAM estimates were conservative (+44% to +51%).

## Context scaling

`memory calibrate --mode extended --max-contexts 2` at 256/512:

- snapshots: 4 (load+steady per context);
- KV: 7,340,032 → 14,680,064 bytes, exactly doubling;
- duration ~1.7 s;
- no failures.

## KV type

Qwen2.5-1.5B ctx256 q8_0:

- estimated KV 3,899,392 bytes;
- measured KV 3,899,392 bytes.

## Transfer primitives

| Device | Bytes | Iterations | H2D | D2H | Verified |
|---|---:|---:|---:|---:|---|
| CPU | 64 MiB | 5 | 14.84 GB/s | 8.22 GB/s | yes |
| CUDA0 | 64 MiB | 5 | 2.96 GB/s | 1.73 GB/s | yes |

These are raw tensor transfers, not weight movement.

## Plans

- CPU-only, no performance evidence: CPU selected, no speed claim, calibration
  recommended.
- CPU with R2 evidence: CPU selected with 33.71 tok/s predicted.
- CUDA full with R2 evidence: `gpu-29l` selected, 126.75 tok/s predicted,
  confidence 7,800 bps.
- CUDA with `--max-vram 1G`: `gpu-29l` rejected (1.403 GB estimate); CPU
  selected with 33.71 tok/s predicted.

## MoE

DeepSeek-Coder-V2-Lite structural:

- 64 experts, 6 used;
- 27 layers;
- 9,527,361,536 routed-expert bytes;
- 270,876,672 shared-expert bytes;
- per-expert 0..6,307,840 bytes;
- active fraction 937 bps;
- `executable = false`.

A synthetic routing fixture exercised hot-expert/working-set logic (63,078,400
bytes for 10 observed experts at capacity 16); it is not real routing evidence.

## Pressure

- CPU process: host used ~40%, device unknown, normal.
- CUDA process: host ~46%, device ~5%, normal.

## Persistence

Final stores contain performance records (when reused), memory snapshots, plans,
MoE profiles and transfer measurements. Old R3 stores load with an empty memory
domain.
