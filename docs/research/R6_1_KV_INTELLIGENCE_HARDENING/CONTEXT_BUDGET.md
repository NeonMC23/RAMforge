# Context Budget and Objective Selection

## What the budget now includes

R6's `kv budget` fitted only KV bytes. R6.1 defaults to a full memory estimate:

```
host required = host weights + repack + host KV + host compute + overhead + staging
VRAM required = device weights + device KV + compute + staging
```

The KV term is padding-, sequence-, format- and placement-aware. For hybrid
layer splits, KV is divided by the offloaded layer share.

`--kv-only` restores the old KV-only view for users who want to isolate cache
cost.

Budget tier:

- CPU / 0 GPU layers: host RAM.
- GPU / offloaded layers: VRAM. The current budget command checks the selected
  tier, not both host and VRAM simultaneously.

## Search correctness

The search is a bounded binary search over requested context:

- low bound 1;
- high bound `min(model context maximum, --max-context, u32::MAX)`;
- each candidate recomputes weights, KV, compute, overhead and placement;
- the predicate is "required tier bytes <= usable budget".

The memory terms are non-decreasing in context for the analytical model. The
search refuses to guess when the model context maximum is absent; it uses a
1,048,576-token safety cap.

Rounding and padding are part of every candidate. The search does not treat
requested context as allocated context.

## Objectives

| Objective | Ranking |
|---|---|
| `max-context` | largest fitted context |
| `max-sequences` | largest sequence count, then context, then lower memory |
| `min-memory` | smallest required tier bytes |
| `balanced` | context × sequences / required bytes |

`--min-context` filters options before ranking. Reduced-precision options are
only ranked when complete evidence exists and the status is exact (or
similarity-validated with explicit allowance). Unquantized F16/F32 options are
reference-class.

When no option meets the minimum, the command reports no recommendation rather
than silently lowering the requirement.

## Measured example

Qwen2.5-1.5B, `--ram 4GiB --reserve 1GiB`, context cap 8192:

| Mode | Selected | Context | KV | Host required |
|---|---|---:|---:|---:|
| full memory | f16, 1 seq | 8192 | 234,881,024 | 2,630,864,640 |
| `--kv-only` | f16, 1 seq | 8192 | 234,881,024 | same estimate table, but ranking uses KV |

The full-memory result is the realistic one: weights and overhead dominate at
small context. The KV-only result is useful for cache analysis but is not a
feasibility claim.

## Unified KV

`kv budget --kv-unified` uses the unified cell budget. At context 512 with 8
sequences, split KV allocates 2048 cells while unified allocates 512; the budget
therefore fits a larger unified sequence set for the same KV bytes.

## What is not claimed

- The full-memory estimate is still analytical; native allocation observations
  are authoritative.
- GPU mode checks VRAM, not the sum of host and VRAM constraints. Users with
  tight host RAM should check both R5 preflight and native observations.
- Batch/micro-batch affect compute buffers in the estimate; they do not change
  KV cell count.
- Performance objectives are not part of `kv budget`; R5 execution planning
  remains responsible for throughput/TTFT ranking with R2 predictions.
