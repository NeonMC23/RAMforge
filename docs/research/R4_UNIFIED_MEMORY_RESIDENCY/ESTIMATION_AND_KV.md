# Estimation and KV-Cache Intelligence

## Inputs

- `ModelProfile` and `ModelRequirements` from exact GGUF metadata.
- Context, batch, sequence count and KV types.
- GPU layer count and whether KV is on device.
- Repacking assumption for CPU execution.

## Formula

```text
weights          = GGUF tensor payload bytes (fallback file size)
kv               = architecture-derived KV for the padded allocated cell count
                   (R6 correction: sequences partition the cell budget; they do
                   not multiply the total byte count)
compute          = 256 MiB + 32 KiB per 1,024 context (estimate)
runtime overhead = 512 MiB
repack overhead  = 50% of host weights when CPU repacking
staging          = 64 MiB when GPU layers > 0
host_required    = host weights + repack + host KV + host compute + overhead + staging
vram_required    = device weights + device KV + compute + staging
```

The compute term is an explicit estimate. Backend alignment, allocator metadata
and fragmentation are not exact.

## KV accounting

KV uses layer count, KV head count, head dimension, context, KV dtype and
sequence count. The estimate is exact for the tested Qwen architectures because
the metadata exposes all required dimensions.

> **R6 correction (2026-12-05).** Native measurement showed that
> `n_seq_max` partitions the padded KV cell budget; it does not multiply total
> KV bytes. R6 also models the native 256-token padding. See
> `docs/research/R6_ADVANCED_KV_CONTEXT_INTELLIGENCE/ALLOCATION_AND_CONTEXT.md`.
>
> **R6.1 correction (2026-12-06).** With KQV offload enabled, KV follows the
> offloaded layer share; a hybrid layer split places only that fraction in
> VRAM. The estimate now splits KV proportionally instead of charging all KV
> to the device. Unified KV storage is also modelled and measured. See
> `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/`.

Measured comparisons:

| Model / configuration | Estimated KV | Measured KV | Error |
|---|---:|---:|---:|
| Qwen2.5-1.5B, ctx256, f16 | 7,340,032 B | 7,340,032 B | 0 |
| Qwen2.5-1.5B, ctx512, f16 | 14,680,064 B | 14,680,064 B | 0 |
| Qwen2.5-1.5B, ctx256, q8_0 | 3,899,392 B | 3,899,392 B | 0 |
| Qwen2.5-7B, ctx256, f16 | 14,680,064 B | 14,680,064 B | 0 |
| Qwen2.5-1.5B CUDA full ctx256 | 7,340,032 B | 7,340,032 B | 0 |

Context scaling: 256→512 doubled KV exactly, as expected. KV q8_0 reduced it to
53.1% of f16 in the estimate and measurement.

## Weight estimation

Tensor payload bytes matched measured tensor-storage sums exactly:

| Model | Estimated weights | Measured weights |
|---|---:|---:|
| Qwen2.5-1.5B | 1,060,276,736 | 1,060,276,736 |
| Qwen2.5-7B | 4,677,120,000 | 4,677,120,000 |

The device/host split differs from a naive layer-fraction model. In CUDA full
offload, 131,272,704 bytes remained host-resident (embedding/output and
non-layer tensors), while the estimate assumed all weights on device.

## Total estimate accuracy

| Configuration | Estimated host | Measured PSS | Error |
|---|---:|---:|---:|
| 1.5B CPU ctx256 | 2,403,069,696 | 2,010,065,920 | +19.6% |
| 7B CPU ctx256 | 7,835,674,624 | 7,290,919,936 | +7.5% |
| 1.5B CUDA full | 603,979,776 | 679,136,256 | −11.1% |
| 1.5B CUDA 14 layers | 1,134,118,144 | 1,421,580,288 | −20.2% |

VRAM estimates are conservative:

| Configuration | Estimated VRAM | Measured native VRAM components | Error |
|---|---:|---:|---:|
| 1.5B CUDA full | 1,403,169,280 | 975,632,896 | +43.8% |
| 1.5B CUDA 14 layers | 873,030,912 | 576,580,096 | +51.4% |

The overestimate comes from weight-share assumptions, compute estimate, staging
and alignment. A conservative overestimate is safer for feasibility than an
underestimate, but it is not an exact allocation prediction.

## Unaccounted memory

Measured PSS exceeded non-overlapping native components:

- 1.5B CPU: ~903 MB unaccounted;
- 7B CPU: ~2.56 GB unaccounted;
- CUDA 14 layers: ~314 MB unaccounted.

Likely contributors include CPU weight repacking, allocator metadata,
tokenizer/runtime structures and page-cache duplication. R4 does not manufacture
an exact category for this gap; it labels it inferred/unaccounted.

## Limitations

- Compute buffers are not modelled exactly.
- CPU repack factor is a 50% planning assumption.
- Output/embedding host residency is not modelled per tensor.
- Fragmentation is not observable.
- Storage-backed mmap page residency is not predicted.
- KV offload for hybrid placement can split KV between host and device; the
  estimate assumes one side based on `offload_kqv`.
