# Allocation Validation

## Formula

For each side (K and V):

```
quantized: side = layers * kv_heads * ceil(head_dim / 32) * block_bytes
scalar:    side = layers * kv_heads * head_dim * element_bytes
K/V bytes = side * allocated_cells
total     = K_bytes + V_bytes
```

`allocated_cells` is the split or unified cell count from
[ARCHITECTURE_AND_SEQUENCES.md](ARCHITECTURE_AND_SEQUENCES.md).

Block bytes at the pin: `q8_0 34`, `q5_1 24`, `q5_0 22`, `q4_1 20`,
`q4_0 18`; F16/BF16 2 bytes per element, F32 4.

Quantization padding is applied per head, not over a flattened tensor.

## CPU format matrix

Qwen2.5-1.5B, context 256, 1 sequence. All errors are 0 bps.

| Format | Estimate | Native |
|---|---:|---:|
| f32 | 14,680,064 | 14,680,064 |
| f16 | 7,340,032 | 7,340,032 |
| bf16 | 7,340,032 | 7,340,032 |
| q8_0 | 3,899,392 | 3,899,392 |
| q5_1 | 2,752,512 | 2,752,512 |
| q5_0 | 2,523,136 | 2,523,136 |
| q4_1 | 2,293,760 | 2,293,760 |
| q4_0 | 2,064,384 | 2,064,384 |

## Multi-model validation

| Model | Context | Format | Estimate | Native | Error |
|---|---:|---|---:|---:|---:|
| Qwen2.5-7B | 512 | f16 | 29,360,128 | 29,360,128 | 0 |
| Qwen2.5-7B | 512 | q8_0 | 15,597,568 | 15,597,568 | 0 |
| DeepSeek-Coder-V2-Lite MLA | 256 | f16 | 70,778,880 | 70,778,880 | 0 |
| DeepSeek-Coder-V2-Lite MLA | 256 | q8_0 | 37,601,280 | 37,601,280 | 0 |
| SmolLM2-135M | 1024 | q8_0 | 12,533,760 | 12,533,760 | 0 |

The MLA model uses K head dimension 192 and V head dimension 128. Mixed
`q8_0` K with `f16` V is rejected because MLA requires matching K/V types.

## Mixed K/V validation

Qwen2.5-1.5B, context 256:

| K | V | Estimate | Native |
|---|---|---:|---:|
| q8_0 | f16 | 5,619,712 | 5,619,712 |
| f16 | q8_0 | 5,619,712 | 5,619,712 |
| q4_0 | q8_0 | 2,981,888 | 2,981,888 |
| q8_0 | f16, flash off | 5,619,712 | 5,619,712 |
| q4_0 | f16, flash off | 4,702,208 | 4,702,208 |

Quantized K without flash is accepted by the native runtime. Quantized V
without flash is rejected before execution.

## CUDA allocation and placement

Context 256, F16, RTX 3050:

| GPU layers | KQV offload | Host KV | Device KV | Native total | Estimate error |
|---:|---|---:|---:|---:|---:|
| 99 | on | 0 | 7,340,032 | 7,340,032 | 0 |
| 99 | off | 7,340,032 | 0 | 7,340,032 | 0 |
| 10 | on | 4,980,736 | 2,359,296 | 7,340,032 | 0 |
| 10 | off | 7,340,032 | 0 | 7,340,032 | 0 |

The hybrid split confirms that KQV offload follows layer placement. It also
shows why charging 100% of KV to VRAM is wrong for hybrid execution.

## CUDA format error distribution

Context 256, F16/BF16 exact; quantized formats are slightly larger than the
analytical estimate:

| Format | Estimate | Native | Error |
|---|---:|---:|---:|
| f16 | 7,340,032 | 7,340,032 | 0 |
| bf16 | 7,340,032 | 7,340,032 | 0 |
| q8_0 | 3,899,392 | 3,920,896 | -54 bps |
| q5_0 | 2,523,136 | 2,537,472 | -56 bps |
| q4_0 | 2,064,384 | 2,078,720 | -68 bps |

These are backend buffer alignment differences, not formula regressions.
They are retained as measured error and not hidden by widening a tolerance.

## Hybrid estimate correction

`memory_intel::estimate_memory` now computes:

```
kv_device = kv * gpu_layers / total_layers     (when KQV offload is on)
kv_host   = kv - kv_device
```

This matches the direction and rough magnitude of the measured 10-layer split.
It remains an estimate; native context buffers are authoritative.

## Measurement semantics

`native_context_bytes` is the sum of native context buffer bytes. It is not a
peak, process RSS/PSS, compute buffer total, or proof of residency. Host/device
classification uses backend buffer device names.

## Raw data

Selected allocation JSON is stored in
[results/](results/): `allocation_cpu_formats_256.json`,
`allocation_sequences_512.json`, `allocation_model_coverage.json`, and
`allocation_cuda_placement_256.json`.
