# Allocation, Context Padding and Budgets

## Analytical model

For one context of `ctx` requested tokens and `seq` requested sequences, the
pinned non-unified KV cache allocates:

```
padded        = ceil(ctx / 256) * 256
per_sequence  = ceil(floor(padded / seq) / 256) * 256
allocated     = per_sequence * seq
```

For each side:

```
quantized: side_bytes = layers * kv_heads * ceil(head_dim / 32) * block_bytes
scalar:    side_bytes = layers * kv_heads * head_dim * element_bytes
K_bytes   = side_bytes(K) * allocated
V_bytes   = side_bytes(V) * allocated
total     = K_bytes + V_bytes
```

Block bytes at the pin:

| Format | Block width | Block bytes |
|---|---:|---:|
| f32 | — | 4 per element |
| f16 | — | 2 per element |
| bf16 | — | 2 per element |
| q8_0 | 32 | 34 |
| q5_1 | 32 | 24 |
| q5_0 | 32 | 22 |
| q4_1 | 32 | 20 |
| q4_0 | 32 | 18 |

K and V head dimensions can differ (MLA). R6 reads
`<arch>.attention.key_length` and `<arch>.attention.value_length` when present;
otherwise it derives the head dimension from `embedding_length / head_count`.
Quantization padding is applied per head, not over a flattened tensor.

## Measured validation

### Qwen2.5-1.5B-Instruct Q4_0, CPU

Dimensions: GQA, 28 layers, 2 KV heads, K/V head dimension 128.

| Context | Sequences | Format | Allocated tokens | Estimate | Native | Error |
|---:|---:|---|---:|---:|---:|---:|
| 256 | 1 | f16 | 256 | 7,340,032 | 7,340,032 | 0 bps |
| 256 | 1 | bf16 | 256 | 7,340,032 | 7,340,032 | 0 bps |
| 256 | 1 | q8_0 | 256 | 3,899,392 | 3,899,392 | 0 bps |
| 256 | 1 | q5_1 | 256 | 2,752,512 | 2,752,512 | 0 bps |
| 256 | 1 | q5_0 | 256 | 2,523,136 | 2,523,136 | 0 bps |
| 256 | 1 | q4_1 | 256 | 2,293,760 | 2,293,760 | 0 bps |
| 256 | 1 | q4_0 | 256 | 2,064,384 | 2,064,384 | 0 bps |
| 512 | 1 | f16 | 512 | 14,680,064 | 14,680,064 | 0 bps |
| 1024 | 1 | f16 | 1024 | 29,360,128 | 29,360,128 | 0 bps |
| 2048 | 1 | f16 | 2048 | 58,720,256 | 58,720,256 | 0 bps |
| 2048 | 1 | q8_0 | 2048 | 31,195,136 | 31,195,136 | 0 bps |
| 2048 | 1 | q4_0 | 2048 | 16,515,072 | 16,515,072 | 0 bps |

### Padding and sequence partitioning

| Requested context | Sequences | Allocated tokens | Estimate | Native |
|---:|---:|---:|---:|---:|
| 100 | 1 | 256 | 7,340,032 | 7,340,032 |
| 300 | 1 | 512 | 14,680,064 | 14,680,064 |
| 500 | 1 | 512 | 14,680,064 | 14,680,064 |
| 300 | 2 | 512 | 14,680,064 | 14,680,064 |
| 300 | 3 | 768 | 22,020,096 | 22,020,096 |
| 512 | 2 | 512 | 14,680,064 | 14,680,064 |
| 700 | 2 | 1024 | 29,360,128 | 29,360,128 |

The important correction is that sequences do **not** multiply the total KV
byte budget. They partition the allocated cells. Native padding can still make
the total larger than requested, and a non-divisible sequence count can make it
larger than the single-sequence padded total.

An earlier R4 estimate multiplied KV by `sequences`. R6 measured the native
allocation and corrected that behavior in `memory_intel::estimate_memory`: the
R5 plan estimate now uses the padding- and sequence-aware KV total.

### Second architecture: Qwen2.5-7B-Instruct Q4_K_M, CPU

Dimensions: 28 layers, 4 KV heads, K/V head dimension 128. Context 512.

| Format | Estimate | Native | Error |
|---|---:|---:|---:|
| f16 | 29,360,128 | 29,360,128 | 0 bps |
| q8_0 | 15,597,568 | 15,597,568 | 0 bps |

### MLA architecture: DeepSeek-Coder-V2-Lite Q4_K_M, CPU

Dimensions: `deepseek2`, 27 layers, 16 KV heads, K head dimension 192,
V head dimension 128, context maximum 163840. Context 256.

| Format | Estimate | Native | Error |
|---|---:|---:|---:|
| f16 | 70,778,880 | 70,778,880 | 0 bps |
| q8_0 | 37,601,280 | 37,601,280 | 0 bps |

Mixed `q8_0` K with `f16` V was rejected by the existing model/runtime path:
`MLA architectures require matching K and V cache types`. R6 did not weaken
that restriction.

### CUDA RTX 3050, context 256

| Format | Estimate | Native | Error |
|---|---:|---:|---:|
| f16 | 7,340,032 | 7,340,032 | 0 bps |
| bf16 | 7,340,032 | 7,340,032 | 0 bps |
| q8_0 | 3,899,392 | 3,920,896 | -54 bps |
| q5_0 | 2,523,136 | 2,537,472 | -56 bps |
| q4_0 | 2,064,384 | 2,078,720 | -68 bps |

CUDA quantized buffers are slightly larger than the analytical head formula,
consistent with backend buffer padding/alignment. These are measured
observations, not model failures. F16 and BF16 matched exactly.

## Context budgets

`ramforge kv budget` computes the largest requested context whose padded
allocation fits a byte budget after an explicit reserve. It reports:

- budget tier (`host-ram` or `vram`);
- available and usable bytes;
- fitted requested context;
- allocated total and per-sequence tokens;
- estimated bytes;
- quality evidence status at the fitted context.

The search is exact with respect to the model above, including 256-token
padding and sequence partitioning. It is analytical; native allocation is
verified separately by `kv allocation`.

## Mixed K/V

The native runtime accepts independent K and V dtypes for non-MLA models. R6
measured exact allocation for:

| K | V | Estimate | Native |
|---|---|---:|---:|
| q8_0 | f16 | 5,619,712 | 5,619,712 |
| f16 | q8_0 | 5,619,712 | 5,619,712 |
| q4_0 | q8_0 | 2,981,888 | 2,981,888 |

R6 does not select or promote mixed quantized K/V configurations because its
quality evidence model compares one candidate format applied to both sides.
Mixed quantized KV is therefore supported by the runtime but not admitted by
the R6 quality gate. This is a conservative limitation, not a claim that mixed
KV is unsafe.

## Placement

Placement remains R4/R5 territory. `ExecutableConfiguration` records
`offload_kqv`; the R5 preflight and memory estimate decide whether KV is
charged to host RAM or VRAM. R6 adds the correct KV size to that estimate and
records whether the observed native context buffer was host or device. R6 does
not move live KV blocks between tiers.
