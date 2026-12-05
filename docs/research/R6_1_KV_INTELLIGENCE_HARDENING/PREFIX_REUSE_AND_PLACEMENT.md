# Prefix Reuse and Hybrid Placement

## Prefix reuse scope

RAMforge's prefix reuse is an in-session service feature. It keeps resident KV
for the current context and decodes only the non-matching suffix. R6.1 did not
add persistent cross-session KV retention.

Evidence now records:

- exact prompt text and digest;
- prompt token count and reused token count;
- reused fraction;
- TTFT with and without reuse;
- prefill throughput with and without reuse;
- KV format, flash mode, sequences, sequence mode, batch and micro-batch;
- host/device context bytes;
- exact model, hardware, backend and device identity;
- run and warmup counts.

`KvReuseObservation::is_compatible_with` checks these scope fields for advisory
evidence interpretation. It does not claim that a retained context can be
restored across sessions.

## Measured long-prefix result

Qwen2.5-1.5B, CPU, context 512, F16, 92 prompt tokens, 4 output tokens,
3 runs, 1 warmup:

| Metric | Value |
|---|---:|
| Prompt tokens | 92 |
| Reused tokens | 91 |
| Reused fraction | 9,891 bps |
| TTFT without reuse | 386.8 ms |
| TTFT with reuse | 25.3 ms |
| Saved TTFT | 361.5 ms |

This reproduces the R6 direction and is stronger because the prompt is longer.
The direct evidence is `reused_tokens = 91`. TTFT includes run-order and cache
warmth effects.

## Multi-prompt reuse

Three prompt measurement:

| Prompt | Prompt tokens | Reused | TTFT without | TTFT with | Saved |
|---|---:|---:|---:|---:|---:|
| history-of-computing prefix | 20 | 19 | 111.9 ms | 30.6 ms | 81.3 ms |
| primary colors | 5 | 4 | 45.5 ms | 39.8 ms | 5.7 ms |
| capital of France | 5 | 4 | 46.1 ms | 31.3 ms | 14.8 ms |

Short prompts save less absolute time because prefill is already small. This is
reported rather than hidden behind a percentage.

## Advisory cost metrics

No future reuse probability is invented. The observation exposes:

- `saved_ttft_ns`;
- `saved_ttft_per_reused_token_ns`;
- `retained_bytes_per_reused_token`;
- reused fraction;
- retained context bytes.

These are measured workload terms. A real retention policy would need a
workload model and a safe native restore path, which R6.1 did not claim.

## Hybrid KV placement

CUDA allocation at context 256 F16:

| GPU layers | KQV offload | Host KV | Device KV | Total |
|---:|---|---:|---:|---:|
| 99 | on | 0 | 7,340,032 | 7,340,032 |
| 99 | off | 7,340,032 | 0 | 7,340,032 |
| 10 | on | 4,980,736 | 2,359,296 | 7,340,032 |
| 10 | off | 7,340,032 | 0 | 7,340,032 |

The total is constant; placement changes. This is initial/static placement at
context creation, not dynamic KV relocation during inference.

`kv allocation` records the per-buffer breakdown, host/device totals, offload
flag, format, context, sequences and mode. Apply records the same observation
for the executed configuration.

## No dynamic movement claim

R6.1 did not implement or observe dynamic KV migration between host and device.
It did not measure transfer volume during inference. The evidence covers
creation-time placement and observed buffer location only.

## Raw data

See `results/prefix_reuse_long.json` and
`results/allocation_cuda_placement_256.json`.
