# Prefix Reuse

## Mechanism

The R5 benchmark service can keep the resident KV prefix between requests when
`prefix_reuse` is enabled. On the next request it compares the new prompt token
sequence with the resident prefix and reuses the common tokens. For a repeated
identical prompt it can skip most prefill work.

R6 measures this behavior rather than assuming it. `ramforge kv reuse` runs the
same prompt twice:

1. with prefix reuse disabled;
2. with prefix reuse enabled.

It records the maximum observed `prompt_reused_tokens`, TTFT, prefill and
generation throughput, native context bytes and the usual limitations.

## Measured result

Model: Qwen2.5-1.5B Q4_0, CPU, context 512, F16 KV, 25 prompt tokens, 4 output
tokens, 3 measured runs, 1 warmup.

| Mode | Reused tokens | Median TTFT | Median prefill tok/s |
|---|---:|---:|---:|
| no prefix reuse | 0 | 136,353,740 ns | 185.17 |
| prefix reuse | 24 | 27,826,587 ns | 37.81 |

The TTFT reduction was about 80%. The prefill throughput number is lower in
the reuse case because only one token remains to prefill; it is not a
regression in absolute cost.

The direct evidence is `prompt_reused_tokens = 24` out of 25. TTFT is a
secondary observation affected by run order, cache warmth and scheduling.

## Recording

`KvReuseObservation` stores:

- model and hardware fingerprints;
- backend;
- context and sequences;
- prompt token count;
- reused token count;
- TTFT;
- native context bytes;
- source (`benchmark-prefix-reuse`);
- timestamp and limitations.

R6 does not convert a repeated-prompt measurement into a general cache-hit
rate. The observation is one model, one prompt and one run order.

## Interaction with quality and promotion

Prefix reuse does not bypass KV quality gates. A format that fails quality
evidence cannot be promoted merely because prefix reuse improved TTFT.

The R5 benchmark’s default remains prefix reuse disabled. R6 measured the
feature as a separate experiment so normal performance evidence stays
comparable across runs.
