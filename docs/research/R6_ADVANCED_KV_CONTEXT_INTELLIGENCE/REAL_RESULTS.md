# R6 Real Results

> **R6.1 correction (2026-12-06).** These results were not wrong for their
> exact prompts, but they were over-generalized. Multi-prompt suites found CPU
> BF16/Q8_0 and CUDA Q8_0 regressions on different prompts, and R6 evidence
> lacked device, batch, flash-attention and generation-budget scope. See the
> R6.1 dossier for corrected tables and gates.

Environment:

- CPU: 11th Gen Intel Core i5-11400H, 6 cores / 12 threads.
- GPU: NVIDIA GeForce RTX 3050 Laptop, 4096 MiB, driver 620.85.02.
- CPU native tree: `/var/tmp/forge-native`.
- CUDA native tree: `~/.cache/ramforge-native/cuda`.
- Native pin: `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Primary model: Qwen2.5-1.5B-Instruct Q4_0.
- Additional models: Qwen2.5-7B-Instruct Q4_K_M, DeepSeek-Coder-V2-Lite
  Q4_K_M.

All values below are measured on this machine unless explicitly labelled as
analytical. No model, dataset or package was downloaded for R6.

## Allocation, CPU

Primary model, context 256:

| Format | Estimate | Native | Error |
|---|---:|---:|---:|
| f32 | 14,680,064 | 14,680,064 | 0 bps |
| f16 | 7,340,032 | 7,340,032 | 0 bps |
| bf16 | 7,340,032 | 7,340,032 | 0 bps |
| q8_0 | 3,899,392 | 3,899,392 | 0 bps |
| q5_1 | 2,752,512 | 2,752,512 | 0 bps |
| q5_0 | 2,523,136 | 2,523,136 | 0 bps |
| q4_1 | 2,293,760 | 2,293,760 | 0 bps |
| q4_0 | 2,064,384 | 2,064,384 | 0 bps |

Context scaling with F16:

| Context | Estimate | Native |
|---:|---:|---:|
| 256 | 7,340,032 | 7,340,032 |
| 512 | 14,680,064 | 14,680,064 |
| 1024 | 29,360,128 | 29,360,128 |
| 2048 | 58,720,256 | 58,720,256 |

Sequence and padding cases:

| Requested context | Sequences | Allocated tokens | Estimate | Native |
|---:|---:|---:|---:|---:|
| 100 | 1 | 256 | 7,340,032 | 7,340,032 |
| 300 | 1 | 512 | 14,680,064 | 14,680,064 |
| 500 | 1 | 512 | 14,680,064 | 14,680,064 |
| 300 | 2 | 512 | 14,680,064 | 14,680,064 |
| 300 | 3 | 768 | 22,020,096 | 22,020,096 |
| 512 | 2 | 512 | 14,680,064 | 14,680,064 |
| 700 | 2 | 1024 | 29,360,128 | 29,360,128 |

Second model, Qwen2.5-7B Q4_K_M, context 512:

| Format | Estimate | Native |
|---|---:|---:|
| f16 | 29,360,128 | 29,360,128 |
| q8_0 | 15,597,568 | 15,597,568 |

MLA model, DeepSeek-Coder-V2-Lite Q4_K_M, context 256:

| Format | Estimate | Native |
|---|---:|---:|
| f16 | 70,778,880 | 70,778,880 |
| q8_0 | 37,601,280 | 37,601,280 |

Mixed K/V on the primary model, context 256:

| K | V | Estimate | Native |
|---|---|---:|---:|
| q8_0 | f16 | 5,619,712 | 5,619,712 |
| f16 | q8_0 | 5,619,712 | 5,619,712 |
| q4_0 | q8_0 | 2,981,888 | 2,981,888 |

## Allocation, CUDA

Primary model, context 256, `--gpu-layers 99`:

| Format | Estimate | Native | Error |
|---|---:|---:|---:|
| f16 | 7,340,032 | 7,340,032 | 0 bps |
| bf16 | 7,340,032 | 7,340,032 | 0 bps |
| q8_0 | 3,899,392 | 3,920,896 | -54 bps |
| q5_0 | 2,523,136 | 2,537,472 | -56 bps |
| q4_0 | 2,064,384 | 2,078,720 | -68 bps |

## Quality, CPU

Reference F16, context 256, 32 tokens, 3 runs, 1 warmup:

| Candidate | Status | Agreement | Edit similarity | Exact |
|---|---|---:|---:|---:|
| bf16 | exact validated | 10,000 | 10,000 | 3/3 |
| q8_0 | exact validated | 10,000 | 10,000 | 3/3 |
| q5_1 | regression detected | 2,500 | 2,500 | 0/3 |
| q5_0 | regression detected | 313 | 1,250 | 0/3 |
| q4_1 | regression detected | 938 | 1,563 | 0/3 |
| q4_0 | regression detected | 1,875 | 2,813 | 0/3 |

Context 1024, longer prompt:

| Candidate | Status | Agreement | Exact |
|---|---|---:|---:|
| q8_0 | exact validated | 10,000 | 2/2 |
| q5_0 | regression detected | 0 | 0/2 |

CPU flash check:

| Candidate | Flash | Result |
|---|---|---|
| q8_0 | on | exact validated |
| q8_0 | off | rejected: quantized V requires flash attention |

## Quality, CUDA

Reference F16, context 256, 32 tokens, 3 runs, 1 warmup:

| Candidate | Flash | Status | Agreement | Edit similarity |
|---|---|---|---:|---:|
| q8_0 | on | regression detected | 2,500 | 3,125 |
| q8_0 | auto | regression detected | 2,500 | 3,125 |
| q5_0 | auto | regression detected | 0 | 1,250 |

This is a genuine backend/kernel-specific regression. It is not generalized to
other CUDA devices or models.

## Prefix reuse

Context 512, F16 KV, 25 prompt tokens, 4 output tokens, 3 runs, 1 warmup:

| Mode | Reused tokens | TTFT |
|---|---:|---:|
| off | 0 | 136,353,740 ns |
| on | 24 | 27,826,587 ns |

## Throughput at context 256

CPU, 32 output tokens, 3 runs, 1 warmup:

| Format | Generation tok/s | Decode tok/s | Prefill tok/s | TTFT |
|---|---:|---:|---:|---:|
| f16 | 29.90 | 30.32 | 106.90 | 48.12 ms |
| q8_0 | 29.22 | 29.65 | 100.66 | 51.01 ms |
| q5_0 | 27.28 | 27.69 | 105.49 | 48.75 ms |
| q4_0 | 30.69 | 31.11 | 111.54 | 46.08 ms |

At this short context, quantized KV gives no consistent throughput benefit.
`q5_0` and `q4_0` are not promotable because of quality regressions.

## Throughput at context 2048

CPU, long prompt, 16 output tokens, 3 runs, 1 warmup:

| Format | Generation tok/s | Decode tok/s | TTFT | Native KV |
|---|---:|---:|---:|---:|
| f16 | 18.55 | 34.32 | 417.1 ms | 58,720,256 |
| q8_0 | 18.84 | 34.65 | 414.7 ms | 31,195,136 |
| q4_0 | 18.90 | 34.91 | 431.6 ms | 16,515,072 |

Q8_0 roughly halves KV memory at 2K context and changes decode throughput by
under 2%, which is within run-to-run noise on this CPU. Q4_0 saves about 72%
of KV memory but regresses quality and is blocked.

## Gate behavior observed

### CPU plan with stored evidence

Inputs: `--kv-types f16,q8_0,q5_0,q4_0`, CPU, context 256. Store contained
CPU Q8_0 pass, Q5_0 regression and no Q4_0 evidence.

Selected: `q8_0`. Explanations included:

```text
skipped q5_0/q5_0 at 0 GPU layers: q5_0 KV quality evidence is
regression-detected (417 bps token agreement); regression or insufficient
evidence blocks selection and promotion
skipped q4_0/q4_0 at 0 GPU layers: no measured q4_0 KV quality evidence for
this model/hardware/context/backend (run `ramforge kv quality`)
```

(The 417 bps figure came from a two-run comparison; the three-run table above
is the canonical value.)

### Apply without evidence

A previously compiled Q4_0 plan with no matching evidence was refused before
authorization:

```text
quantized KV plan cannot be applied without passing quality evidence:
no measured q4_0 KV quality evidence for this model/hardware/context/backend
```

### CUDA plan with stored evidence

Inputs: `--kv-types f16,q8_0,q5_0,q4_0`, CUDA, 99 GPU layers. Q8_0 and Q5_0
had regression evidence; Q4_0 had none.

Selected: `f16`. Both CPU and GPU checks for quantized formats were skipped
with explicit reasons. This is the intended conservative outcome, not a
failure to find a faster plan.
