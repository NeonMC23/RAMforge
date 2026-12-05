# Benchmark Methodology and Results

## Environment

- CPU: 11th Gen Intel Core i5-11400H, 6 cores / 12 threads.
- GPU: NVIDIA GeForce RTX 3050 Laptop, 4096 MiB, driver 620.85.02.
- CPU native tree: `/var/tmp/forge-native`.
- CUDA native tree: `~/.cache/ramforge-native/cuda`.
- Native pin: `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Primary model: Qwen2.5-1.5B-Instruct Q4_0 (1,066,227,232 bytes).
- Additional models: Qwen2.5-7B Q4_K_M, DeepSeek-Coder-V2-Lite Q4_K_M,
  SmolLM2-135M Q4_K_M.

No model, dataset or package downloads were performed. The 32B and 20B models
were inspected but not loaded because their files exceed safe available RAM.

## Reproducibility

- Allocation runs: one measured run, no warmup; output budget 1 token.
- Quality runs: explicit warmup, multiple measured runs, identical prompts.
- Generation probes: bounded greedy max tokens; forward, reverse and alternate
  mode runs.
- Prefix reuse: 3 measured runs, 1 warmup, same prompt.
- Throughput: median values from the benchmark harness.
- Raw selected JSON is under [results/](results/).

## Allocation

CPU Qwen2.5-1.5B context 256: all eight formats matched native context bytes
exactly. See [ALLOCATION_VALIDATION.md](ALLOCATION_VALIDATION.md).

Additional exact matches:

- Qwen2.5-7B, 512, F16/Q8_0.
- DeepSeek-Coder-V2-Lite MLA, 256, F16/Q8_0.
- SmolLM2-135M, 1024, Q8_0.

## Quality

CPU four-prompt suite:

- BF16: regression detected, 2/8 exact, 6,328 bps mean agreement.
- Q8_0: regression detected, 2/8 exact, 6,562 bps mean agreement.

Retrieval at context 1024:

- BF16/Q8_0 retrieved the expected code on 2/2 prompts but diverged in the
  continuation.
- Q4_0 failed the expected answer on 0/2 prompts.

CUDA two-prompt Q8_0: regression detected, 2/4 exact, 6,250 bps agreement.

The gate blocks all reduced-precision candidates in these suites. One
explicitly allowed similarity suite (`--allow-similar`, F16 vs Q8_0, two simple
prompts) produced `quality_validated` and was admitted, proving the policy path
without changing default thresholds.

## Multi-sequence

CPU, 4 sequences, 8 tokens:

| Mode | Prefill | Generation |
|---|---:|---:|
| batched | 142–154 ms | 267–289 ms |
| sequential | 176–184 ms | 841–936 ms |

CUDA, 2 sequences, 4 tokens:

| Mode | Prefill | Generation |
|---|---:|---:|
| batched | 29–45 ms | 38–41 ms |
| sequential | 20 ms | 54–55 ms |

Outputs were identical across batched, sequential and reversed order. Split and
unified KV also produced identical outputs. These are bounded probes, not
production benchmarks.

## Prefix reuse

92-token repeated prompt, CPU, F16:

| Metric | Value |
|---|---:|
| Reused tokens | 91/92 |
| TTFT without | 386.8 ms |
| TTFT with | 25.3 ms |
| Saved | 361.5 ms |

Short prompts reused 4/5 tokens and saved 5.7–14.8 ms.

## Context budget

Qwen2.5-1.5B, 4 GiB RAM, 1 GiB reserve, cap 8192:

- Full memory: F16, 1 sequence, context 8192, KV 234,881,024 B,
  host required 2,630,864,640 B.
- KV-only: same fit, ranking based on KV only.

`kv-only` is not a feasibility claim.

## Variance and exclusions

- Multi-sequence timing is from bounded single runs; it is directional, not a
  throughput guarantee.
- CUDA prefill timing showed a slower batched prefill in one run; no general
  claim is made.
- Allocation is deterministic for a fixed model/context/format.
- Quality variation across prompts is the finding, not noise to be averaged
  away.
- No run was excluded to improve a result.

## Raw data index

| File | Contents |
|---|---|
| `allocation_cpu_formats_256.json` | eight CPU format allocations |
| `allocation_sequences_512.json` | split/unified sequence counts |
| `allocation_cuda_placement_256.json` | GPU/full/hybrid placement |
| `allocation_model_coverage.json` | Qwen7B, MLA, SmolLM2 |
| `quality_cpu_four_prompts.json` | BF16/Q8_0 CPU suite |
| `quality_retrieval_1024.json` | retrieval and expected answers |
| `quality_cuda_two_prompts.json` | CUDA Q8_0 |
| `multi_sequence_cpu_4.json` | batched CPU probe |
| `multi_sequence_cpu_sequential_4.json` | sequential CPU probe |
| `multi_sequence_cuda_2.json` | CUDA probe |
| `prefix_reuse_long.json` | 92-token reuse |
| `budget_total.json` | full-memory budget |
| `budget_kvonly.json` | KV-only budget |
