# Benchmark Evidence and Methodology

No benchmark was executed in R1. This document classifies published evidence and
proposes a methodology; it does not compare numbers across incompatible settings.

## 1. Reliability classes

| Class | Meaning |
|---|---|
| **Independently reproducible** | Full command/config/hardware/model/version and raw data permit a third party to rerun. None of the surveyed headline claims were rerun in R1. |
| **Officially published and sufficiently documented** | Peer-reviewed paper or official benchmark with enough method detail to understand the operating point. |
| **Project-reported, insufficiently documented** | Project claims numbers but omits material dimensions (cache state, run count, exact config, variance). |
| **Marketing/theoretical** | Best-case or extrapolated claim without a reproducible method. |
| **Unverified** | No primary source or contradictory evidence. |

## 2. Published evidence

### 2.1 llama.cpp

- No official aggregate throughput table for all backends. `tools/llama-bench`
  is the measurement harness; it sweeps user-specified `-t`, `-ngl`, `-ts`,
  context and batch `[L8]`.
- `--fit` is a **memory fit**, not a throughput benchmark: it loads with
  `no_alloc`, measures the memory breakdown, and iterates n_gpu_layers/context
  until projected memory fits `[L6]`.
- **Historical RAMforge measurements (internal, previous campaign, not
  independently reproduced):** RTX 3050 Vulkan 1.5B Q4_0 full offload 132 tok/s
  generation / 137 decode; CUDA 142/144; CPU 28.8/29.4; Intel UHD 6.9/7.1.
  7B Q4_K_M 24 layers: 18.4 tok/s generation (Vulkan) vs 5.6 CPU. 32B Q4_K_M
  out-of-core CPU: 0.134 tok/s; 8 GPU layers 0.138. These are hardware- and
  model-specific and were measured under the previous campaign's machine state.
  Class: **historical RAMforge evidence**, not a project claim.

### 2.2 vLLM

| Claim | Source | Class |
|---|---|---|
| 2–4× serving throughput at same latency vs FasterTransformer/Orca | PagedAttention paper, SOSP 2023 `[V12]` | Officially published; specific A100/ShareGPT/Alpaca settings; not rerun |
| Up to 24× vs HuggingFace Transformers | vLLM launch blog `[V13]` | Project-reported / marketing; not a controlled cross-runtime comparison |
| Near-zero KV waste, <4% last-block waste | Paper/blog `[V12][V13]` | Paper-supported; workload-dependent |

Caveat: these are datacenter GPU serving results with batching and A100-class
memory. They are not evidence for a 4 GiB laptop or single-user local inference.

### 2.3 SGLang

| Claim | Source | Class |
|---|---|---|
| Up to 6.4× higher throughput vs state-of-the-art inference systems | RadixAttention paper, NeurIPS 2024 `[S10]` | Officially published; model/workload matrix in paper; not rerun |
| Up to ~5× vs Guidance/vLLM on Llama-7B/Mixtral-8x7B, A10G | LMSYS blog `[S11]` | Project-reported; specific workloads |
| HiCache L1/L2/L3 KV hierarchy | Official design doc `[S12]` | Architecture verified; no universal speed claim |

### 2.4 MLC LLM

| Claim | Source | Class |
|---|---|---|
| Llama2-70B 4-bit: 34.5 tok/s on 2×RTX 4090, 29.9 on 2×Radeon 7900XTX | MLC multi-GPU blog `[M8]` | Project-reported, documented setup; not rerun |
| Scales to 8×A10G | Same | Project-reported |
| q4f16_1 compiled model | Docs `[M3]` | Verified feature, not a performance claim |

### 2.5 ExLlamaV3

- README contains quantization quality/throughput plots but no text table with
  hardware, context, batch and run count. Class: **project-reported,
  insufficiently documented** for direct comparison.
- EXL3 is derived from QTIP; the QTIP paper reports throughput/quality but on a
  different codebase and hardware `[E9]`. Do not treat QTIP numbers as ExLlamaV3
  numbers.
- Conversion cost: minutes for small models to hours for 70B+ on one high-end
  consumer GPU (project docs) `[E8]`.

### 2.6 Colibrì

Project benchmark page reports (with hardware/config, but not independently
reproduced in R1) `[C4]`:

| Configuration | Decode |
|---|---:|
| GLM-5.2 744B int4, 6×RTX 5090, full residency | 5.8–6.8 tok/s; 9.0–9.2 with selective NUMA interleave |
| 128 GB Ryzen AI Max+ 395, CPU only | 1.83 tok/s warm |
| Single RTX 5070 Ti laptop-class, full residency | 1.07 tok/s |
| 25 GB laptop, cold streaming | 0.05–0.1 tok/s |
| MTP speculation | 2.2–2.8 tok/forward measured (issue #8) |

The benchmark protocol is unusually explicit: cache state, request size,
alignment, queue depth, model/cache state, quality control, run count, spread,
and retractions `[C5]`. Class: **project-reported and well documented**, not
independently reproduced here.

## 3. Why cross-project numbers are not comparable

Material dimensions differ:

- **Workload:** single-user greedy vs batched multi-user with 64–512 concurrent
  requests; prefill-heavy vs decode-heavy.
- **Hardware:** A100/H100 vs RTX 3050; VRAM 80 GB vs 4 GB; NVMe vs USB HDD.
- **Model:** different parameter counts, architectures, quantizations and
  tokenizers; GGUF K-quant vs EXL3 vs FP8 vs AWQ.
- **Memory state:** cold page cache vs warm; model resident vs streaming.
- **Measurement boundary:** engine decode only vs HTTP request including
  tokenization/queueing/prefill; CUDA graph warmup included or excluded.
- **Batch/context:** TTFT and decode change fundamentally with context and
  batch; a 128-token context number does not predict 32K.
- **Quality:** some backends change greedy tokens; speed without a quality check
  is not a comparable datapoint.

## 4. Missing dimensions in most published claims

Most project tables omit one or more of:

- exact commit/version and build flags;
- model file hash/revision and tokenizer;
- quantization and KV dtype;
- context length and prompt length;
- batch/concurrency and scheduling policy;
- cache state (cold/warm/pinned) and how it was established;
- offload split and device placement;
- run count, ordering, median/spread;
- peak RAM/PSS, peak VRAM, storage reads, utilization;
- power/thermal state;
- output identity/perplexity/quality check;
- failure/excluded runs.

## 5. Proposed RAMforge benchmark methodology

### 5.1 Identity (must be recorded)

- Runtime name/commit/build flags/backend versions/driver.
- Hardware fingerprint: CPU model/topology/SIMD, RAM, GPU(s)/VRAM, PCIe,
  storage device/tier, kernel.
- Model fingerprint: file hash, architecture, quantization, tokenizer, draft.
- Execution plan: device(s), split mode, layer counts, threads, context, batch,
  ubatch, KV dtype, flash attention, offload flags, residency policy.
- Workload: prompt/corpus hash, prompt tokens, max new tokens, sampling
  (temperature/top-k/top-p/seed), stop conditions.
- Cache/residency state and how established.
- Measurement boundary: engine-only vs service/HTTP.

### 5.2 Controls

1. Inspect system load, free RAM/VRAM, swap/pressure, competing processes.
2. Record temperature/clocks/power where available.
3. Confirm no other heavy benchmark is running.
4. Establish cache state explicitly (cold via a documented method, or warm with
   the warm-up sequence); never label an unverified state.
5. Interleave baseline and candidate runs for small effects; randomize or
   reverse order.
6. Use identical model files, prompts, context and sampling for comparisons.
7. Verify output identity where semantics require it; otherwise run a quality
   metric (perplexity/benchmark) and report the difference.

### 5.3 Measurements

Separate:
- **TTFT** (request start → first token).
- **Prefill throughput** (prompt tokens/s, including or excluding queueing;
  state which).
- **Decode throughput** (generated tokens after first / decode time).
- **End-to-end generation tokens/s** (generated / total wall).
- **Peak/median RAM (RSS/PSS), VRAM, KV bytes, storage reads/bytes and latency.**
- **CPU/GPU utilization, iowait, power, temperature.**
- **Run count, median, min/max, IQR or p95, variability.**
- **Failures and exclusions**, with reasons.

### 5.4 Statistics

- At least 3 measured runs for a claim; 5+ for small effects.
- Report median and spread; do not compare single runs as a win.
- Treat <3% differences as noise unless the spread is demonstrably smaller.
- Record order effects and thermal drift.
- Keep exploratory single runs labelled exploratory.

### 5.5 Quality and correctness

- For greedy decoding, compare token ids for identical inputs/backends where
  semantics are expected identical.
- Across backends, run a quality metric (perplexity or task benchmark) alongside
  throughput; a fast wrong kernel is not a result.
- Never change quantization, KV precision, context or sampling silently to make a
  plan fit or a benchmark faster.

### 5.6 Storage

- Record device model/tier, filesystem, mount, free space, cache state.
- Use the engine's actual access pattern (expert slab size, queue depth,
  buffered vs direct) as Colibrì's protocol recommends `[C5]`.
- Separate cold and warm results; do not report page-cache hits as disk
  bandwidth.
- Report reads/bytes and latency, not just throughput.

### 5.7 Thermal and power

- Record package/GPU temperature and power before/after; flag throttling.
- Prefer interleaved runs when comparing power-sensitive configurations.
- Do not infer sustained performance from a short burst.

### 5.8 Artifacts

Persist JSON/CSV with identity, raw per-run samples, environment snapshots,
stdout/stderr, and the exact commands. A summary without raw runs is not
reproducible evidence.

## 6. Evidence needed next (R2)

1. Same-machine, same-model comparison of llama.cpp CPU/CUDA/Vulkan/hybrid with
   full identities and 5 runs.
2. Context sweep: 128 / 2K / 8K / 32K; TTFT vs decode separately.
3. Batch/concurrency sweep for local server (1/2/4/8) and external vLLM/SGLang
   only if a compatible GPU is available.
4. Storage tier sweep (NVMe cold/warm; HDD only with authorization) using the
   engine's actual read pattern.
5. Quality gate across backends (token identity or perplexity) for every
   speed claim.
6. Power/thermal trace for sustained 5–10 minute runs.
