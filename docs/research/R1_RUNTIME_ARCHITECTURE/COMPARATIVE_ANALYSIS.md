# Comparative Analysis

Status vocabulary: **Supported**, **Partial**, **Experimental**, **Unsupported**,
**Not verified**. A status is about current source/documentation, not marketing.

Source IDs: [SOURCES.md](SOURCES.md).

## 1. Master matrix

| Dimension | llama.cpp | vLLM | SGLang | MLC LLM | ExLlamaV3 | Colibrì |
|---|---|---|---|---|---|---|
| Primary purpose | Local GGUF inference + light server | Multi-user GPU serving | Structured-program serving | Compiler-first universal deployment | Consumer-GPU quantized inference | Large-MoE constrained hardware |
| Target hardware | CPU, NVIDIA, AMD, Intel, Apple, edge | NVIDIA, AMD, Intel, CPU, TPU | NVIDIA, AMD, Intel, Ascend, CPU, Apple | NVIDIA, AMD, Intel, Apple, mobile, web | NVIDIA (ROCm partial) | CPU, NVIDIA, AMD, Intel, Apple |
| CPU inference | Supported | Supported (secondary) | Supported (secondary) | Supported via codegen | Unsupported (MoE offload only) | Supported |
| GPU inference | Supported | Supported | Supported | Supported | Supported | Supported |
| Heterogeneous execution | Supported (layer offload; iGPU via Vulkan) | Unsupported | Partial (narrow KTransformers CPU-expert offload) | Unsupported | Partial (MoE CPU offload) | Supported (VRAM/RAM/disk tiers) |
| Multi-GPU | Supported (layer/row/tensor) | Supported (TP/PP/DP/EP) | Supported (TP/DP/EP/PD) | Supported (TP, CUDA/ROCm only) | Supported (TP/EP) | Partial (expert/layer placement, sequential layers) |
| Architecture coverage | Broad GGUF registry | Broad HF registry | Broad HF registry | Broad via compiler models | Broad HF (documented table) | Narrow: 13 engines/families |
| MoE support | Supported (graph + routing observation patch) | Supported (EP/fused MoE) | Supported (EP/fused MoE) | Supported | Supported + experimental CPU experts | Core focus |
| KV cache management | Unified/per-seq, quant types, offload KQV | Paged blocks, prefix cache, CPU KV offload | Paged blocks, radix tree, L1/L2/L3 HiCache | Paged KV (page 16), radix prefix cache, chunked prefill | 3-tier paged KV (GPU/pinned CPU/disk), 2–8-bit | Per-engine KV, prefix/share options |
| Weight streaming | Partial (mmap demand paging) | Unsupported (weight CPU offload only) | Partial (layer weight offload, off by default) | Unsupported | Partial (MoE CPU; disk embeddings) | Supported (expert slabs) |
| Disk-backed execution | Partial (OS mmap/paging) | Unsupported | Partial (KV L3 only) | Unsupported | Partial (KV disk tier) | Supported (cold experts) |
| Continuous batching | Supported (server, default on) | Supported | Supported | Supported | Supported | Unsupported (single-request service; batched prompts documented unsupported) |
| Speculative decoding | Supported (`common/speculative`) | Supported | Supported + adaptive | Supported (small draft/EAGLE/Medusa) | Supported | Supported (MTP) |
| Quantization | Broad GGUF (K/I/MXFP4) | Very broad | Very broad | Broad, compiled | EXL3 (QTIP-derived) | GGUF read-in-place + custom int4 |
| Autotuning | Partial: memory fit (`--fit`), manual bench | Partial: kernel/tuned configs, startup plan; no general predictor | Partial: kernel/graph autotune, adaptive spec; no plan DB | Unsupported (fixed schedules, no tuning DB) | Partial: kernel autotune + expert profiles; no plan DB | Yes: measured `coli tune` + profiles |
| Hardware profiling | Partial: memory breakdown/backends | Partial: memory profile/metrics | Partial: memory/metrics | Limited runtime; compiler targets | Limited | Yes: plan/measure/tune |
| Persistent profiles | Unsupported | Unsupported | Not verified | Unsupported | Unsupported | Supported (fingerprinted JSON) |
| Adaptive scheduling | Partial (server slots, OS paging) | Partial (request scheduling) | Partial (cache/adaptive spec) | Partial (engine actions) | Partial (dynamic expert placement) | Yes (expert tiers, repin, prefetch) |
| Extensibility | High capability, native complexity | High, Python+C++ complexity | High, plugin complexity | High expertise (TVM) | Moderate (Torch extension) | Low (per-family C) |
| Main limitation | No perf intelligence/residency policy | Server/GPU-centric; heavy | Server/GPU-centric; heavy | Compiler complexity | CUDA/HF lock | Narrow MoE-only; custom engines |

## 2. Architectural trade-offs

### 2.1 Generic engine versus per-family engines

llama.cpp, vLLM, SGLang, MLC and ExLlamaV3 all use a **shared runtime** with
model-specific modules/adapters. Colibrì uses **one engine per family group** (13 registry entries, several covering multiple families). The
shared-runtime model amortises scheduling, KV, memory, testing and tooling; the
per-family model permits aggressive fusion and layout specialisation but
duplicates everything.

Evidence: llama.cpp's `llama-arch`/graph builders; vLLM's model registry; SGLang's
model executor; MLC's Python model definitions; ExLlamaV3's architecture modules;
Colibrì's `c/*.c` family files and `family_registry.py` `[L4][V10][S1][M3][E1][C11]`.

For RAMforge, the shared-runtime model is the only maintainable base. Family
adapters can carry layout/routing/policy specialisation; only a measured,
repeated bottleneck should justify a dedicated native kernel or engine.

### 2.2 Throughput serving versus local constrained inference

vLLM and SGLang assume many concurrent sequences and enough GPU memory to hold
weights; their wins come from batching, paged/radix KV and prefix reuse
`[V12][S10]`. Colibrì assumes the model does **not** fit and streams experts
`[C2]`. llama.cpp sits between: it can mmap/offload and run a small server, but
its KV is not a multi-tenant block manager.

A runtime that excels at server throughput is not automatically suitable for a
single-user 4 GiB laptop GPU. Conversely, Colibrì's expert streaming is not a
general serving architecture.

### 2.3 Where each project is genuinely concurrent

| Project | Concurrency |
|---|---|
| llama.cpp | Backend scheduler can run backend work asynchronously; CPU/GPU layer split is sequential placement, not concurrent execution of one graph. Server slots batch requests. |
| vLLM | Multi-process workers; TP/PP/DP/EP; CUDA streams/graphs inside workers. |
| SGLang | Overlap scheduler, TP/DP/EP, PD disaggregation; CPU schedules next batch while GPU executes. |
| MLC | Compiled kernels, TP collectives, CUDA graph capture; no CPU/GPU split. |
| ExLlamaV3 | TP/EP across GPUs; CPU expert GEMMs can overlap GPU expert compute in MoE split mode. |
| Colibrì | CPU expert I/O/matmul overlaps with GPU/other-expert work via PIPE/PILOT; layers remain sequential. |

## 3. Workload-specific comparisons

### 3.1 Single-user local inference

**Best fit:** llama.cpp for general GGUF; ExLlamaV3 for NVIDIA-only EXL3; Colibrì
for very large MoE that cannot fit.

Why: llama.cpp has the lowest integration/deployment cost and broad backend
coverage; ExLlamaV3 has stronger low-bit quantization and KV tiering but is
CUDA/HF-only; Colibrì accepts slow decode in exchange for model scale.

### 3.2 Multi-user serving

**Best fit:** vLLM or SGLang. They have continuous batching, paged/radix KV,
prefix reuse, TP/PP/DP/EP, CUDA graphs and mature serving APIs `[V2][S7]`.
llama.cpp server is credible for small concurrency but not competitive for
high-throughput multi-tenant serving.

### 3.3 Large models under memory constraints

**Best fit:** Colibrì for MoE with disk streaming; llama.cpp for mmap/partial
offload of dense models; ExLlamaV3 for MoE CPU expert offload on NVIDIA.
vLLM/SGLang/MLC assume the model fits in aggregate accelerator/host memory.

### 3.4 MoE inference

**Best fit:** Colibrì for constrained/streaming; vLLM/SGLang for datacenter
expert parallelism and fused MoE; ExLlamaV3 for consumer GPU + CPU experts;
llama.cpp for broad MoE architecture coverage without expert streaming.

### 3.5 GPU-centric inference

**Best fit:** ExLlamaV3 for single-consumer GPU low-bit; vLLM/SGLang for
multi-GPU serving; MLC for compiled cross-platform GPU deployment.

### 3.6 CPU-centric inference

**Best fit:** llama.cpp (GGUF CPU kernels, AVX/NEON, repacking) and Colibrì
(hand-tuned CPU MoE kernels + expert cache). MLC's CPU codegen is viable but
less turnkey; vLLM/SGLang CPU paths are secondary.

### 3.7 Heterogeneous inference

**Best fit:** llama.cpp (CPU+GPU layer split, iGPU via Vulkan) and Colibrì
(VRAM/RAM/disk expert tiers). SGLang has a narrow KTransformers CPU-expert
offload, not a general CPU+iGPU+dGPU layer split. No studied server engine does
general heterogeneous co-execution of one dense model; this remains a RAMforge
differentiator.

### 3.8 Automated performance optimization

**Best fit:** Colibrì is the only project with a documented, persisted,
quality-gated tuning loop `[C7]`. llama.cpp has memory fitting (`--fit`) but not
throughput tuning `[L6]`. vLLM/SGLang/MLC/ExLlamaV3 rely on static config,
compile-time choices or manual sweeps.

## 3.9 Additional execution architectures (brief)

These are not primary targets but expose distinct ideas:

- **PowerInfer** `[X1]`: exploits activation locality by keeping hot neurons/
  weights on GPU and cold ones on CPU, with sparse activation-aware execution.
  Relevant to RAMforge as evidence that locality-aware placement can beat uniform
  offload; not a GGUF runtime.
- **FlexGen** `[X2]`: high-throughput single-GPU/CPU offloading with a linear-
  programming schedule and zig-zag block scheduling across GPU/CPU/disk. It
  targets throughput under a tight memory budget, not latency or local chat.
- **TensorRT-LLM** `[X3]`: NVIDIA-compiled engines with in-flight batching,
  paged KV and low-bit kernels. Strong NVIDIA serving path, but a compiled,
  vendor-locked toolchain.
- **vAttention** `[X4]`: dynamic KV memory via CUDA virtual memory instead of
  PagedAttention, reducing paging overhead. Relevant to future native KV design,
  not directly usable through the pinned llama.cpp API.

The existence of these systems reinforces that **placement, scheduling and
representation are separable design axes**; RAMforge should combine them at the
orchestration layer rather than adopt any single engine wholesale.

## 4. What this means for RAMforge

1. Keep **llama.cpp** as the execution engine; add intelligence above it.
2. Treat **Colibrì** as the strongest evidence for hierarchical residency and
   measured tuning, but reject its per-family engine architecture.
3. Borrow **SGLang's** prefix tree, cache-tier hierarchy and adaptive
   speculation design; borrow **vLLM's** block accounting and token-budget
   scheduling concepts.
4. Borrow **ExLlamaV3's** KV precision tiers and MoE CPU offload ideas, but do
   not adopt a CUDA/HF-only stack.
5. Do not make RAMforge a compiler (MLC) or a multi-tenant server (vLLM/SGLang).
   Its niche is **cross-hardware, constrained, adaptive local inference**.
