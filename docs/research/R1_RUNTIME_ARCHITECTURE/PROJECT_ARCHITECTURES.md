# Project Architectures

Source IDs refer to [SOURCES.md](SOURCES.md). All statements are source-verified
unless marked otherwise. Access date: 2026-12-04.

---

## 1. llama.cpp

### 1.1 Design philosophy

llama.cpp is a C/C++ inference engine for GGUF models with a small dependency
surface, one binary family, and broad hardware coverage. It targets local
single-user inference, embedded/edge use, and a lightweight OpenAI-compatible
server; it is not a distributed multi-tenant serving system. The core library
(`libllama`) exposes model loading, context creation, token batches, decode,
logits, sampling, and memory/KV introspection; `ggml` supplies tensor operations
and backend execution `[L1][L2][L3]`.

The architecture is a **single generic engine plus architecture-specific graph
builders**, not one engine per model family. `src/llama-arch.cpp` defines model
architectures/tensors; `src/llama-model.cpp` loads and places tensors; graph
builders in `src/llama-graph.cpp` construct per-architecture graphs. Adding an
architecture means metadata mapping, tensor mapping, and a graph builder — a
substantial but shared-code change, not a new runtime.

### 1.2 Execution pipeline

1. **Load:** GGUF parse (`src/llama-model-loader.cpp`), tokenizer/vocab, tensor
   descriptors, optional mmap, CPU/GPU buffer allocation, offload decision.
2. **Context:** KV cache allocation (`src/llama-kv-cache*.cpp`), backend
   scheduler creation, compute buffer reservation.
3. **Prefill/decode:** `llama_decode` builds a graph for the batch, assigns
   nodes to backends, and executes through `ggml_backend_sched`. Prefill is a
   large batch; decode is usually one token per sequence, so the same path has
   very different arithmetic intensity.
4. **Attention/KV:** Flash Attention mode, K/V cache types, optional KQV offload;
   unified KV across sequences (`kv_unified`) or per-sequence split.
5. **Sampling:** `llama-sampler.cpp` chain (greedy, top-k, top-p, temperature,
   grammar/chain constraints).
6. **Synchronization:** the backend scheduler computes asynchronously where the
   backend supports it; `llama_synchronize`/`ggml_backend_sched_synchronize`
   closes the boundary. Graph splits may insert host↔device copies.

### 1.3 Hardware and backends

The pinned build supports dynamically loaded ggml backends
(`GGML_BACKEND_DL`, `ggml_backend_load_all`), including CPU, CUDA, HIP/ROCm,
Vulkan, Metal, SYCL, CANN, MUSA, OpenCL and others depending on build `[L3]`.
This is the broadest backend surface among the six projects.

Multi-GPU is placement-oriented: `llama_split_mode` has `NONE`, `LAYER`, `ROW`,
`TENSOR`; `tensor_split` and `main_gpu` are forwarded to the loader `[L2][L4]`.
Layer split is sequential pipeline placement; row/tensor split parallelises
where the backend implements it. Heterogeneous CPU + GPU is supported by layer
offload. Integrated GPUs are reachable through Vulkan/Metal/SYCL builds; this
was verified historically on the Intel UHD via Vulkan.

Backend arithmetic is not guaranteed identical. Historical RAMforge measurements
on the same GGUF produced different greedy ids between CPU and Vulkan for some
models; this is documented as a cross-backend numerical difference, not a
quality claim.

### 1.4 Scheduling and parallelism

- CPU threads via `n_threads`/`n_threads_batch`; `llama_numa_init` for NUMA
  distribution.
- GPU layer placement via `n_gpu_layers`, `tensor_split`, and split mode.
- `ggml_backend_sched` splits a graph by backend, prioritises ops using resident
  weights, and can run backend work asynchronously `[L3]`. It is not a
  general-purpose multi-stream pipeline; copies and synchronizations remain.
- The server supports parallel slots and continuous batching (`-np`, `--cont-batching`,
  default enabled) `[L9]`.
- Speculative decoding lives in `common/speculative.*`, outside the core library
  `[L7]`.

This is primarily **capacity-oriented heterogeneity**: offload improves fit and
can improve throughput, but CPU and GPU execute different layer ranges
sequentially. It is not a throughput-oriented concurrent CPU/GPU engine.

### 1.5 Memory and storage

`llama_load_mode` supports mmap, mlock, mmap+mlock, no-prefetch mmap, and
non-mmap loading `[L2]`. `llama-mmap.cpp` controls `MAP_POPULATE`,
`MADV_WILLNEED`, `MADV_DONTNEED`, and random advice `[L5]`. Weight pages are
file-backed and OS-reclaimable in mmap mode; `mlock` pins them but risks pressure.
KV cache can be quantized (K/V types marked experimental in the public header)
and placed with `offload_kqv`; host/device buffer types determine actual
residence. There is no expert-aware streaming or explicit hot/warm/cold tier.

The pinned tree includes `common/fit.cpp`: `common_fit_params` loads the model
with `no_alloc`, measures the memory breakdown, and iterates n_gpu_layers/context
to fit free device memory within margins `[L6]`. It is a **memory fit**, not a
performance autotuner. `tools/llama-bench` sweeps user-specified thread counts,
GPU layers and tensor splits but does not choose them automatically `[L8]`.

### 1.6 Quantization

GGUF weight formats span legacy Q4/Q5/Q8, K-quants, I-quants, MXFP4 and others,
with CPU repacking and backend-specific dequant/matmul kernels. Quantization
reduces file size and memory bandwidth; compute cost depends on kernel support.
KV cache quantization is a separate explicit choice. There is no activation
quantization in the core path in the same sense as server engines.

### 1.7 Profiling, calibration, autotuning

- Memory breakdown per backend/buffer (`common_memory_breakdown_print`).
- `--fit` estimates required memory and changes placement/context.
- `llama-bench` measures prompt/decode throughput for explicit configurations.
- No persistent model/hardware profile database; no analytical performance
  predictor; no automatic throughput tuning; no thermal adaptation.
- Observation hooks in the pinned patch add page residency, tensor mapping,
  dispatch and expert-routing observation, but not a general profiler.

### 1.8 Extensibility and maintenance

Strengths: backend ABI, architecture registry, shared graph infrastructure,
MIT license `[L10]`, very large test/CI surface, broad hardware coverage. Costs: large
native codebase, graph builders per architecture, backend-specific kernels, and
ABI churn are non-trivial. For RAMforge, it is the correct execution substrate;
RAMforge should not duplicate its kernels or graph scheduler.

---

## 2. vLLM

### 2.1 Design philosophy

vLLM is a high-throughput serving engine for multi-user GPU inference. Its
central idea is PagedAttention: KV cache is stored in fixed-size blocks with a
block table, eliminating fragmentation and enabling sharing `[V12]`. V1 uses a
multi-process architecture: API server, engine-core scheduler/KV manager, and
one worker per GPU `[V2]`. It targets throughput and latency under batching, not
single-user constrained-memory execution.

### 2.2 Execution pipeline

- API/LLM entrypoints tokenize and enqueue requests.
- Engine core scheduler fills a token budget each step, choosing prefills,
  decodes and chunked prefills `[V9]`.
- KV manager allocates paged blocks; prefix caching hashes full blocks and
  reuses the longest cached prefix `[V4][V8]`.
- Workers execute the model; attention backends implement paged attention
  (FlashAttention/Triton/FlashInfer etc.), no longer a single historical kernel
  `[V3]`.
- `torch.compile` is enabled by default; CUDA Graphs are captured per batch
  shape and dispatched by a `BatchDescriptor` `[V5][V6]`.
- Sampling and detokenization complete the request.

Prefill and decode are separate scheduling concerns; chunked prefill prevents a
long prompt from monopolising a step. The engine performs a `profile_run` to
measure available GPU memory before allocating KV `[V8]`.

### 2.3 Hardware and backends

CUDA, ROCm, CPU, XPU/Intel, TPU and ZenCPU platforms exist as separate platform
classes with plugin registration `[V11]`. Multi-GPU supports tensor, pipeline,
data and expert parallelism. It assumes relatively homogeneous GPU workers; no
integrated/discrete heterogeneous split. CPU offload exists for weights
(`cpu_offload_gb`) and KV (`kv_offloading_size`), but GPU memory remains the
primary execution tier `[V8][V14]`.

### 2.4 Scheduling and parallelism

Continuous batching is fundamental. The scheduler is token-budget based and
supports chunked prefill, prefix caching, speculative decoding, and preemption.
V1 preemption is **recompute-only**: there is no scheduler KV swap mode; a
preempted request loses its blocks and restarts. Optional KV-offload connectors
are separate from preemption `[V9][V14]`. CUDA Graphs and compilation reduce launch overhead.
Parallelism is throughput-oriented: TP/PP/DP/EP across GPUs, not CPU/GPU
co-execution of one forward pass.

### 2.5 Memory and KV

PagedAttention block pool, block tables, copy-on-write sharing, prefix caching
(enabled by default), KV dtype/quantization, CPU KV offload and sleep mode
(weights to CPU, KV discarded; level 2 discards parameters too) `[V7][V8]`.
The class default `gpu_memory_utilization` is 0.92, but the **resolved default is
1.0 when the extensible KV cache is active** (CUDA/ROCm); otherwise 0.92.
`kv_cache_memory_bytes` can override it. The extensible cache reserves a margin
(≥1 GiB, 3 GiB ROCm) and sizes KV after a measured warmup `[V8][V15]`.
There is no disk-backed weight streaming; sleep mode frees GPU memory but is not
an execution tier.

### 2.6 Quantization

Large matrix of weight/activation formats (FP8, FP4/MXFP4, INT8, AWQ, GPTQ,
Marlin, ModelOpt, etc.) with platform-specific kernels; KV cache quant is
separate and backend-dependent `[V1]`. Quantization is mostly offline; online
quantization exists for selected paths.

### 2.7 Profiling and autotuning

- `profile_run`/`determine_available_memory` for KV sizing, plus an optional
  persisted startup plan (`VLLM_ENABLE_STARTUP_PLAN`, off by default).
- Persistent kernel/tuned-config caches: shipped MoE tuned configs keyed by
  `(experts, intermediate, device, dtype)`, FlashInfer autotune cache, Helion
  configs, TorchInductor compile cache.
- There is **no general model/workload latency or throughput predictor**;
  configuration is static per launch. The caches are kernel/startup evidence,
  not a planning model.
- Metrics expose cache/throughput/latency, but not automatic plan selection.

### 2.8 Extensibility

Model registry maps architecture strings to implementations; platform plugins,
custom ops, attention backends and KV connectors are extensible `[V10][V11]`.
Apache-2.0. Contribution complexity is high because performance-sensitive paths
span Python, C++/CUDA and multiple backends.

### 2.9 Relevance to RAMforge

Reuse concepts: block KV accounting, prefix identity, token-budget/chunked
prefill scheduling, sleep/offload levels, compilation/cudagraph separation. Do
not adopt as the local runtime: process model, Python/PyTorch footprint,
homogeneous-GPU assumptions and server memory policy are mismatched.

For constrained local use, V1 defaults to a multi-process engine (even offline),
large batch/token budgets on sub-70 GiB GPUs, persistent runner state, startup
compilation/kernel autotuning/graph capture, and recompute-only preemption.
Small VRAM requires explicit `--max-num-batched-tokens`/`--max-num-seqs`,
eager/reduced graph settings, and a lowered memory fraction; there is no
dedicated single-user low-memory mode.

---

## 3. SGLang

### 3.1 Design philosophy

SGLang combines a frontend for structured LM programs with a serving runtime.
RadixAttention retains KV cache in a radix tree across requests, enabling
automatic prefix reuse beyond a single request `[S10]`. The runtime targets
low-latency, high-throughput serving and complex multi-call programs, not
single-user constrained hardware.

### 3.2 Execution pipeline

- Tokenizer/detokenizer managers and a scheduler coordinate requests.
- RadixCache matches the longest cached prefix, inserts new KV, and evicts
  under memory pressure `[S8]`.
- The scheduler supports continuous batching, chunked prefill, overlap
  scheduling (CPU scheduling of the next batch while GPU executes), speculative
  decoding and PD disaggregation `[S7]`.
- Attention backends and CUDA graphs are selected per platform; `torch.compile`
  is optional.
- HiCache extends KV residency to host RAM (L2) and distributed storage (L3)
  with prefetch/write-back `[S12]`.

### 3.3 Hardware and backends

NVIDIA CUDA, AMD ROCm, Intel XPU, Ascend NPU, MLU, MUSA, CPU and Apple MLX/MPS
paths exist in varying maturity `[S1]`. Multi-GPU supports TP, DP, EP and PD
disaggregation. There is a narrow CPU+GPU MoE expert offload via KTransformers
(`kt_*` options), but no general CPU+iGPU+dGPU layer split for one dense forward
`[S1]`.

### 3.4 Scheduling and parallelism

Continuous batching, cache-aware scheduling, overlap scheduler, CUDA graph
persistence, PD disaggregation, expert parallelism. Adaptive speculative
decoding adjusts `num_steps`/`num_draft_tokens` online with per-batch-size EMA,
hysteresis and prebuilt CUDA-graph states `[S4][S9]`.

### 3.5 Memory and KV

Radix tree with LRU/LFU/SLRU/TLRU/state-cost eviction policies `[S3]`; paged KV;
FP8/FP4/INT8 KV cache; HiCache L1 GPU / L2 host / L3 storage `[S5][S12]`.
Layer weight offload exists (`cpu_offload_gb`, offload groups) but is off by
default; the emphasis is KV reuse and tiering rather than streaming dense
weights from disk `[S1]`. Integrated GPUs are detected and free memory uses host
available memory; HiCache switches to buffer-only on shared-memory GPUs `[S1]`.

### 3.6 Quantization

Offline and online FP8/FP4/INT8/AWQ/GPTQ/Marlin-style methods with platform
tables; KV quant is explicit and attention-backend-dependent `[S5][S6]`.

### 3.7 Profiling and autotuning

Server args expose memory fractions, attention backend, CUDA graph and compile
choices. FlashInfer kernel autotuning has a persistent tactic cache, CUDA graph
persistence is optional (Foundry), and adaptive speculation has runtime state.
There is no general per-machine model/workload performance profile or latency
predictor comparable to Colibrì; chunk sizing and DSPARK SPS tables are narrow.
`ServerArgs` resolution is a hook pipeline, so behavior is model/platform
dependent `[S1]`.

### 3.8 Extensibility

Plugin system for platforms/backends, model registry, custom attention backends;
Apache-2.0 `[S2]`. Complexity is high due to PyTorch, kernel plugins and many hardware
paths.

### 3.9 Relevance to RAMforge

Reuse ideas: radix/prefix tree, eviction policy diversity, HiCache tier model,
adaptive speculation with per-batch-size state, overlap scheduling. Do not adopt
the serving stack.

For constrained local use, SGLang's fixed per-request context-width table,
startup multi-bucket CUDA-graph capture, chunked-prefill TTFT, device-only KV
unless HiCache is enabled, and manual quantization/offload/attention-backend
choice are real obstacles. They do not prevent small-GPU execution, but they are
server-oriented defaults rather than a dedicated local low-memory mode.

---

## 4. MLC LLM

### 4.1 Design philosophy

MLC LLM is a **compiler-first** deployment engine: models are imported into TVM
Unity, optimised/quantised, and compiled into a platform-specific model library
using TensorIR-based compiler infrastructure `[M9]`;
a lightweight C++ runtime (MLCEngine) executes the compiled library `[M2][M3][M5]`.
It targets universal deployment across NVIDIA/AMD/Intel/Apple GPUs, browsers,
mobile and CPUs.

### 4.2 Execution pipeline

1. Convert/quantize weights (q4f16_1, AWQ, group/block quant, FP8, etc.).
2. Compile a model library with TVM Unity for the target device; model
   architecture definitions live in Python `nn` modules.
3. Load the compiled library + weights.
4. MLCEngine handles requests, batching, KV cache, prefix cache, sampling,
   grammar/JSON constraints, speculative modes.
5. Device code is generated/specialised at compile time rather than dispatched
   through a generic kernel registry at runtime.

### 4.3 Hardware and backends

CUDA, ROCm, Vulkan, Metal, OpenCL, WebGPU/WASM, CPU via TVM codegen `[M4][M10]`.
Multi-GPU tensor parallelism (`tensor_parallel_shards`) is implemented with
NCCL/RCCL process pools and is limited to CUDA/ROCm; there is no CPU/GPU
layer-split heterogeneous execution for one model `[M5]`.

### 4.4 Scheduling and parallelism

Request engine with prefill/decode actions, batching, prefix cache, speculative
draft/verify actions (small draft, EAGLE, Medusa), tensor parallel shards.
Continuous batching is supported by the engine's action loop. CUDA graphs are
attached by compiler passes.

### 4.5 Memory and KV

Paged KV cache (page size fixed at 16 in the current runtime) sized from model
config/context; `prefill_chunk_size`, sliding window, `max_batch_size`;
radix-tree prefix cache in C++ `[M5][M6]`. No disk weight streaming or expert
tier. Memory planning is largely compile/config-time.

### 4.6 Quantization

Group quantization, AWQ, block-scale, per-tensor, FP8, FT quant; execution format
is compiled into kernels `[M7]`. Storage and execution format are coupled through the
model library.

### 4.7 Profiling and autotuning

There is **no runtime or compiler autotuning database** in current MLC. The
compiler applies fixed DLight/default schedules and optional low-batch
specialisation; it does not run AutoTVM/MetaSchedule tuning. Model libraries are
cached by configuration hash, but that is a build cache, not performance
evidence. Runtime KV sizing is an analytical memory estimate, not a measurement
`[M5]`. There is no persistent per-machine performance profile.

### 4.8 Extensibility

Adding an architecture requires a Python model definition plus compiler support;
adding a backend requires TVM codegen/runtime support. Apache-2.0. High expertise
barrier (TVM, MLIR, codegen).

### 4.9 Relevance to RAMforge

Reuse: ahead-of-time specialisation and symbolic shape ideas; evidence that
compiled kernels can be portable. Do not make RAMforge a compiler project; that
would duplicate a mature stack and violate the runtime's orchestration focus.

---

## 5. ExLlamaV2 → ExLlamaV3

### 5.1 Status

ExLlamaV2 is archived; its README directs development to ExLlamaV3 `[E10]`.
ExLlamaV3 is an active rewrite (commit `1a57275`, 2026-12-04) with a new EXL3
format and a modular model framework `[E1][E2]`.

### 5.2 Design philosophy

ExLlamaV3 targets fast local inference on modern consumer NVIDIA GPUs, with
flexible quantization and parallel inference. V3 is a new modular codebase with
EXL3 quantization, tensor/expert parallel inference and a three-tier KV cache
`[E2]`.

### 5.3 Execution pipeline

- HF-format model loading (not GGUF), config/module construction, weight
  quantisation/dequantisation.
- Paged KV cache allocated on GPU; optional CPU and disk tiers.
- Generator with continuous dynamic batching, speculative decoding, sampling.
- CUDA graphs and custom kernels for attention/GEMM; Torch extension.
- MoE CPU offload can issue CPU expert GEMMs while GPU computes other experts.

### 5.4 Hardware and backends

CUDA-first; ROCm is supported for RDNA/wave32 devices and CDNA is explicitly
rejected, so it is not a generic AMD path `[E1][E2]`. No CPU-only or Vulkan/Metal
dense execution. Multi-GPU supports tensor parallel (one process per GPU) and
expert parallel for consumer setups `[E2][E6]`. CPU offload is for MoE experts,
not dense layers; the packed-KV/CPU-expert paths have format/layout constraints
(2–8-bit cache, head_dim multiple of 32, `mul1` codebook) `[E3][E7]`.

### 5.5 Memory and KV

A three-tier paged KV cache: GPU pages, pinned CPU pages, and a disk page cache
`[E3][E4][E5]`. 2–8-bit cache quantization. CPU expert offload supports
whole-layer or per-layer expert-tail splitting with dynamic hot/cold placement
(`EXL3_MOE_CPU_SWAP`) `[E6][E7]`. This is the closest KV-tier design to
SGLang HiCache among local engines, but implemented for CUDA.

### 5.6 Quantization

EXL3 is a streamlined QTIP variant using trellis-coded quantization, with
per-tensor bitrate recipes, head/MTP/vision/embedding-specific bits and optional
Hessian-based optimisation `[E8][E9]`. It is a storage **and** execution format:
custom kernels decode EXL3 directly on GPU; CPU expert offload requires the
`mul1` codebook.

### 5.7 Profiling and autotuning

There is no general model/plan performance database. ExLlamaV3 does have
per-shape kernel autotuning and caching (cooperative EXL3 GEMM, Triton kernels),
a warmup schedule that compiles/captures all shapes, and persisted expert-
frequency/sparse-head profiles. Cache size (`max_num_tokens`) is manual, not
autotuned; GPU autosplit measures transients but is memory fitting, not
throughput planning `[E3][E6]`.

### 5.8 Extensibility and limits

Modular model/architecture framework; MIT license `[E11]`. Limits for RAMforge: CUDA
vendor focus, HF-format not GGUF, no CPU/Vulkan/iGPU path, no disk weight
streaming for dense models, and a Torch extension build matrix.

---

## 6. Colibrì

### 6.1 Identity

Primary project: **`JustVugg/colibri`** (also reachable as `justVugg/colibri`),
Apache-2.0, created 2026-07-01, active (commit `2a89b1d`, 2026-12-03; version
2.3.0 in `CHANGELOG.md`) `[C1][C2][C13]`. Other repositories with similar names
were not treated as the same project. The project is a pure-C hierarchical
inference engine for large MoE models, not a general dense-model runtime.

### 6.2 Architecture

One C engine per family group: `glm`/`colibri.c`, `qwen36.c`, `qwen38.c`,
`deepseek_v4.c`, `deepseek_v41.c`, `kimi_k3.c`, `mimo.c`, `olmoe.c`, `inkling.c`,
`glm53.c`, plus decision/image engines. Several registry entries cover multiple
model families, and some are amalgamated headers rather than literally one file. A shared `family_registry.py` drives the
Python control plane; `c/tier.h`, `c/backend_*.c`, `c/omp_tune.h`, `c/autotune.py`
are shared infrastructure `[C2][C11]`. Thirteen engines are documented.

### 6.3 Model loading

GGUF is read in place by default (`--mode link`) or copied into an expert-slot
layout (`--mode copy`) where each routed expert is one 4 KiB-aligned slab
(gate/up/down contiguous) `[C2]`. Dense/trunk tensors may be mmap read-only
views; expert slabs are read with `pread`/`io_uring`. The native container
format is custom int4/quantised expert data, but published GGUF K/I-quants are
also read in place.

### 6.4 Inference and residency

Decode routes top-k experts per layer. Experts live in three tiers: hot (VRAM
pin/tier), warm (RAM LRU/LFRU cache), cold (disk). `Model` tracks `eheat`
(access count), `elast` (recency), and a **LFRU** score
`(heat << 8) | (255 - min(age,255))`; eviction uses a 25%+4-frequency hysteresis
`[C9][C10]`. `pin_load`/`PIN=stats` pins a measured hot set; `REPIN` periodically
swaps hot/cold sets at a safe point; `DISK-CLASS` classifies demand loads as hot
or cold for profiling, not policy. `CACHE_ROUTE=1` optionally prefers resident
experts within a top-M window, changing routing and therefore requiring quality
gating.

### 6.5 I/O and overlap

`PIPE` worker threads issue expert `pread` while the matmul computes; `URING=1`
uses Linux `io_uring` for batched reads; `DIRECT=1` uses `O_DIRECT`; `PILOT`
uses router lookahead to prefetch next-layer experts; `PILOT_REAL` loads into
cache rather than only `WILLNEED`; `COUPLE` uses routing co-occurrence scores.
The code treats prefetch as speculative and protects against evicting live
experts `[C10]`.

### 6.6 Calibration and `coli tune`

`coli setup`/catalog uses an analytical `model_fit.py` estimator (measured RAM
bandwidth, GPU bandwidth from driver/name, **assumed** disk rates) to choose a
candidate model/placement `[C8]`. `coli plan` itself is exact-byte capacity
planning with a heuristic bottleneck, not a decode-speed predictor.

`coli tune` sweeps only scheduling knobs (OMP threads, NUMA, PIPE, DIRECT, CUDA
pipe/async, V4 loader lanes, expert capacity), never weights/quantization/top-k/
sampling. GLM uses a fixed replay that forces reference tokens and times decode;
sibling engines keep a live process, rotate deterministic prompts, and reject any
output byte drift. The docs' blanket byte-equality claim is not true of the GLM
replay path. Acceptance requires ≥3% median gain, expert hit rate within 0.5 pp,
p99/TTFT within +20%, and reverse-order winner/baseline confirmation `[C7]`.
Profiles are stored under `$XDG_CONFIG_HOME/colibri/tuning` with a fingerprint
over model files, engine binary, CPU topology and GPU inventory; resource winners
are re-admitted against the current plan `[C7]`.

### 6.7 Backends

CPU (OpenMP, AVX2/AVX-512/VNNI, NEON/SDOT), CUDA, Vulkan, Metal, HIP, and
experimental XDNA/NPU paths; the shared Vulkan tier supports a second device as
an expert tier `[C2][C10][C12]`. Multi-GPU is expert/layer placement, not generic
tensor parallelism; layers execute sequentially.

### 6.8 Limits

MoE-first; limited family coverage; custom kernels/loaders; selected dense
models run through the qwen36 engine but there is no general dense-model
coverage; aggressive specialisation increases maintenance; performance
depends heavily on storage and expert locality. The OpenAI-compatible server
documents batched prompts as unsupported and one request per slot, so it is not
a continuous-batching server. Benchmark evidence is largely project-reported
with a strong protocol but limited independent replication `[C2]`.

### 6.9 Engine-per-family versus common engine + adapters

**What the design buys:** family-specific tensor layouts, fused kernels, exact
routing semantics, tuned CPU/GPU paths, and freedom to exploit architecture
quirks. It is credible for a small set of frontier MoE families where every
percent matters.

**What it costs:** duplicated loaders, tokenizers, KV/attention code, tuning
logic, tests and bug fixes; narrow architecture coverage; high contributor bar;
inconsistent feature support across engines; hard to reuse in a general runtime.

**Assessment for RAMforge:** do not copy one-engine-per-family. Adopt a common
execution/orchestration architecture with **architecture adapters** (metadata,
tensor mapping, routing observation, KV layout, family policies) and
**measurement-justified kernel/policy specialisations**. llama.cpp already
provides the common execution and broad architecture coverage; RAMforge should
add adapters and policies, not new full engines. This is a hypothesis to test in
R2, not a proven performance equivalence.
