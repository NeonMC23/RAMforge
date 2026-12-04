# R1 — Runtime Architecture and Execution Engines

**Research date:** 2026-12-04  
**Status:** R1 research dossier, source-backed. No runtime code, dependencies, native pins, or protected files were changed.

## Scope

This dossier studies six primary local-inference systems and extracts architecture,
execution, memory, tuning, and extensibility lessons for RAMforge:

1. llama.cpp (pinned `7fe450e19305b828c199d602c23a8337aaa1f03b`)
2. vLLM
3. SGLang
4. MLC LLM
5. ExLlamaV2 → **ExLlamaV3** (V2 is archived; V3 is the active successor)
6. Colibrì (`JustVugg/colibri`)

Secondary systems (PowerInfer, FlexGen, TensorRT-LLM, vAttention) are referenced
only where they expose a genuinely different execution idea.

## Versions examined

| Project | Revision examined | Version / date | License |
|---|---|---|---|
| llama.cpp | `7fe450e19305b828c199d602c23a8337aaa1f03b` | v0.5.0, 2026-09-23 (pinned) | MIT |
| vLLM | `a4355878766db3707ffde3fe45b918ff3950309f` | main, 2026-12-04 | Apache-2.0 |
| SGLang | `95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19` | main, 2026-12-04 | Apache-2.0 |
| MLC LLM | `ca6274826acda36fc87c9f40218a8819318ff6bb` | 0.20.0.dev0, 2026-11-21 | Apache-2.0 |
| ExLlamaV3 | `1a572759cac402190a9a2b4e0d2cd0bed08c0896` | 1.7.0, 2026-12-04 | MIT |
| Colibrì | `2a89b1db88c2dac71d365c11385522da45e2e3b3` | 2.3.0, 2026-12-03 | Apache-2.0 |

ExLlamaV2 is archived; its README points to ExLlamaV3. MLC's shallow clone did
not populate `3rdparty/tvm`/`xgrammar`, so its kernel internals are cited from
MLC-side wiring and official docs, not from the TVM submodule.

## Method and evidence labels

Evidence was collected from official repositories (shallow clones at the commits
listed in [SOURCES.md](SOURCES.md)), official documentation, source code, peer-reviewed
papers, and project-published benchmarks. Access date: **2026-12-04**.

Every claim carries one of these labels in the detailed documents:

- **Verified (source)** — directly visible in current source or official docs.
- **Verified (paper)** — stated in a peer-reviewed paper.
- **Project-reported** — published by the project, not independently reproduced here.
- **Historical RAMforge evidence** — measured in earlier RAMforge campaigns on this machine.
- **Unknown / not verified** — not established; no value is invented.

No benchmark was executed during R1. No model was downloaded.

## Executive summary

### The six systems are not substitutes

They occupy different design points:

| System | Design point | Best fit for RAMforge |
|---|---|---|
| **llama.cpp** | Single-binary C/C++ GGUF engine, broad hardware, local + small server | **Execution substrate.** Already the validated path through forgeCORE. |
| **vLLM** | High-throughput multi-user GPU serving with PagedAttention | Scheduler/KV/prefix-cache concepts; not a local constrained-runtime dependency. |
| **SGLang** | Structured LM programs + RadixAttention + HiCache | Prefix/KV hierarchy and adaptive speculation concepts; not a local runtime dependency. |
| **MLC LLM** | Compiler-first universal deployment (TVM Unity) | Compiler/codegen ideas; too heavy as RAMforge's orchestration core. |
| **ExLlamaV3** | Consumer-NVIDIA quantization + paged KV tiers + MoE CPU offload | EXL3/KV-tier/MoE-offload ideas; CUDA-vendor lock and HF-format focus. |
| **Colibrì** | Pure-C, per-family MoE engines with hot/warm/cold expert residency | **Closest conceptual match** for constrained-MoE residency and measured tuning; per-family engines are a trade-off, not a requirement. |

### Most important findings

1. **llama.cpp already contains more orchestration than its reputation suggests.**
   The pinned tree has dynamic backend registration, a backend graph scheduler,
   layer/row/tensor multi-GPU split, mmap/load modes, unified/multi-sequence KV,
   KV quantization types, speculative decoding in `common/`, and `--fit` memory
   fitting (`common/fit.cpp`). It does **not** have persistent per-model/hardware
   performance profiles or a performance predictor.
2. **Server engines optimize a different objective.** vLLM and SGLang win on
   batched multi-user throughput through paged/radix KV, continuous batching,
   prefix reuse, CUDA graphs, and compilation. Those mechanisms are valuable
   concepts, but their Python/PyTorch stacks, CUDA-centric assumptions, and
   server memory models are a poor fit for RAMforge's local, heterogeneous,
   constrained-hardware role.
3. **ExLlamaV3 is the most relevant quantization/KV-tier design after llama.cpp.**
   It implements EXL3 (QTIP-derived), 2–8-bit KV cache, GPU→CPU→disk paged KV
   tiers, tensor/expert parallel inference, and experimental CPU expert offload
   for MoE. It is CUDA-first and HF-format-first.
4. **Colibrì validates the residency thesis but at a high maintenance cost.**
   It classifies experts hot/warm/cold, keeps a heat/recency LFRU policy, streams
   cold experts with `pread`/`io_uring` + a `PIPE` worker pool, uses router
   lookahead (`PILOT`) and an optional cache-aware routing lever, and has a
   quality-gated `coli tune` loop with persisted per-machine profiles (note the
   GLM replay path forces reference tokens rather than comparing free output).
   Its one-engine-per-family design is an implementation trade-off: it enables
   aggressive specialisation but duplicates kernels, loaders, tests, and tuning.
5. **RAMforge's differentiator should be intelligence, not another kernel engine.**
   No studied project combines: cross-runtime model/hardware profiling, a
   persistent performance database with confidence, context/workload-aware
   planning, unified weights/KV/expert residency, and quality-constrained
   adaptation. That is the credible RAMforge opportunity.

### Which ideas to reuse

- **llama.cpp:** all native execution, GGUF loading, backend registry, graph
  scheduler, KV cache, speculative verification, mmap/load modes. Keep it behind
  forgeCORE.
- **vLLM:** block-based KV accounting, prefix-cache identity, chunked-prefill and
  token-budget scheduling concepts, sleep/offload levels.
- **SGLang:** RadixAttention/prefix-tree reuse, LRU/LFU/SLRU/TLRU eviction
  policies, HiCache L1/L2/L3 KV hierarchy, adaptive speculative steps with
  per-batch-size EMA and hysteresis.
- **MLC LLM:** ahead-of-time model library compilation, symbolic shape
  specialisation, generated kernels per backend; use as a comparison point, not
  a dependency.
- **ExLlamaV3:** EXL3/QTIP quantization quality/throughput trade-off, KV cache
  precision tiers, paged KV CPU/disk tiers, CPU expert offload with hot/cold
  swapping.
- **Colibrì:** expert heat/recency scoring, persistent measured tuning with
  output-drift and tail-latency gates, reverse-order confirmation, machine/model/
  engine fingerprints, analytical decode estimation from bandwidth.

### What must not be copied blindly

- Per-family full engines (Colibrì): high maintenance, narrow coverage.
- Python-first serving stacks (vLLM/SGLang): wrong dependency and deployment
  model for a Rust local runtime.
- Compiler-first deployment (MLC): build-time complexity and model-library
  distribution.
- Vendor-locked CUDA paths (ExLlamaV3): conflicts with RAMforge's heterogeneous
  CPU/iGPU/dGPU direction.

## Documents

| File | Contents |
|---|---|
| [PROJECT_ARCHITECTURES.md](PROJECT_ARCHITECTURES.md) | Per-project architecture, pipeline, backends, scheduling, memory, quantization, tuning, extensibility |
| [COMPARATIVE_ANALYSIS.md](COMPARATIVE_ANALYSIS.md) | Cross-project matrix and workload-specific comparisons |
| [COLIBRI_DEEP_DIVE.md](COLIBRI_DEEP_DIVE.md) | Dedicated Colibrì source investigation and engine-per-family evaluation |
| [BENCHMARK_EVIDENCE.md](BENCHMARK_EVIDENCE.md) | Published measurements, reliability classes, methodology proposal |
| [RAMFORGE_OPPORTUNITIES.md](RAMFORGE_OPPORTUNITIES.md) | Reuse, improve, and novel research hypotheses |
| [PROPOSED_ARCHITECTURE.md](PROPOSED_ARCHITECTURE.md) | Evidence-based RAMforge architecture and staged roadmap |
| [SOURCES.md](SOURCES.md) | Consolidated bibliography, commits, licenses, access dates |
| [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) | Unresolved questions and required R2 experiments |

## What R2 should investigate first

1. **Cross-runtime performance intelligence.** Build a profile schema and
   predictor that can ingest llama.cpp, Colibrì-style, and external-server
   measurements without conflating incompatible identities.
2. **Quality-constrained tuning.** Port the *idea* (not code) of Colibrì's
   output-drift/tail-latency gates and reverse-order confirmation into RAMforge's
   calibration loop; test on the existing pinned llama.cpp path.
3. **Unified residency policy.** A single budget spanning weights, KV, draft,
   and MoE experts, with explicit states and admission, evaluated against
   Colibrì's expert-tier behaviour and SGLang's HiCache tiering.
4. **Context/workload-aware planning.** Predict TTFT, decode, and memory for a
   requested context/batch/device plan before execution, with calibrated
   confidence intervals.
5. **Backend numerical identity.** Establish per-backend output-equivalence
   baselines and quality gates before any cross-backend performance comparison.

## Non-goals

R1 does not implement any of the above, does not benchmark the projects, and does
not recommend replacing llama.cpp as the execution engine.
