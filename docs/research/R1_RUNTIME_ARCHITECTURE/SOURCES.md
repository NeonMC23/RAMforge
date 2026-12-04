# Sources and Evidence Register

All sources accessed **2026-12-04** unless stated otherwise. Repository citations
use the inspected commit; file paths are relative to the repository root. Line
numbers drift, so citations use file/function names where possible.

## llama.cpp (pinned)

| ID | Source | URL / reference | Notes |
|---|---|---|---|
| L1 | Repository | https://github.com/ggml-org/llama.cpp/tree/7fe450e19305b828c199d602c23a8337aaa1f03b | Pinned `7fe450e…`; MIT |
| L2 | Public API | https://github.com/ggml-org/llama.cpp/blob/7fe450e19305b828c199d602c23a8337aaa1f03b/include/llama.h | Load modes, split modes, KV types, offload |
| L3 | ggml backend API | https://github.com/ggml-org/llama.cpp/blob/7fe450e19305b828c199d602c23a8337aaa1f03b/ggml/include/ggml-backend.h | Backend registry/scheduler |
| L4 | Model load/offload | https://github.com/ggml-org/llama.cpp/blob/7fe450e19305b828c199d602c23a8337aaa1f03b/src/llama-model.cpp | Tensor placement, split modes, offload |
| L5 | mmap/advice | https://github.com/ggml-org/llama.cpp/blob/7fe450e19305b828c199d602c23a8337aaa1f03b/src/llama-mmap.cpp | `MAP_POPULATE`, `MADV_WILLNEED/DONTNEED` |
| L6 | Memory fit | https://github.com/ggml-org/llama.cpp/blob/7fe450e19305b828c199d602c23a8337aaa1f03b/common/fit.cpp | `common_fit_params`, memory-only fit |
| L7 | Speculative | https://github.com/ggml-org/llama.cpp/tree/7fe450e19305b828c199d602c23a8337aaa1f03b/common | `speculative.cpp/.h` |
| L8 | Benchmark tool | https://github.com/ggml-org/llama.cpp/blob/7fe450e19305b828c199d602c23a8337aaa1f03b/tools/llama-bench/README.md | Explicit sweeps, not autotuning |
| L9 | Server docs | https://github.com/ggml-org/llama.cpp/blob/7fe450e19305b828c199d602c23a8337aaa1f03b/tools/server/README.md | `--cont-batching`, `-np`, slots |
| L10 | License | https://github.com/ggml-org/llama.cpp/blob/7fe450e19305b828c199d602c23a8337aaa1f03b/LICENSE | MIT |

## vLLM

| ID | Source | URL | Notes |
|---|---|---|---|
| V1 | Repository | https://github.com/vllm-project/vllm/tree/a4355878766db3707ffde3fe45b918ff3950309f | Commit 2026-12-04; Apache-2.0 |
| V2 | Architecture overview | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/docs/design/arch_overview.md | V1 processes, scheduler, workers |
| V3 | Paged attention design | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/docs/design/paged_attention.md | Historical note; attention backends |
| V4 | Automatic prefix caching | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/docs/features/automatic_prefix_caching.md | Block-hash prefix reuse |
| V5 | CUDA graphs | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/docs/design/cuda_graphs.md | Modes, batch dispatch |
| V6 | torch.compile | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/docs/design/torch_compile.md | Default compilation, cache |
| V7 | Sleep mode | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/docs/features/sleep_mode.md | Weight CPU backup/KV discard |
| V8 | Cache config | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/vllm/config/cache.py | `gpu_memory_utilization`, prefix caching, KV offload |
| V9 | Scheduler | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/vllm/v1/core/sched/scheduler.py | Token budget, chunked prefill |
| V10 | Model registry | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/vllm/model_executor/models/registry.py | Architecture registration |
| V11 | Platforms | https://github.com/vllm-project/vllm/tree/a4355878766db3707ffde3fe45b918ff3950309f/vllm/platforms | CUDA/ROCm/CPU/XPU/TPU/Zen |
| V12 | PagedAttention paper | https://arxiv.org/abs/2309.06180 | SOSP 2023; 2–4× throughput claim |
| V13 | vLLM launch blog | https://vllm.ai/blog/2023-06-20-vllm | Project-reported up-to-24× vs HF |
| V14 | Weight offload config | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/vllm/config/offload.py | `cpu_offload_gb`, async prefetch |
| V15 | Extensible KV cache | https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/vllm/v1/worker/extensible_kv_cache.py | Measured KV sizing, headroom margins |

## SGLang

| ID | Source | URL | Notes |
|---|---|---|---|
| S1 | Repository | https://github.com/sgl-project/sglang/tree/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19 | Commit 2026-12-04; Apache-2.0 |
| S2 | Docs index | https://github.com/sgl-project/sglang/blob/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19/docs/index.mdx | RadixAttention positioning |
| S3 | Radix eviction | https://github.com/sgl-project/sglang/blob/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19/docs/docs/advanced_features/radix_eviction_policy.mdx | LRU/LFU/SLRU/TLRU/state_cost |
| S4 | Adaptive speculation | https://github.com/sgl-project/sglang/blob/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19/docs/docs/advanced_features/adaptive_speculative_decoding.mdx | EMA/hysteresis/CUDA-graph tiers |
| S5 | Quantized KV | https://github.com/sgl-project/sglang/blob/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19/docs/docs/advanced_features/quantized_kv_cache.mdx | FP8/FP4/INT8 |
| S6 | Quantization | https://github.com/sgl-project/sglang/blob/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19/docs/docs/advanced_features/quantization.mdx | Methods/platform table |
| S7 | Scheduler | https://github.com/sgl-project/sglang/blob/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19/python/sglang/srt/managers/scheduler.py | Continuous batching/overlap |
| S8 | Radix cache | https://github.com/sgl-project/sglang/blob/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19/python/sglang/srt/mem_cache/radix_cache.py | Prefix tree implementation |
| S9 | Adaptive state | https://github.com/sgl-project/sglang/blob/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19/python/sglang/srt/speculative/adaptive_runtime_state.py | Controller/state |
| S10 | SGLang paper | https://arxiv.org/abs/2312.07104 | NeurIPS 2024; up to 6.4× |
| S11 | LMSYS blog | https://lmsys.org/blog/2024-01-17-sglang/ | Project-reported comparisons |
| S12 | HiCache design | https://github.com/sgl-project/sglang/blob/95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19/docs/docs/advanced_features/hicache_design.mdx | L1 GPU/L2 host/L3 storage |

## MLC LLM

| ID | Source | URL | Notes |
|---|---|---|---|
| M1 | Repository | https://github.com/mlc-ai/mlc-llm/tree/ca6274826acda36fc87c9f40218a8819318ff6bb | Commit 2026-11-21; Apache-2.0 |
| M2 | Introduction | https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/docs/get_started/introduction.rst | Compile/deploy workflow |
| M3 | Compile model libraries | https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/docs/compilation/compile_models.rst | Quantization, model lib, overrides |
| M4 | TVM install | https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/docs/install/tvm.rst | Backends/toolchain |
| M5 | C++ engine | https://github.com/mlc-ai/mlc-llm/tree/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve | Engine/actions/model/prefix cache |
| M6 | Prefix cache | https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve/prefix_cache.cc | Radix prefix cache |
| M7 | Quantization | https://github.com/mlc-ai/mlc-llm/tree/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/quantization | Group/AWQ/FP8/FT |
| M8 | Multi-GPU blog | https://blog.mlc.ai/2023/10/19/Scalable-Language-Model-Inference-on-Multiple-NVDIA-AMD-GPUs | 34.5 tok/s 2×4090 etc. |
| M9 | TensorIR/MetaSchedule | https://arxiv.org/abs/2207.10211 | Compiler foundations |
| M10 | Platform table | https://github.com/mlc-ai/mlc-llm/tree/ca6274826acda36fc87c9f40218a8819318ff6bb#readme | CUDA/ROCm/Vulkan/Metal/OpenCL |

## ExLlamaV3 (and archived V2)

| ID | Source | URL | Notes |
|---|---|---|---|
| E1 | Repository | https://github.com/turboderp-org/exllamav3/tree/1a572759cac402190a9a2b4e0d2cd0bed08c0896 | Commit 2026-12-04; MIT |
| E2 | README | https://github.com/turboderp-org/exllamav3/blob/1a572759cac402190a9a2b4e0d2cd0bed08c0896/README.md | Features, install, EXL3 |
| E3 | Generator | https://github.com/turboderp-org/exllamav3/blob/1a572759cac402190a9a2b4e0d2cd0bed08c0896/exllamav3/generator/generator.py | Batching, cache tiers, draft |
| E4 | CPU page cache | https://github.com/turboderp-org/exllamav3/blob/1a572759cac402190a9a2b4e0d2cd0bed08c0896/exllamav3/generator/cpu_cache.py | Pinned CPU KV tier |
| E5 | Disk page cache | https://github.com/turboderp-org/exllamav3/blob/1a572759cac402190a9a2b4e0d2cd0bed08c0896/exllamav3/generator/disk_cache.py | Third KV tier |
| E6 | Model init/offload | https://github.com/turboderp-org/exllamav3/blob/1a572759cac402190a9a2b4e0d2cd0bed08c0896/exllamav3/model_init.py | Split/TP/EP, MoE CPU offload |
| E7 | CPU MoE path | https://github.com/turboderp-org/exllamav3/blob/1a572759cac402190a9a2b4e0d2cd0bed08c0896/exllamav3/modules/block_sparse_mlp_cpu.py | Expert offload/split |
| E8 | Conversion guide | https://github.com/turboderp-org/exllamav3/blob/1a572759cac402190a9a2b4e0d2cd0bed08c0896/doc/convert.md | EXL3 bitrates/recipes |
| E9 | QTIP | https://arxiv.org/abs/2406.11235 ; https://github.com/Cornell-RelaxML/qtip | QTIP paper; reference repo GPL-3.0 |
| E10 | ExLlamaV2 archive note | https://github.com/turboderp-org/exllamav2 | “archived for now … continues on ExLlamaV3” |
| E11 | License | https://github.com/turboderp-org/exllamav3/blob/1a572759cac402190a9a2b4e0d2cd0bed08c0896/LICENSE | MIT |

## Colibrì

| ID | Source | URL | Notes |
|---|---|---|---|
| C1 | Repository | https://github.com/JustVugg/colibri/tree/2a89b1db88c2dac71d365c11385522da45e2e3b3 | Commit 2026-12-03; Apache-2.0 |
| C2 | README + GGUF docs | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/README.md ; https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/docs/gguf.md | Engines, modes, formats |
| C3 | Tuning/knobs | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/docs/tuning.md | Expert tiers, PIPE, PILOT, pin/repin |
| C4 | Benchmarks | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/docs/benchmarks.md | Measured tables |
| C5 | Benchmark protocol | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/docs/benchmarking.md | Five rules, cache/IO controls |
| C6 | Cache-aware routing | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/docs/CACHE_ROUTE.md | Opt-in, quality-affecting |
| C7 | Autotuner | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/c/autotune.py | Sweep, gates, fingerprint, profiles |
| C8 | Analytical estimator | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/c/model_fit.py | Bandwidth/placement estimates |
| C9 | LFRU policy | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/c/tier.h | Score/hysteresis |
| C10 | Main engine | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/c/colibri.c | Expert load/pin/repin/PIPE/PILOT |
| C11 | Family registry | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/c/family_registry.py | Family/model mapping |
| C12 | Vulkan docs | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/docs/vulkan.md | Backend behavior/arithmetic |
| C13 | Changelog | https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/CHANGELOG.md | 2.3.0, 2026-12-02 |

## Secondary architecture references

| ID | Source | URL | Notes |
|---|---|---|---|
| X1 | PowerInfer | https://arxiv.org/abs/2312.12456 | Hot/cold neuron activation, CPU/GPU hybrid |
| X2 | FlexGen | https://arxiv.org/abs/2303.06865 | Offloading, LP scheduling, zig-zag |
| X3 | TensorRT-LLM | https://nvidia.github.io/TensorRT-LLM/ | Compiled NVIDIA serving |
| X4 | vAttention | https://arxiv.org/abs/2405.04437 | Alternative KV memory management |

## License summary

| Project | License | Integration note |
|---|---|---|
| llama.cpp/ggml | MIT | Compatible; native execution through forgeCORE |
| vLLM | Apache-2.0 | Concepts/optional external adapter |
| SGLang | Apache-2.0 | Concepts |
| MLC LLM | Apache-2.0 | Concepts/tooling |
| ExLlamaV3 | MIT | Concepts; Torch/CUDA dependency |
| QTIP reference | GPL-3.0 | **Do not copy**; license review before any EXL3-derived integration |
| Colibrì | Apache-2.0 | Concepts; engine-coupled code |

## Known source discrepancies and limits

1. **MLC clone is thin.** `3rdparty/tvm` (mlc-ai/relax), `xgrammar` and other
   submodules were not populated in the shallow clone. MLC-side wiring was
   inspected; the actual paged-attention kernels and TVM schedules were not.
   Claims about kernels are therefore limited to MLC's wiring/docs.
2. **Colibrì version/documentation drift.** README, website and docs disagree in
   places (e.g. version 2.1.0 vs 2.3.0; engine counts). The inspected commit and
   CHANGELOG were treated as authoritative. Some source comments are in Italian;
   the dossier relies on code structure and English docs. Additional
   discrepancies found in source: “one file per family” is approximate (some
   engines are amalgamated headers); “no BLAS” is false for qwen36 on Apple
   Accelerate; `coli plan` is capacity-only while `model_fit.py` speed estimates
   are used by setup/catalog; and GLM `coli tune` forces reference tokens rather
   than comparing free generated bytes, unlike the sibling-engine path.
3. **ExLlamaV2 vs V3.** V2 is archived; this dossier analyses V3. V2 README
   claims are historical.
4. **Benchmark claims** are project-reported; none were independently reproduced
   in R1. The historical RAMforge numbers are internal evidence from a previous
   campaign, not an independent comparison.
