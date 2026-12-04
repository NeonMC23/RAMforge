# Colibrì Deep Dive

**Repository:** `JustVugg/colibri` (GitHub also resolves `justVugg/colibri`)
**Commit inspected:** `2a89b1db88c2dac71d365c11385522da45e2e3b3` (2026-12-03)
**License:** Apache-2.0 `[C1]`
**Version:** 2.3.0 (CHANGELOG, 2026-12-02) `[C13]`

## 1. Identity and disambiguation

The project studied here is the pure-C hierarchical MoE engine by JustVugg. It
was created 2026-07-01 and is actively developed (thousands of commits; release
2.3.0). Similar names/forks exist; a fork or mirror was not treated as the
canonical implementation. The repository contains `c/` (engines and kernels),
`colibri/` (Python control plane), `docs/`, `desktop/`, `ui/`, and `tests/`.

The README describes:
- “hierarchical inference engine for frontier MoE models”;
- hot experts on GPU, warm in RAM, cold streamed from NVMe;
- pure C, one file per model family;
- optional CUDA/Vulkan/Metal;
- thirteen engines, ten for language models `[C2]`.

This is not a general GGUF runtime in the llama.cpp sense. It is a
**model-family-specialised engine collection with shared residency/I/O/tuning
infrastructure**.

## 2. Supported families and engine mapping

`docs/gguf.md` maps GGUF `general.architecture` to engines `[C2]`:

| Architecture / models | Engine |
|---|---|
| qwen35moe / qwen35 (Qwen3.5/3.6/3.8, Qwen3-Coder, Flint, Muse Spark, LFM3-VL) | qwen36 |
| qwen4exp (Qwen3.8-Flash-Next) | qwen38 |
| deepseek4 | deepseek_v4 |
| deepseek41 | deepseek_v41 |
| inkling / inkling2 / inkling2_loop | inkling |
| glm5-next | glm53 |
| glm-dsa (GLM-5.2/5.3, Mistral-Large-4) | colibri |
| mimo2 | mimo |
| olmoe | olmoe |
| kimi-k3 | kimi_k3 |
| image / decision models | qwenimage / laya / gliner_decide / clef |

The Python control plane uses `family_registry.py` as the authoritative family
registry; engine names are generated from it `[C11]`. Feature support is not
uniform: the README explicitly lists engines without CUDA backends and documents
Vulkan/Metal limitations per engine `[C2]`.

## 3. Model loading

Two modes:

- `--mode link` (default): read the GGUF where it is, no copy.
- `--mode copy`: write a `model.colibri.gguf` where dense tensors are copied
  byte-for-byte and each layer's routed experts are re-laid out as one expert
  per 4 KiB-aligned slot (gate/up/down contiguous), so one expert is one aligned
  read `[C2]`.

The loader supports GGUF K-quants/I-quants and MXFP4 from IQ1_S to Q8_0 without a
second quantization. Dense/trunk tensors can be read-only mmap views; expert
slabs are read on demand. The `copy` layout is an explicit I/O optimisation for
random expert access, not a new numerical format.

The engine's `QT` tensor abstraction tracks whether a tensor is an mmap view
(file-backed, pageable) or a resident allocation; `qt_rb` deliberately returns
zero resident bytes for mmap views `[C10]`. This distinction is important for
RSS accounting and for deciding what can be evicted.

## 4. Inference path

The GLM engine (`c/colibri.c`) is the reference implementation. A forward pass:

1. Tokenizes/embeds the prompt; dense trunk layers execute on CPU or GPU.
2. For each MoE layer, the router selects top-k experts.
3. Each selected expert is looked up in the per-layer expert cache
   (`ecache`, `pin`). A hit executes from RAM/VRAM; a miss loads the expert from
   disk (`expert_load_impl`) into an `ESlot`.
4. Expert gate/up/down matmuls run with family-specific quantized kernels;
   results are combined by routing weights.
5. Attention/KV, shared experts and dense projections run according to the
   engine's device policy.
6. Sampling and detokenization are handled by the engine/serve layer.

Kernels are hand-written per family (int4/int8/FP8/GGUF types, AVX2/AVX-512/VNNI,
NEON/SDOT, CUDA/Vulkan/Metal). This is why the engine files are large and why
performance is family-specific.

## 5. Expert classification, placement and routing

### Hot / warm / cold

There is **no three-way placement classifier**. The terms describe residency,
not a function that chooses a tier:

- **Hot:** pinned in VRAM (GPU expert tier or `pin` set) and/or the hottest
  resident experts.
- **Warm:** resident in the RAM LRU/LFRU expert cache.
- **Cold:** on disk, loaded on demand.

Placement is usage-ranked pin + per-layer LRU + a separate VRAM expert tier +
disk. `expert_classify()` only labels a demand load for profiling.

### Heat and recency

`Model` tracks:
- `eheat[layer][expert]`: access count/heat;
- `elast[layer][expert]`: last-access tick;
- `pin_slot_by_expert`, `ecache_slot_by_expert`: residency maps;
- `g_pilot`, `g_repin`, `g_pin` controls.

The tier policy uses **LFRU**, not plain LRU:

```c
score = (heat << 8) | recent;      // recent = 255 - min(age,255)
```

with a 25% + 4-frequency hysteresis before replacing a resident expert
`[C9]`. This preserves frequently used experts against one-off bursts while
still aging cold entries.

### Classification for profiling

`expert_classify()` labels a demand load warm/cold using a **pre-bump** snapshot
(`elast_pre`) so the current access cannot make a first-ever expert look warm. A
never-touched expert is definitely cold; otherwise the age against a private
clock decides. This classification is measurement-only (`DISK-CLASS`) and does
not choose the file descriptor or residency `[C10]`.

### Repin and pinning

- `PIN=stats PIN_GB=g` pins the hottest experts from a measured usage profile.
- `REPIN=N` periodically swaps hot/cold sets at a safe point; the code comments
  stress that all device work must be synchronized and that in-flight experts
  are protected.
- Automatic history pinning and adaptive LRU share the RAM budget; explicit
  settings remain authoritative `[C3]`.

### Optional cache-aware routing

`CACHE_ROUTE=1` is an **opt-in, quality-affecting** policy: keep true top-J
always, fill the remaining top-K slots preferring experts already resident in
pin ∪ LRU (and, for qwen36, VRAM then RAM), within a top-M window. It reports
swap rate, agreement and KL. Default is off; the docs say to treat it as
experimental until quality gates pass `[C6]`. This is distinct from `PILOT`,
which prefetches weights without changing expert ids.

## 6. NVMe streaming, I/O and overlap

The disk path is the defining mechanism:

- **Demand load:** `expert_load_impl` reads the expert's gate/up/down quantized
  blocks (and scale sidecar `.qs`) with `pread`, into a 4 KiB-aligned slot.
- **`PIPE=1`:** a pool of I/O worker threads issues misses ahead of the matmul;
  the matmul waits only when it reaches an expert whose load is not complete.
  `PIPE` is default-on on Windows, default-off elsewhere in source; docs describe
  it as the async expert-load pool.
- **`URING=1`:** Linux `io_uring` batched load/completion backend; implies PIPE.
- **`DIRECT=1`:** `O_DIRECT` expert reads; measured +65% on a Strix Halo in
  project docs, default off because it is host/FS dependent `[C3]`.
- **`PILOT=1`:** router-lookahead prefetch for the next layer. `PILOT_REAL=1`
  loads into the cache rather than only issuing `MADV_WILLNEED`; `PILOT_TWO`
  is a two-step lookahead. Mis-predicted prefetch is bounded and protected by
  an eviction guard so it cannot evict a live expert `[C10]`.
- **`COUPLE`:** coupling-scored cross-layer prefetch from measured routing
  co-occurrence.
- **NUMA:** `COLI_NUMA` interleaves resident weights; per-slab `mbind` for
  pinned experts.

The project's benchmark protocol is unusually rigorous for a small project:
state cache state, request size/alignment/queue depth, match the engine's access
pattern, run an independent control, and compare quality next to throughput
`[C5]`. It explicitly records retractions.

## 7. Calibration and `coli tune`

### Plan and setup are different

`coli setup`/catalog uses `model_fit.py` to estimate decode speed from:
- measured RAM read bandwidth (a two-second memchr scan, one process per core);
- measured CPU vector pace (L2-resident scan);
- GPU bandwidth from the CUDA driver or a name table;
- disk class (NVMe/SSD/HDD) and **assumed** random-read rates (not measured);
- model bytes, active experts, family fixed cost per layer, MTP tokens/forward.

`coli plan` is **not** a speed predictor: it reads exact tensor bytes and
measured free RAM/VRAM/disk, applies a placement policy, and reports hot VRAM /
warm RAM / cold disk plus a per-layer cache cap and a heuristic bottleneck. Its
projected hit rate is a capacity ratio, not a measured hit rate `[C8]`.
The estimator constants are fitted to two machines, not universal physics, and
the file documents the calibration set and caveats.

### Tuning

`coli tune` sweeps only execution/scheduling knobs:

`OMP_NUM_THREADS`, `COLI_NUMA`, `PIPE`, `DIRECT`, `COLI_CUDA_PIPE`,
`COLI_CUDA_ASYNC`, `V4_LOADER_LANES`, `RAM_GB`, `K3_EXPERT_GB`.

It never sweeps weights, quantization, top-k/top-p, sampling, or `CACHE_ROUTE`
`[C7]`.

Measurement protocol:
- GLM: fixed-token replay **forces the reference continuation** and times decode;
  it does not compare generated bytes against a free run.
- Sibling engines: one live serve process, deterministic rotating prompts; the
  first run's bytes are the contract and any drift raises `OutputDrift`.
- The docs' blanket statement that greedy output is compared for every candidate
  is not true of the GLM replay path; the code is asymmetric.
- Acceptance: median throughput ≥3% over baseline, expert hit rate within
  0.5 pp, p99/TTFT within +20%.
- Reverse-order confirmation: winner first, baseline last, so the baseline gets
  any remaining warm-cache/thermal advantage; the profile is accepted only if
  the winner still wins.

Persistence:
- Profile JSON under `$XDG_CONFIG_HOME/colibri/tuning` (or `%LOCALAPPDATA%`).
- Fingerprint = schema + CPU model/topology + GPU names/VRAM + model path/files
  (size, mtime) + engine binary (size, mtime).
- Volatile available RAM is deliberately excluded from the fingerprint; a
  resource winner is re-admitted against the current safe plan at load `[C7]`.
- Saved profile stores baseline, candidates, winner, validation, gain, plan.

This is the most directly reusable idea for RAMforge: **quality-preserving,
persisted, reverse-confirmed tuning with explicit admission**.

## 8. Backends

- **CPU:** OpenMP; AVX2/AVX-512/VNNI, NEON/SDOT; hand-written quantized kernels;
  hot-team/thread pinning (`omp_tune.h`) and NUMA.
- **CUDA:** custom CUDA kernels per family; expert tier on device; multi-GPU
  expert/layer placement; CUDA pipe/async; no generic tensor parallelism.
- **Vulkan:** shared Vulkan backend, cooperative-matrix shaders, second device as
  expert tier (`COLI_VK_DEV2`), per-engine limitations.
- **Metal:** several engines; documented gaps and tuning reports.
- **HIP:** same CUDA source for AMD GPUs; backend loader; quality caveats.
- **XDNA/NPU:** experimental backend for some engines.

Backend support is **engine-dependent**, not a uniform runtime guarantee. The
project publishes per-engine GPU support and arithmetic caveats `[C2]`.

## 9. Actual limitations

1. **Narrow family coverage.** Thirteen engines, not a general GGUF runtime.
2. **MoE-first.** Some dense models run through the qwen36 engine, but the design
   and benchmarks are expert-centric.
3. **Custom engine code.** Loaders, kernels, KV, tokenizers and tuning are
   duplicated per family; bugs must be fixed repeatedly.
4. **Backend asymmetry.** CUDA/Vulkan/Metal support varies by engine; numerical
   output can differ across devices and runs; quality checks are mandatory.
5. **Multi-GPU is placement, not generic TP.** Layers execute sequentially;
   expert tiers are distributed; not a tensor-parallel serving engine.
6. **Storage assumptions.** The cold path assumes random 19 MiB expert reads and
   a fast NVMe; a USB 2.0 HDD or compressed btrfs changes the physics.
7. **Calibration scope.** Tuning is per model/machine/engine and scheduling-only;
   not a cross-model performance predictor.
8. **Evidence.** Benchmarks are project-reported with a strong protocol but
   limited independent replication; estimates are explicitly estimates.

## 10. Engine-per-family versus common engine + adapters

### What Colibrì gains

- Exact tensor layout and routing semantics per family.
- Fused/family-specific kernels (e.g. MLA absorb, shared experts, MTP heads).
- Freedom to choose odd layouts (4 KiB expert slots, custom int4) without a
  general abstraction tax.
- Tuning can exploit family-specific knobs and fixed replay.

### What it costs

- Every loader/tokenizer/KV/attention path is reimplemented.
- Coverage is limited to families the author supports.
- Testing/CI grows with engines; feature parity is uneven.
- A general runtime cannot easily reuse the engine internals.

### RAMforge alternative

**A common execution and orchestration architecture with architecture adapters,
family policies, and measurement-justified kernel specialisations.**

- **Common:** llama.cpp/ggml execution, GGUF loader, backend registry, graph
  scheduler, KV, sampling, speculative verification.
- **Adapters:** architecture metadata, tensor naming/layout, routing observation,
  KV layout, tokenizer/chat template, family-specific constraints.
- **Policies:** residency, prefetch, eviction, thread/device selection, KV
  precision, speculative K.
- **Specialisations:** only when a measured end-to-end bottleneck justifies a
  native kernel/patch; keep the pin and patch discipline.

This is likely to match Colibrì on **orchestration intelligence** (residency,
tuning) while inheriting llama.cpp's broader coverage and maintenance. It will
not automatically match Colibrì's hand-fused kernels on its supported families;
that is the trade-off R2 must measure.

## 11. Reusable concepts vs implementable code

| Idea | Reuse? | Notes |
|---|---|---|
| Hot/warm/cold expert tiers | **Concept** | RAMforge can model tiers; native expert movement is blocked by current APIs. |
| LFRU heat+recency | **Concept/algorithm** | Small, testable policy; no code copy needed. |
| Router-lookahead prefetch | **Concept** | Requires routing visibility and safe prefetch API. |
| `PIPE`/`io_uring` I/O overlap | **Concept** | RAMforge may use for its own staging; native weight streaming is separate. |
| Quality-gated `coli tune` | **Concept/design** | Strongest reusable process; implement independently. |
| Fingerprinted profiles + admission | **Concept/design** | Directly applicable to RAMforge profile DB. |
| Analytical decode estimator | **Concept** | Calibrate on RAMforge hardware; avoid unvalidated constants. |
| One engine per family | **No** | Reject for RAMforge. |
| Colibrì C kernels | **Not directly** | Apache-2.0 permits reuse with notices, but they are engine-coupled and GGUF-subset-specific; do not copy without a measured need. |
| Custom expert container | **No** | RAMforge must stay GGUF-compatible. |
