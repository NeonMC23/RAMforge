# RAMforge Opportunities

This document separates **reuse**, **improvement**, and **research hypotheses**.
It does not propose replacing llama.cpp as the execution engine.

## A. Existing capabilities worth reusing

| Capability | Origin | License | Integration / boundary | Maintenance implications |
|---|---|---|---|---|
| GGUF loading, model/context/batch/decode, sampling | llama.cpp | MIT `[L1]` | Keep in native; expose through forgeCORE only | Pin and patch discipline already established |
| Backend registry, device enumeration, graph scheduler | ggml/llama.cpp | MIT | forgeCORE safe wrappers; no direct FFI in RAMforge | Track backend ABI changes |
| CPU/CUDA/ROCm/Vulkan/Metal/SYCL kernels | llama.cpp/ggml | MIT | Native execution only | Do not duplicate kernels |
| mmap/mlock/no-prefetch, KV cache, KQV offload | llama.cpp | MIT | forgeCORE options + RAMforge planning | Native load-mode semantics must be preserved |
| Layer/row/tensor multi-GPU split | llama.cpp | MIT | forgeCORE model options | Multi-GPU validation still required |
| Speculative draft/verify | llama.cpp `common/speculative` | MIT | RAMforge orchestration + stats | Greedy verification semantics must be preserved |
| Memory-fit planner (`--fit`) | llama.cpp `common/fit.cpp` | MIT | Compare with RAMforge planner; do not duplicate native load | It is memory-only, not throughput |
| Paged KV / block accounting concepts | vLLM | Apache-2.0 `[V1]` | Concept only; native KV remains llama.cpp | Avoid adopting the server stack |
| Prefix cache identity / block hashing | vLLM | Apache-2.0 | RAMforge KV policy design | Need exact cache identity |
| Token-budget/chunked-prefill scheduling concepts | vLLM | Apache-2.0 | Future local-server policy | Not needed for single-user decode now |
| Sleep/offload levels | vLLM | Apache-2.0 | Future lifecycle policy | Needs native support for weight offload |
| RadixAttention/prefix tree, HiCache L1/L2/L3 | SGLang | Apache-2.0 `[S1]` | Design reference for KV residency | KV movement must respect native ownership |
| Eviction policies (LRU/LFU/SLRU/TLRU) | SGLang | Apache-2.0 | Policy ideas | Measure hit rate vs complexity |
| Adaptive speculative steps (EMA, hysteresis, per-batch state) | SGLang | Apache-2.0 `[S4]` | RAMforge adaptive K design | Already partially implemented differently |
| Compiled model libraries / TensorIR | MLC LLM | Apache-2.0 `[M1]` | Research reference | Avoid becoming a compiler |
| EXL3/QTIP quantization concepts | ExLlamaV3 / QTIP | MIT / GPL-3.0 `[E1][E9]` | Research/quality reference; **do not copy GPL code** | License review required before any integration |
| 3-tier paged KV (GPU/CPU/disk) | ExLlamaV3 | MIT `[E3]` | Design reference | Native KV tiering not exposed by llama.cpp |
| MoE CPU expert offload with hot/cold swap | ExLlamaV3 | MIT `[E6][E7]` | Design reference | Requires expert-granular native API |
| Hot/warm/cold expert residency, LFRU, pin/repin | Colibrì | Apache-2.0 `[C1]` | Policy design; independent implementation | Expert movement currently blocked |
| Router-lookahead prefetch | Colibrì | Apache-2.0 | Policy design | Needs routing lead time + safe API |
| Quality-gated, persisted tuning | Colibrì | Apache-2.0 | **Strongest reusable process** | Implement independently in RAMforge |
| Analytical decode estimator | Colibrì | Apache-2.0 | Calibration prior | Must recalibrate; constants are machine-specific |
| Benchmark protocol (cache/IO/quality controls) | Colibrì | Apache-2.0 `[C5]` | Adopt methodology | No code dependency |

### Licensing caution

Apache-2.0 and MIT permit reuse with notices, but:
- QTIP's reference repository is **GPL-3.0**; EXL3 is MIT, but any derivative
  kernel/format integration needs a license review. R1 recommends **not copying**
  GPL code.
- vLLM/SGLang/MLC code is Apache-2.0, but integrating their Python stacks would
  add heavy dependencies and cross the runtime boundary. Use concepts.
- No code is copied into RAMforge/forgeCORE by this research.

## B. Existing capabilities worth improving

### B.1 Persistent, cross-run performance intelligence

**Current limitation:** llama.cpp has no persistent per-model/hardware
performance profile; vLLM/SGLang/MLC/ExLlamaV3 have compile/config caches at
best; Colibrì has a scheduling profile for its own engine `[L6][V6][C7]`.

**Evidence:** `common/fit.cpp` fits memory only; vLLM caches TorchInductor
artifacts; SGLang has configs; MLC caches compiled libraries; ExLlamaV3 has no
profile DB. Colibrì is the only persisted measured profile among the six.

**Improvement:** RAMforge profile DB keyed by model/hardware/runtime/workload/
residency identity, storing prefill/decode/TTFT/memory/quality with variance and
confidence, and invalidating on material environment changes.

**Benefit:** plan selection before execution; avoids repeating expensive
calibration; detects regressions.

**Difficulty:** medium. **Validation:** replay stored profiles against fresh
runs; measure prediction error and stale-profile rejection.

### B.2 Throughput-aware placement, not just memory fit

**Current limitation:** llama.cpp `--fit` minimises memory risk; it does not
choose the fastest layer split, thread count, or KV dtype. vLLM/SGLang expose
static knobs; Colibrì tunes scheduling for its engine.

**Evidence:** `common_fit_params` iterates n_gpu_layers/context to fit memory
`[L6]`; `llama-bench` requires explicit values `[L8]`.

**Improvement:** a planner that uses measured compute/bandwidth/transfer costs
and supports objectives: capacity, throughput, latency, power.

**Benefit:** avoids the historical 7B result where more GPU layers helped until
VRAM/KV pressure reversed the gain; avoids heterogeneous splits that are slower
than one device.

**Difficulty:** medium-high. **Validation:** predicted vs measured across
layer/thread/context sweeps.

### B.3 Unified weight/KV/expert residency policy

**Current limitation:** llama.cpp treats weights/KV via native buffers; vLLM/
SGLang manage KV but not general weights; ExLlamaV3 has KV tiers and MoE CPU
offload; Colibrì has expert tiers. No surveyed system exposes a single policy
spanning weights, KV, draft and experts with explicit states.

**Improvement:** one budget/admission model with states
stored/mapped/resident/staged/pinned/evicted/in-transfer/unknown, and policies
per category. RAMforge already has a residency plan; extend it to KV/draft/MoE.

**Benefit:** prevents overcommit and conflicting policies; makes trade-offs
explicit.

**Difficulty:** medium for planning, high for safe movement. **Validation:**
admission tests + real memory/PSS/VRAM under pressure.

### B.4 Safe expert-granular residency

**Current limitation:** llama.cpp's page APIs operate on whole tensors; routing
is known only at execution time. Colibrì/ExLlamaV3 implement expert movement in
their own engines; RAMforge cannot yet.

**Improvement:** smallest native extension: expert-range prefetch/release or a
routing-lookahead hook with strict lifetime/synchronization guarantees. Until
then, keep advisory policy and observation only.

**Benefit:** potential large win for MoE under memory constraints.

**Difficulty:** high; correctness risk. **Validation:** fault injection,
quiescence, output identity, no eviction of live experts.

### B.5 Context/workload-aware planning

**Current limitation:** most runtimes size KV from context and batch but do not
plan TTFT/decode/memory jointly for a requested workload. llama.cpp `--fit`
reduces context if needed; server engines profile memory.

**Improvement:** predict TTFT/prefill/decode and memory for a candidate plan
given prompt/output lengths, context, batch, KV dtype, device placement.

**Benefit:** choose context/KV precision/placement before the first token;
avoid OOM and surprise latency.

**Difficulty:** medium. **Validation:** prediction error across context/prompt
sweeps; confidence intervals.

### B.6 Quality-preserving calibration

**Current limitation:** most projects tune speed without explicit output-drift
and tail-latency gates. Colibrì does this well for its engine `[C7]`.

**Improvement:** adopt the process in RAMforge: candidate scheduling-only
changes, deterministic prompts, token/perplexity gate, TTFT/p99 limits, reverse
confirmation, persisted profile with admission. Note the Colibrì asymmetry: its
GLM replay times a forced continuation rather than comparing a free generation;
RAMforge should compare free greedy output (or a quality metric) for every
candidate.

**Benefit:** prevents silent quality loss; makes tuning trustworthy.

**Difficulty:** low-medium. **Validation:** inject a deliberately lossy change
and confirm rejection.

### B.7 Server-grade features without the server stack

**Current limitation:** llama.cpp server has continuous batching and slots but
less KV sophistication; vLLM/SGLang have advanced KV/scheduling but are heavy.

**Improvement:** selectively add prefix-cache identity/eviction and admission
policy around llama.cpp for local multi-session use; do not build a distributed
server.

**Benefit:** better local multi-session TTFT without a Python/PyTorch stack.

**Difficulty:** medium. **Validation:** repeated-prefix TTFT and memory.

## C. Potentially novel research directions

These are hypotheses. "Not found in surveyed projects" means not found as an
integrated capability in the six systems; it is not a claim of worldwide novelty.

### C.1 Cross-runtime performance intelligence

**Exists:** per-runtime benchmarks (llama.cpp bench, vLLM/SGLang docs, Colibrì
profiles). **Missing:** a common identity and evidence model that can compare
runtimes without conflating workloads. **Why:** RAMforge may choose different
execution backends per workload. **Approach:** canonical identity + evidence
classes + adapter importers. **Demonstration:** ingest measurements from ≥2
runtimes and predict which is faster on a held-out configuration. **Open:**
normalizing measurement boundaries and quality.

### C.2 Transferable calibration with confidence intervals

**Exists:** Colibrì's analytical estimator and per-machine profiles `[C8]`;
roofline models. **Missing:** calibrated uncertainty and transfer across models/
machines. **Why:** predictions should say "0.4–0.6 tok/s", not a false point.
**Approach:** hierarchical/Bayesian calibration over hardware microbenchmarks +
model bytes + measured residuals; conformal intervals. **Demonstration:**
coverage of predicted intervals on held-out models. **Open:** non-stationary
thermal/page-cache effects.

### C.3 Unified residency objective

**Exists:** separate KV caches, weight offload, expert tiers. **Missing:** one
optimizer allocating a global byte budget across weights/KV/experts/draft under
an objective. **Why:** policies currently fight (e.g. draft vs staging vs KV).
**Approach:** cost model + constrained optimization over tiers and states; fail
closed. **Demonstration:** outperform fixed policies on mixed workloads.
**Open:** safe movement and native ownership.

### C.4 Predictive expert movement

**Exists:** Colibrì router-lookahead, ExLlamaV3 dynamic CPU expert placement,
RAMforge read-only routing observation. **Missing:** safe prediction + movement
across RAM/VRAM with lead time. **Why:** cold expert misses dominate MoE decode.
**Approach:** predict next-layer/top-k from current router logits or history;
prefetch only, never evict live. **Demonstration:** hit-rate/throughput gain with
zero output drift and no increased evictions. **Open:** native API and race-free
lifetimes.

### C.5 Compute-aware storage streaming

**Exists:** Colibrì's measured I/O + `PIPE`/`io_uring`; llama.cpp OS paging.
**Missing:** a general policy that chooses request size, queue depth, direct I/O,
prefetch distance from measured device/compute state. **Why:** storage is the
bottleneck on constrained machines. **Approach:** measure random-read curve at
engine slab size; schedule transfers against compute windows. **Demonstration:**
end-to-end gain over OS paging on the same model/device. **Open:** filesystem/
compression/LUKS effects, USB HDD reality.

### C.6 Quality/performance-constrained precision selection

**Exists:** explicit KV quantization, EXL3/QTIP bitrates, GGUF quants.
**Missing:** automatic selection under a quality constraint and measured
speed/memory model. **Why:** users want the fastest plan that preserves quality.
**Approach:** Pareto frontier of (quality, tok/s, memory) per model/hardware;
reject plans below a quality threshold. **Demonstration:** chosen plan meets
quality bound and beats a default plan. **Open:** reliable cheap quality metric.

### C.7 Runtime-aware transformation selection

**Exists:** quantization/conversion pipelines (ExLlamaV3, MLC, llama.cpp
quantize). **Missing:** choosing a representation based on the target runtime/
hardware and workload. **Why:** a format may reduce file size but not runtime
memory bandwidth or compute. **Approach:** transformation cost/benefit model
using measured kernels. **Demonstration:** pick EXL3 vs GGUF vs FP8 for a target
and show predicted vs actual. **Open:** license/toolchain constraints.

### C.8 Thermal/power-aware scheduling

**Exists:** telemetry in RAMforge; Colibrì documents thermal caveats.
**Missing:** planner that treats sustained power/thermal as a constraint.
**Why:** laptop dGPU throttles; short benchmarks mislead. **Approach:** include
power/temperature in profile identity and objective; adapt over long runs.
**Demonstration:** sustained 10-minute throughput and no thermal violation.
**Open:** sensor availability/accuracy.

### C.9 Learning from historical executions

**Exists:** persisted profiles (Colibrì), compile caches. **Missing:** online
updating of predictions from every run with drift detection. **Why:** hardware/
workload changes. **Approach:** append-only evidence store + change-point
detection + invalidation. **Demonstration:** prediction improves over runs and
detects a driver/thermal change. **Open:** privacy/storage growth.

### C.10 Backend numerical quality fingerprint

**Exists:** Colibrì requires quality lines; RAMforge observed CPU/Vulkan id
divergence. **Missing:** systematic per-backend/per-model quality fingerprint in
the profile DB. **Why:** speed claims can hide wrong kernels. **Approach:** fixed
prompts/perplexity/token-identity suite; store with backend identity.
**Demonstration:** flag a divergent backend before benchmarking. **Open:**
acceptable tolerance per task.

### C.11 Heterogeneous pipeline decomposition

**Exists:** llama.cpp layer split (sequential), Colibrì tiers, ExLlama CPU expert
overlap. **Missing:** a scheduler that decides capacity vs throughput vs latency
and potentially overlaps independent work. **Why:** the measured 1.5B Intel+
NVIDIA split was slower than NVIDIA-only; equal split is not optimal.
**Approach:** per-device cost model + dependency-aware schedule; only overlap
independent operations. **Demonstration:** beat best single-device plan on a
mixed workload, or prove it cannot. **Open:** native graph dependencies and
synchronization.

### C.12 Workload-aware speculative gating

**Exists:** adaptive K (RAMforge/SGLang), draft models, acceptance stats.
**Missing:** pre-execution decision whether speculation is worth enabling at all
for a target/draft/device combination. **Why:** RAMforge measured speculation
losing on memory-resident 7B and GPU target/CPU draft. **Approach:** cost model
from draft/target times and acceptance prior; a short probe or profile lookup.
**Demonstration:** avoid a known-negative speculative plan and improve or match
ordinary throughput. **Open:** probe cost and workload drift.
