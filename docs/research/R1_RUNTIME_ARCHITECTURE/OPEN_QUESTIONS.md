# Open Questions and R2 Experiments

Questions are ordered by decision value for RAMforge. Each includes what would
count as an answer; none were executed in R1.

## Q1. Can a common llama.cpp execution core plus architecture adapters match
Colibrì's residency behaviour on a supported MoE family?

**Why it matters:** it decides whether RAMforge follows Colibrì's per-family
engines or a common engine + adapters.

**Experiment:** same model, same machine, same quantization/context, compare:
- llama.cpp with mmap/partial offload and RAMforge residency policy;
- Colibrì engine for that family, cold/warm/pinned.

Measure decode, TTFT, reads, hit rate, peak RAM/VRAM, quality.

**Answer:** adapters within ~10–15% of Colibrì on the same family, or a clear
reason (fused kernel/routing) why not.

**Blocker:** Colibrì model/container compatibility; no model downloads; may not
have a supported family locally.

## Q2. What are the real performance envelopes of the pinned llama.cpp on this
machine?

**Why:** all planning needs measured coefficients, not vendor claims.

**Experiment:** 1.5B/7B/32B, CPU/CUDA/Vulkan, 0/partial/full GPU layers, threads
4/6/8/12, context 128/2K/8K, batch 1/64, 5 runs, cold/warm, quality check.

**Answer:** measured TTFT/decode/memory curves and variance; which configuration
wins for each model/context.

**Blocker:** none for CPU; GPU runtimes depend on the local toolchain.

## Q3. Does KV prefix reuse remain correct and beneficial across multiple
sessions and context lengths?

**Why:** RAMforge has a prefix reuse prototype; server engines use radix trees.

**Experiment:** shared system prompt + divergent user turns; partial prefix;
cache invalidation on model/plan change; long context; measure TTFT and ids.

**Answer:** exact token equality vs fresh prefill, TTFT reduction, memory growth,
safe invalidation.

**Blocker:** multi-session scheduler not implemented; service-level test only.

## Q4. What is the smallest safe native API for expert-granular residency?

**Why:** MoE movement is the largest potential memory/throughput lever.

**Experiment/design:** specify prefetch/release by `(layer, expert)` or byte
range, with:
- quiescence/lifetime contract;
- no eviction of live experts;
- error semantics (`EBUSY`, `ENOTSUP`);
- observability (residency, hit/miss, bytes);
- regression tests with a tiny MoE fixture.

**Answer:** a contract that can be implemented without changing model semantics;
measured gain justifies maintenance.

**Blocker:** current page APIs operate on whole tensors; routing lead time.

## Q5. How accurate can a RAMforge performance predictor be, and with what
confidence?

**Why:** plan selection before execution; avoid false precision.

**Experiment:** collect profiles across models/hardware/context; fit analytical +
residual model; evaluate leave-one-model-out and leave-one-config-out; measure
interval coverage.

**Answer:** median error and 90% interval coverage acceptable for ranking (e.g.
<15% median error, coverage ≥80%).

**Blocker:** enough diverse runs; thermal/page-cache non-stationarity.

## Q6. Which telemetry actually predicts the bottleneck?

**Why:** avoid optimizing the wrong resource.

**Experiment:** correlate iowait, storage latency/throughput, CPU busy, GPU util,
VRAM pressure, page faults with decode/TTFT across configurations.

**Answer:** a small feature set with predictive power; unknown metrics stay
unknown.

**Blocker:** Intel GPU utilization and some power sensors.

## Q7. Does a GPU→CPU→disk KV tier help local inference on 4 GiB VRAM?

**Why:** ExLlamaV3/SGLang implement tiers; llama.cpp does not expose movement.

**Experiment:** long-context repeated prompts; measure prefill recompute vs KV
transfer; transfer cost vs saved compute; quality.

**Answer:** a break-even context/transfer model; only then propose native support.

**Blocker:** no native KV movement API; safety.

## Q8. Can heterogeneous CPU+iGPU+dGPU ever beat the best single device for a
local model?

**Why:** historical 1.5B split was slower than NVIDIA-only.

**Experiment:** model sizes 135M/1.5B/7B, splits 10/25/50/75%, Vulkan; measure
end-to-end, not utilization.

**Answer:** a measured regime (if any) where heterogeneous wins; otherwise keep
it as capacity fallback, not throughput.

**Blocker:** iGPU speed and synchronization; no CUDA+iGPU split.

## Q9. What quality tolerance is acceptable for KV quantization and backend
differences?

**Why:** speed/memory plans must not silently change output.

**Experiment:** f16/q8/q4 KV; CPU/CUDA/Vulkan; token identity, perplexity,
task benchmark; context lengths.

**Answer:** explicit per-use tolerance and default policy; fail closed otherwise.

**Blocker:** task benchmark data; no downloads.

## Q10. When should speculative decoding be disabled before running?

**Why:** RAMforge measured speculation losing on resident 7B and GPU target/CPU
draft.

**Experiment:** grid of target/draft/device/K; derive a gating rule from
draft/target cost and acceptance prior; test on held-out configs.

**Answer:** gate avoids negative cases and preserves positive ones.

**Blocker:** draft availability; probe cost.

## Q11. Is MLC-style ahead-of-time compilation worth adopting for any RAMforge
component?

**Why:** it could improve kernel portability/performance but adds a compiler
dependency.

**Experiment:** compare compiled MLC kernels vs llama.cpp on the same model/
backend, if installable; measure build cost and coverage.

**Answer:** a measured niche (e.g. WebGPU/mobile) or reject.

**Blocker:** TVM build complexity; out of scope for local CUDA/Vulkan.

## Q12. What is the right external-runtime boundary for server workloads?

**Why:** vLLM/SGLang are strong at multi-user serving; RAMforge may orchestrate
them rather than reimplement.

**Experiment:** define an HTTP adapter with identical model/prompt/sampling;
compare to llama.cpp server; record identity/quality.

**Answer:** a clean adapter contract; no Python dependency in the core.

**Blocker:** GPU memory/toolchain; model duplication.

## Q13. How do thermal/power limits change sustained local performance?

**Why:** short benchmarks mislead on laptops.

**Experiment:** 10–30 minute sustained decode, power/temperature sampling, fan
state, throttling; compare first vs last minute.

**Answer:** sustained curve and a planning margin.

**Blocker:** sensor coverage; controlled environment.

## Q14. Is the USB 2.0 HDD tier viable for any model size?

**Why:** architecture must support HDD, but this host's HDDs are USB2.

**Experiment:** authorized read-only/small probe on `sdb1`; measure random
expert-slab reads; estimate decode. No model copy without approval.

**Answer:** a measured break-even model size; likely "not viable for 20 GB
streaming".

**Blocker:** mount/write authorization; USB2 bandwidth.

## Q15. How should RAMforge represent and invalidate cross-runtime evidence?

**Why:** R2 may compare llama.cpp to external runtimes; identity mismatches are
easy.

**Experiment:** define canonical schema; import synthetic records; test stale/
incompatible rejection; compare predictions.

**Answer:** a schema that prevents comparing incompatible runs.

**Blocker:** external runtime measurement access.

## Priority for R2

1. Q2 (performance envelopes) — foundational.
2. Q5/Q6 (predictor/telemetry) — planning intelligence.
3. Q3/Q9 (KV reuse/quality) — user-visible latency and correctness.
4. Q10 (speculation gating) — avoid known regressions.
5. Q8/Q7 (heterogeneous/KV tiers) — differentiators, but only after measurement.
6. Q1/Q4 (adapters/expert API) — highest potential, highest risk.
7. Q11–Q15 — later/conditional.
