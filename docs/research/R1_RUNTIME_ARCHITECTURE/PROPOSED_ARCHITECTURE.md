# Proposed RAMforge Architecture

This is an evidence-based proposal, not an implementation plan for R1. It
preserves the existing boundary:

`RAMforge → forgeCORE → llama.cpp/ggml → hardware`

No component below requires direct llama.cpp/forge-sys FFI in RAMforge.

## 1. Design principles

1. **Execution stays native.** llama.cpp owns model loading, graphs, kernels,
   backend scheduling, KV ownership, sampling and speculative verification.
2. **forgeCORE owns safe access.** Device/model/context/buffer lifetimes,
   capability queries, readback, explicit errors and any justified native hook.
3. **RAMforge owns decisions and evidence.** Hardware/model profiling,
   calibration, prediction, planning, residency policy, tuning, benchmarking.
4. **Fail closed.** An unverified placement is not "applied"; an unknown metric
   is not zero; an unsafe movement is not attempted.
5. **Measure before specializing.** Architecture adapters and policies first;
   native kernels/extensions only for a demonstrated end-to-end bottleneck.
6. **No false universality.** A plan valid for one model/hardware/workload is not
   generalized without matching identity.

## 2. Layered architecture

```text
┌────────────────────────────────────────────────────────────────────┐
│ RAMforge Studio / CLI / service API (later)                        │
├────────────────────────────────────────────────────────────────────┤
│ Benchmark & Evaluation │ Transformation Orchestration │ Lifecycle  │
├────────────────────────────────────────────────────────────────────┤
│ Adaptive Planner │ Residency Manager │ Scheduler Policy            │
│        ▲                 ▲                  ▲                      │
│ Performance Predictor │ Profile Store │ Calibration Engine         │
│        ▲                 ▲                  ▲                      │
│ Model Intelligence │ Hardware Inventory & Telemetry                │
├────────────────────────────────────────────────────────────────────┤
│ forgeCORE: safe model/context/device/buffer/capability/readback    │
├────────────────────────────────────────────────────────────────────┤
│ llama.cpp/ggml: execution, kernels, graph, KV, sampling, spec       │
└────────────────────────────────────────────────────────────────────┘
```

## 3. Components

### 3.1 Hardware Inventory and Telemetry

- **Responsibilities:** stable hardware facts (CPU topology/SIMD, NUMA, RAM,
  GPUs/iGPU, VRAM, PCIe, storage tiers, drivers/backends) and dynamic telemetry
  (utilization, memory pressure, storage I/O, power/thermal).
- **Inputs:** OS interfaces, forgeCORE device/model queries.
- **Outputs:** versioned `HardwareProfile`, `TelemetrySnapshot/Series`, explicit
  provenance/availability/confidence.
- **Dependencies:** forgeCORE device capabilities; no policy.
- **Owner:** RAMforge (inventory/telemetry) + forgeCORE (native facts).
- **Timing:** largely exists; extend with Intel GPU utilization and power/thermal
  where safely available.

### 3.2 Model Intelligence / Architecture Adapters

- **Responsibilities:** GGUF metadata, architecture kind, layer/tensor layout,
  KV-head metadata, MoE expert layout, tokenizer/chat template, compatibility.
- **Adapters:** model-family metadata/routing/KV hints; not full engines.
- **Inputs:** GGUF model, architecture registry.
- **Outputs:** `ModelProfile`, `ModelRequirements`, `ArchitectureAdapter`.
- **Dependencies:** ramforge-core GGUF parsing; forgeCORE model metadata.
- **Owner:** RAMforge.
- **Timing:** exists in part; formalize adapter interface only where families
  differ (MoE, MLA, sliding window, hybrid SSM).

### 3.3 Calibration Engine

- **Responsibilities:** hardware microbenchmarks (CPU/GPU/memory/storage),
  model-specific probes, candidate sweeps, quality gates, run statistics.
- **Inputs:** hardware/model identity, candidate plans, workload.
- **Outputs:** `CalibrationExperiment`, `MeasurementSummary`, evidence records.
- **Dependencies:** execution adapter, benchmark harness, telemetry.
- **Owner:** RAMforge.
- **Timing:** now; add Colibrì-style output-drift and reverse-order confirmation.

### 3.4 Profile Store

- **Responsibilities:** persistent, versioned performance evidence with exact
  identity, raw samples, variance, quality results, provenance and invalidation.
- **Identity dimensions:** model hash/architecture/quantization; hardware
  fingerprint; driver/backend/native contract; device placement; context/batch/
  threads; KV dtype/flash/offload; residency policy; draft/K; workload; storage
  tier where relevant.
- **Outputs:** lookup/predict inputs; stale-record rejection; confidence.
- **Dependencies:** none beyond filesystem/serde.
- **Owner:** RAMforge.
- **Timing:** extend existing `PerformanceProfileStore`; do not create a second
  store.

### 3.5 Performance Predictor

- **Responsibilities:** predict TTFT, prefill, decode, memory, and confidence for
  a candidate plan before execution; learn residuals from the profile store.
- **Model:** start analytical (bytes / measured bandwidth + fixed overhead),
  with per-hardware/model residual correction and intervals; avoid an opaque
  model until data supports it.
- **Inputs:** hardware/model/workload/plan; measured evidence.
- **Outputs:** `Prediction { point, interval, assumptions, confidence }`.
- **Owner:** RAMforge.
- **Timing:** research/prototype now; do not gate execution on uncalibrated
  predictions.

### 3.6 Adaptive Planner

- **Responsibilities:** enumerate candidates across CPU/GPU/hybrid/multi-device,
  layer placement, threads, context/batch, KV dtype, residency, speculation;
  rank by objective; admission; explain; require confirmation; apply; verify.
- **Objectives:** capacity, throughput, latency, balanced, power (future).
- **Inputs:** profiles, predictor, residency manager, compatibility, budgets.
- **Outputs:** `AdaptivePlan` with plan/field states and evidence.
- **Dependencies:** forgeCORE capability/readback.
- **Owner:** RAMforge.
- **Timing:** exists; improve candidate generation/ranking and predictor input.

### 3.7 Residency Manager

- **Responsibilities:** plan weights/KV/draft/experts across storage/RAM/VRAM;
  states stored/mapped/resident/staged/pinned/in-transfer/evicted/unknown;
  admission/headroom; prefetch/eviction policy; backpressure.
- **Constraint:** never move/evict data that native execution may reference;
  native ownership wins.
- **Inputs:** model requirements, budgets, telemetry, native residency facts.
- **Outputs:** `ResidencyPlan`, staging/prefetch requests, release eligibility.
- **Owner:** RAMforge policy; forgeCORE/native movement.
- **Timing:** planning exists; expert movement is blocked pending a native API.

### 3.8 Scheduler Policy

- **Responsibilities:** choose threads, devices, split mode/ratios, layer counts,
  speculative K, prefetch depth, admission; react to observed pressure.
- **Inputs:** predictor, telemetry, plan, calibration.
- **Outputs:** execution configuration and policy decisions.
- **Owner:** RAMforge.
- **Timing:** partial; add measured multi-device weights and workload-aware
  speculation gating.

### 3.9 Execution Adapter

- **Responsibilities:** translate a validated plan into forgeCORE calls; load,
  create context, benchmark/generate, read back, unload; enforce confirmation and
  stale-plan rejection.
- **Owner:** RAMforge adapter over forgeCORE.
- **Timing:** exists; keep single execution boundary.

### 3.10 Benchmark and Evaluation

- **Responsibilities:** controlled methodology, identity, quality gates,
  statistics, artifacts, comparison across runtimes (R2).
- **Owner:** RAMforge.
- **Timing:** extend existing benchmark harness; add external-runtime importers
  later.

### 3.11 Transformation Orchestration

- **Responsibilities:** select/coordinate quantization, conversion, pruning
  experiments; record representation and quality; do not run an unapproved
  pipeline.
- **Owner:** RAMforge (orchestration); external tools (llama-quantize,
  ExLlamaV3 convert, etc.).
- **Timing:** later; license/toolchain review first.

### 3.12 Studio / API

- **Responsibilities:** user-facing plan explanation, profile visualization,
  benchmark history, model lifecycle.
- **Timing:** later; depends on stable plan/profile APIs.

## 4. Ownership summary

| Responsibility | Owner |
|---|---|
| Model load, graph, kernels, backend scheduling, KV storage, sampling, speculative verification | llama.cpp/ggml |
| Safe FFI, device/model/context/buffer lifetime, capability/readback, native hooks | forgeCORE |
| Hardware/model profiling, calibration, profile DB, prediction, planning, residency/scheduler policy, benchmarking, lifecycle | RAMforge |
| Quantization/conversion tools | External, orchestrated by RAMforge later |
| Multi-tenant serving | Not RAMforge's current role; optional external adapter later |

## 5. Explicit non-goals

- Do not reimplement llama.cpp kernels, graph scheduler, PagedAttention or
  RadixAttention in RAMforge.
- Do not add direct llama.cpp/forge-sys FFI to RAMforge.
- Do not build a Python/PyTorch serving stack inside RAMforge.
- Do not move experts/weights without a safe native API and quiescence.
- Do not claim heterogeneous execution is faster merely because it is possible.

## 6. Staged roadmap

### Stage 1 — Evidence foundation (now)

1. Formalize profile identity and extend the existing store with raw samples,
   variance, quality and provenance.
2. Add Colibrì-style quality/tail gates and reverse-order confirmation to
   calibration.
3. Analytical predictor v1 for memory and decode; validate against stored runs.
4. Keep existing KV prefix reuse and telemetry; add foreign-runtime evidence
   schema (no execution).

### Stage 2 — Planning intelligence

1. Use predictor residuals to rank candidates; add confidence intervals.
2. Context/prompt-aware KV/plan estimates.
3. Measured multi-device weights; compare capacity/throughput/latency objectives.
4. Workload-aware speculative gating (pre-run decision).
5. Hardware/backend quality fingerprint.

### Stage 3 — Residency and MoE

1. Unified weights/KV/draft/expert budget and admission.
2. Expert observation policy (hot/cold classification) with no movement.
3. Specify the smallest native expert-range/prefetch API; implement only if
   measurements justify it.
4. Storage-tier-aware prefetch/backoff using measured I/O curves.

### Stage 4 — Cooperation and transformation

1. Investigate safe transfer/compute overlap with a native interval hook.
2. Transformation selection (GGUF/EXL3/FP8) under quality/performance
   constraints, subject to license review.
3. Thermal/power-aware sustained scheduling.

## 7. Success criteria for the architecture

- A plan can be explained, applied, read back and verified, or rejected.
- Predictions have measured error/coverage, not just point estimates.
- Profiles invalidate on material model/hardware/runtime/workload change.
- Residency policy respects native ownership and fails closed.
- No performance claim lacks identity, quality and run statistics.
- The architecture remains smaller than the systems it orchestrates.
