# Architecture

## Audit result

R5 builds on:

- `RuntimePlan::resolve_with_context` for concrete execution settings;
- `InferenceService` / `run_benchmark` for real load, context and generation;
- R2 `Predictor` and `PerformanceRecord`;
- R3.1 scenario/quality evaluation;
- R4 memory estimates, capabilities and snapshots;
- the existing `PerformanceProfileStore`.

R5 does not introduce a second runtime or direct native access.

## New module

`crates/ramforge-runtime/src/execution_intel/`:

- `config.rs` — executable configuration and field capability;
- `preflight.rs` — constraint checks;
- `lifecycle.rs` — compiled plans, authorization, session states;
- `reconcile.rs` — requested/effective comparison;
- `observe.rs` — measurement, prediction comparison, promotion;
- `registry.rs` — persistent plans and sessions.

Extended:

- `benchmark_runner.rs` — retains a native `RuntimeMemoryObservation` before
  unload; benchmark schema 23;
- `inference_service.rs` — exposes `memory_observation()`;
- `profiling.rs` — `execution: ExecutionRegistry`;
- CLI — `execution` command tree.

## Flow

```text
Model + hardware + requirements
          │
          ▼
RuntimePlan candidates (CPU/GPU/hybrid)
          │
          ▼
ExecutableConfiguration + MemoryEstimate + R2 predictions + quality
          │
          ▼
Compiled execution plan (persisted)
          │
          ▼
Preflight (RAM/VRAM/context/pressure/quality)
          │
          ▼
Authorization (confirm/policy)
          │
          ▼
RuntimePlan → run_benchmark → real load/context/generation
          │
          ▼
Reconciliation + observation + prediction comparison + quality
          │
          ▼
Promotion decision → PerformanceRecord or rejected session
```

## Boundaries preserved

- No direct llama.cpp/forge-sys FFI in RAMforge.
- No dynamic weight/KV/expert movement.
- Plans are advisory until explicitly applied.
- Unobservable settings remain unverified.
- Estimates are not allocations.
- `run_benchmark` measurement is bounded; quality checks are opt-in.

## Lifecycle persistence

Compiled plans and execution sessions persist in
`PerformanceProfileStore.execution`. Sessions preserve transitions,
authorization, preflight, observation, reconciliation, comparisons, quality and
promotion outcome.
