# R4 — Unified Memory & Residency Intelligence

## Mission

R4 gives RAMforge a coherent memory-intelligence layer: model memory is
represented by components and tiers, measured where the runtime exposes it,
estimated where it does not, planned with explicit constraints, and never
confused with completed physical movement.

## What is implemented

- Unified memory tiers/components with measurement provenance and overlap flags.
- Analytical weight/KV/runtime estimates with explicit assumptions.
- Real runtime snapshots from forgeCORE model/context breakdowns and tensor
  storage ownership.
- Model-load and steady-state snapshots.
- KV estimate validation against measured allocation.
- Residency capability matrix with supported, restricted and unsupported
  operations.
- Explainable memory/residency plans with RAM/VRAM/context constraints.
- Real H2D/D2H transfer measurements through forgeCORE tensors.
- MoE structural and routing working-set analysis, explicitly advisory.
- Memory-pressure classification.
- Persistent memory snapshots, plans, calibration runs, MoE profiles and
  transfer measurements in the existing store.
- CLI commands under `memory` and `moe`.

## What is not claimed

- Dynamic weight movement is unsupported at the pinned revision.
- Dynamic KV relocation is unsupported.
- Expert-granular movement is unsupported; native page operations are
  tensor-granular and routing is observed after top-k.
- A memory-mapped file is not fully resident.
- An estimate is not a measurement.
- A plan is not applied placement.
- CPU repack and allocator overhead are only approximated.
- Storage-backed execution is not claimed to be fast.

## Navigation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Audit, unified memory model, accounting |
| [CAPABILITY_AUDIT.md](CAPABILITY_AUDIT.md) | llama.cpp/ggml, forgeCORE, transfer and movement boundaries |
| [ESTIMATION_AND_KV.md](ESTIMATION_AND_KV.md) | Weight/KV estimates and measured accuracy |
| [RESIDENCY_AND_TRANSFER.md](RESIDENCY_AND_TRANSFER.md) | Residency states, planner, real transfer primitives |
| [MOE_STORAGE_PRESSURE.md](MOE_STORAGE_PRESSURE.md) | MoE working sets, storage limits, pressure policy |
| [PLANNER_AND_PREDICTOR.md](PLANNER_AND_PREDICTOR.md) | Objectives, constraints, R2 integration |
| [CLI.md](CLI.md) | Commands and examples |
| [PERSISTENCE.md](PERSISTENCE.md) | Store schema, migration, bounds |
| [TESTING.md](TESTING.md) | Test strategy and counts |
| [REAL_RESULTS.md](REAL_RESULTS.md) | Actual models, snapshots and comparisons |
| [PERFORMANCE.md](PERFORMANCE.md) | Measured overhead |
| [LIMITATIONS.md](LIMITATIONS.md) | Unsupported and deferred work |
| [R4_FINAL_REPORT.md](R4_FINAL_REPORT.md) | Completion report |

## Quick examples

```sh
# Analytical only; no model load
ramforge memory estimate MODEL.gguf --context 256

# Measured load + steady-state snapshot; explicit model load
ramforge memory inspect MODEL.gguf --context 256 --performance-profile profiles.json

# Context sweep; persists load/steady snapshots
ramforge memory calibrate MODEL.gguf --mode extended --max-contexts 2 \
  --context 256 --performance-profile profiles.json

# Explainable placement plan; no model load and no application
ramforge memory plan MODEL.gguf --context 256 --objective throughput \
  --max-vram 1G --performance-profile profiles.json

# Real transfer primitive measurement
ramforge memory transfer-bench --device cuda --bytes 67108864

# MoE layout / working-set analysis
ramforge moe inspect moe-model.gguf
ramforge moe profile moe-model.gguf --routing-report report.json --capacity 256
```

Every output distinguishes measured, allocated, mapped, inferred and estimated
values.
