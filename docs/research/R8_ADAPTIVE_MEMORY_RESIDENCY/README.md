# R8 — Adaptive Memory and Residency Scheduling

R8 adds a unified, capability-aware residency model, an explainable planner, a
bounded transition ledger, pressure-aware eviction eligibility and real
forge-staging transfer measurements.

## Implemented

- Unified resource model: weights, layers, tensors, KV sequences, prefix state,
  experts, scratch, staging and I/O buffers.
- Explicit memory tiers: VRAM, host RAM, pinned host, page cache and storage.
- Capability contracts distinguishing static placement, creation-time KV
  placement, page release, staging transfers, and unsupported dynamic movement.
- Residency planner with objectives:
  `min-latency`, `max-throughput`, `min-memory`, `min-transfer`,
  `max-feasibility`, `balanced`.
- Eviction only for inactive, unpinned, reconstructable scratch/staging/prefix
  resources under pressure. Layers, weights, KV and experts are never presented
  as dynamically movable.
- Static layer-placement planning for the requested offloaded layers.
- Transition ledger with begin, complete, fail and cancel states.
- MoE residency advice using existing structural/routing evidence; explicitly
  non-executable because the pin has no expert load/unload API.
- Real pinned and pageable host↔device transfer benchmarking through
  forge-staging.
- Persistence in `runtime.residency_runs`.

## Capability facts at the pin

Supported/conditional:

- initial layer placement at model load;
- KV placement at context creation;
- advisory page release;
- pinned/pageable staging;
- host-to-device and device-to-host transfers;
- prefix state serialization/import (conditional, not a retention policy).

Unsupported:

- dynamic weight/layer movement;
- dynamic KV movement;
- expert load/unload.

These are encoded in `CapabilityMatrix::pinned()` and surfaced by
`ramforge residency capabilities`.

## Measured transfer result

NVIDIA RTX 3050 Laptop, 64 MiB, 3 iterations, host↔device both directions:

| Host memory | Effective bandwidth | Verified |
|---|---:|---|
| pinned | 12.77 GB/s | yes |
| pageable | 9.85 GB/s | yes |

The test writes a deterministic pattern, transfers H2D, transfers D2H, waits for
each operation, reads the destination back and verifies byte equality. The
transition ledger records the successful staging transition.

## Residency plan

Qwen2.5-1.5B, 8 GiB host, 2 GiB VRAM, 10 offloaded layers:

- 10 layer resources selected for static load-time VRAM placement;
- persistent weights and active KV kept on host;
- each decision records its reason, confidence, transfer bytes and estimate;
- no runtime migration is claimed.

## MoE advice

DeepSeek-Coder-V2-Lite metadata: 64 experts, 6 used per token. The advice reports
capacity slots and existing hit-rate evidence, but `executable=false` with the
blocker “dynamic expert movement is unsupported by the pinned native API”.

## Raw evidence

`results/transfer_pinned_64mib.json`,
`results/transfer_pageable_64mib.json`,
`results/residency_plan_layers.json`,
`results/moe_residency_advice.json`.

## Limitations

- No dynamic weight, layer, KV or expert migration.
- Prefix serialization/import exists, but no persistent retention policy or
  eviction/restore manager is claimed.
- Transfer benchmarking is a primitive measurement, not end-to-end inference
  throughput.
- Residency planning is analytical; native context/model observations remain
  authoritative.
- Page release remains advisory; RSS reduction is not proven.
- Pressure eviction applies only to resources with a safe reconstructable
  lifecycle.

## CLI

```bash
ramforge residency capabilities --json
ramforge residency plan MODEL --ram 8GiB --vram 2GiB --gpu-layers 10   --context 512 --objective balanced --json
ramforge residency moe MODEL --capacity-slots 16 --json
ramforge residency transfer --bytes 64MiB --iterations 3   --memory pinned --direction both --json
```

`residency transfer` requires the CUDA staging engine. CPU-only systems return a
typed unsupported error. Use `--performance-profile` to persist the measured
record.
