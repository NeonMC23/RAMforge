# Residency and Transfer

## Residency model

`ResidencyState` separates requested/planned from observed:

- unloaded, loading, host resident, host pinned, device resident, partially
  resident, mapped, storage-backed, evicting, transferring, unknown,
  unsupported.

A plan records desired placement. It never records completed placement. Only
measured snapshots report observed tiers.

## Capability matrix

| Operation | Capability | Restart | Note |
|---|---|---|---|
| GPU layer placement | Supported | yes | selected at model load |
| Multi-device layer split | Restricted | yes | backend/model dependent |
| KV offload | Supported | yes | context creation |
| Page prefetch | Supported | no | forgeCORE page API |
| Page release | Supported | no | clean file-backed pages |
| Host-pinned staging | Supported | no | host staging/pool |
| Tensor transfer benchmark | Supported | no | upload/download/readback |
| Storage-backed mmap | Supported | yes | pages not guaranteed resident |
| Dynamic weight move | Unsupported | yes | no relocation API |
| Dynamic KV move | Unsupported | yes | no relocation API |
| Expert-granular move | Unsupported | no | tensor-granular page API |

The CLI `memory capabilities` prints this matrix. `memory plan` includes all
unsupported operations so a user cannot mistake a plan for movement.

## Real transfer measurements

Measured through forgeCORE `Tensor::upload_bytes` / `to_bytes`, verified by
readback, with backend synchronization:

| Device | Bytes | Iterations | H2D median | H2D bandwidth | D2H median | D2H bandwidth |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 64 MiB | 5 | 4,521,518 ns | 14.84 GB/s | 8,162,865 ns | 8.22 GB/s |
| CUDA0 | 64 MiB | 5 | 22,676,569 ns | 2.96 GB/s | 38,871,394 ns | 1.73 GB/s |

These are raw transfer primitives, not model-weight movement and not proof of
compute/transfer overlap. Device state and other activity were not controlled.

## Transfer failure handling

- allocation failure returns an error;
- upload/download failure returns an error;
- readback mismatch sets `verified = false`;
- no performance record is created from a failed transfer;
- a failed transfer is not a residency success.

## Placement planning

Candidates include CPU, requested GPU layers, half placement and full layer
count. Each candidate has an analytical estimate, optional R2 decode/TTFT
prediction, feasibility and rejection reasons.

Constraints:

- max host RAM;
- max VRAM;
- max context;
- minimum headroom metadata;
- objective: throughput, TTFT, memory, context, balanced, constrained.

The planner selects by objective only when a score exists. If no measured
performance evidence exists, throughput selection falls back to a
feasibility/memory explanation and explicitly recommends calibration. It does
not claim a measured speed improvement.

Observed plans:

- CPU-only: selected CPU when only CPU was available;
- CUDA full: selected `gpu-29l` for throughput with measured R2 evidence;
- CUDA with `--max-vram 1G`: rejected `gpu-29l` (1.403 GB estimate) and selected
  CPU;
- No performance evidence: selected by memory feasibility, `confidence` from
  estimate, and a calibration recommendation.

## Non-application

`memory plan` persists an advisory plan and prints it. It does not change the
runtime plan. `memory explain` reads a persisted plan. Dynamic application is
not implemented because the substrate does not support safe relocation while a
model is loaded.
