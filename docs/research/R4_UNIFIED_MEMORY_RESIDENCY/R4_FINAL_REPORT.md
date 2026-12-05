# R4 Final Report — Unified Memory & Residency Intelligence

## 1. Executive summary

R4 adds a unified memory-intelligence layer that:

- represents model memory by tier, component, measurement basis and overlap;
- measures real native model/context/tensor-storage breakdowns through forgeCORE;
- estimates weight/KV/runtime memory analytically;
- validates KV estimates against measured allocation;
- plans CPU/GPU placement with explicit RAM/VRAM/context/objective constraints;
- reports a residency capability matrix and refuses unsupported movement;
- measures raw H2D/D2H transfer primitives with readback verification;
- analyses MoE expert working sets while stating that expert movement is
  unsupported;
- classifies memory pressure;
- persists snapshots, plans, calibration runs, MoE profiles and transfers in the
  existing store;
- exposes `memory` and `moe` CLI workflows.

The central result is not a new allocator. It is an evidence-driven distinction
between measured residency, analytical estimate, advisory plan and unsupported
movement.

## 2. Initial and final repository state

Initial:

| Repository | HEAD | State |
|---|---|---|
| Root `forge` | `1ff9cda` | RAMforge subtree changes intentionally uncommitted |
| RAMforge | `874209713cc5697a8546566960a2409b212a81da` | clean |
| forgeCORE | `a58f8d7` | clean |
| Native | `7fe450e…` | 12 protected modified files, unchanged |

Final hashes and push status are in the delivery response. Only RAMforge was
committed/pushed. Root/forgeCORE/native were not modified.

## 3. Exact commits and push status

- `370cdea` — memory/residency implementation, tests, CLI and handoff;
- this R4 dossier — committed separately;
- final pushed HEAD is reported in the delivery response.

## 4. Research findings

- The runtime exposes enough native data for real model/context memory
  breakdowns, tensor ownership and page residency.
- It does not expose a safe dynamic weight/layer/KV relocation API.
- Page operations are tensor-granular; expert-granular movement is unsafe.
- Raw tensor upload/download through forgeCORE is real and verifiable.
- mmap is not residency and does not prove fast storage streaming.
- CPU repacking creates substantial host memory not separately exposed in
  tensor storage.
- KV accounting is exact for tested Qwen architectures when metadata is present.
- Hybrid CUDA can split KV between host and device.

## 5. llama.cpp/ggml capability audit

Available through forgeCORE wrappers:

- model and context memory breakdown by buffer type/device;
- tensor storage ownership with host/file-backed/layer/byte metadata;
- tensor page sample/release/prefetch;
- device properties and capability flags;
- host buffer / host-pointer support;
- mmap/mlock capability queries.

Not available:

- move a loaded transformer layer between backends;
- relocate KV between host/device after context creation;
- address an expert sub-tensor through the page API;
- prove compute/transfer overlap from an upload call.

## 6. forgeCORE changes

None. R4 used the existing public APIs:
`memory_breakdown`, `tensor_storage`, `Tensor::upload_bytes/to_bytes`,
`BufferType::alloc_buffer`, page residency helpers and device capability
queries. No FFI was added to RAMforge.

## 7. Unified memory architecture

New module `crates/ramforge-runtime/src/memory_intel/`:

- `types.rs` — tiers, components, basis, snapshot, estimate, residency,
  capability, constraints, plan;
- `estimate.rs` — analytical weights/KV/runtime;
- `runtime.rs` — observation and snapshot construction;
- `plan.rs` — capability matrix and placement planner;
- `pressure.rs` — pressure classification;
- `moe.rs` — expert working set;
- `transfer.rs` — real transfer benchmark;
- `registry.rs` — persistent memory domain.

## 8. Memory accounting methodology

- weights from native tensor storage by device/tier;
- model buffers from native breakdown, marked overlapping;
- KV from native context breakdown;
- compute from native context breakdown;
- mapped pages from smaps, marked overlapping;
- process PSS/RSS as overlapping total;
- MoE expert bytes as an estimated overlapping subset;
- unaccounted = process total − non-overlapping components;
- accounted excludes overlap and unaccounted.

## 9. Memory estimation accuracy

Weights and KV matched exactly in tested configurations.

| Configuration | Estimated host | PSS | Error |
|---|---:|---:|---:|
| 1.5B CPU | 2,403,069,696 | 2,010,065,920 | +19.6% |
| 7B CPU | 7,835,674,624 | 7,290,919,936 | +7.5% |
| 1.5B CUDA full | 603,979,776 | 679,136,256 | −11.1% |
| 1.5B CUDA 14L | 1,134,118,144 | 1,421,580,288 | −20.2% |

VRAM was conservatively overestimated (+44% to +51%). KV was exact, including
context doubling and q8_0.

## 10. Residency model

Explicit states: unloaded, loading, host resident, pinned, device resident,
partially resident, mapped, storage-backed, evicting, transferring, unknown,
unsupported. Planned/requested placement is separate from measured residency.

## 11. Actual supported memory movements

Implemented/validated:

- GPU layer placement at model load (requires reload);
- KV offload at context creation;
- page prefetch/release through forgeCORE (existing path);
- host-pinned staging (existing path);
- raw tensor H2D/D2H transfer with verification;
- storage-backed mmap (with caveat).

Not implemented:

- dynamic weight/layer move;
- dynamic KV move;
- expert-granular move.

## 12. CPU/GPU placement results

- CUDA full selected for throughput with R2 evidence (`126.75 tok/s`, confidence
  7,800 bps).
- CUDA full rejected under `--max-vram 1G`; CPU selected.
- CPU-only evidence selected CPU at `33.71 tok/s`.
- No-evidence plans state they are memory/feasibility based and recommend
  calibration.
- Hybrid 14-layer remains a candidate; it is not assumed faster.

## 13. KV-cache results

- Qwen1.5B ctx256 f16: 7,340,032 B estimated and measured.
- ctx512: 14,680,064 B estimated and measured.
- q8_0 ctx256: 3,899,392 B estimated and measured.
- Qwen7B ctx256: 14,680,064 B estimated and measured.
- CUDA full: same KV value.
- CUDA hybrid: KV split 3,407,872 B device + 3,932,160 B host.

## 14. MoE expert analysis

DeepSeek-Coder-V2-Lite structural:

- 64 experts, 6 used;
- 27 layers;
- 9.53 GB routed expert bytes;
- 0.27 GB shared;
- per-expert up to 6,307,840 B;
- active fraction 937 bps;
- advisory only, `executable = false`.

Synthetic routing fixture exercised hot-expert/working-set logic. Real routing
was not run on the 9.7 GB model due resource constraints.

## 15. Storage and out-of-core findings

- mmap and mapped residency are distinct.
- Mapped pages overlap process RSS.
- No storage throughput is assumed.
- No streaming/out-of-core speed claim.
- No destructive disk test or large temporary file.
- A model that exceeds RAM is reported as such; mmap alone is not feasibility.

## 16. Memory-pressure behavior

States: normal/elevated/high/critical/unknown, using host and best executable
device used/available, worst known dimension wins. Missing values remain
unknown. No automatic eviction/context/KV changes.

## 17. Planner and predictor behavior

R2 predictor supplies decode/TTFT when compatible evidence exists. Otherwise the
planner selects by memory feasibility with an explicit no-speed-claim explanation
and calibration recommendation. Constraints reject candidates with reasons.
Plans persist but are not applied.

## 18. CLI examples

```sh
ramforge memory estimate MODEL --context 256
ramforge memory inspect MODEL --context 256 --performance-profile store.json
ramforge memory calibrate MODEL --mode extended --context 256 --max-contexts 2 \
  --performance-profile store.json
ramforge memory plan MODEL --context 256 --objective throughput --max-vram 1G \
  --performance-profile store.json
ramforge memory pressure
ramforge memory transfer-bench --device cuda --bytes 67108864
ramforge memory capabilities
ramforge memory explain PLAN_ID --performance-profile store.json
ramforge moe inspect MOE_MODEL
ramforge moe profile MOE_MODEL --routing-report report.json --capacity 256
```

## 19. Persistence and migration

`PerformanceProfileStore.memory` stores snapshots, plans, calibration runs, MoE
profiles and transfers. Missing domain defaults empty. Older snapshots missing
`phase` load via `serde(default)`. Old R3 stores load. Bounds and atomic save are
preserved. Import/export/prune include memory evidence.

## 20. Test counts and results

Final workspace: **868 passed, 0 failed, 51 ignored**. R3.1 baseline 844 passed.
No existing test removed/weakened.

## 21. Real-world benchmark matrix

| Model | Backend | Operation | Result |
|---|---|---|---|
| Qwen2.5-1.5B | CPU | inspect/calibrate | PSS 2.01 GB; KV exact |
| Qwen2.5-1.5B | CPU | extended 256/512 | KV doubled; 4 snapshots |
| Qwen2.5-7B | CPU | inspect | PSS 7.29 GB; weights exact |
| Qwen2.5-1.5B | CUDA full | inspect | 929 MB VRAM weights; 7.34 MB KV |
| Qwen2.5-1.5B | CUDA 14L | inspect | split weights and KV |
| DeepSeek-V2-Lite | CPU | structural MoE | 64 experts/6 used, advisory |
| CPU | CPU | transfer 64 MiB | 14.84 / 8.22 GB/s |
| CUDA | CUDA0 | transfer 64 MiB | 2.96 / 1.73 GB/s |

## 22. Baseline comparisons

- Estimate vs measured PSS: −20% to +20% depending on placement.
- VRAM estimate is conservative.
- KV estimate is exact in tested cases.
- CPU vs CUDA placement: CUDA full remains fastest with evidence; hybrid is not
  assumed better.
- No claim that a memory plan improves throughput without measured evidence.

## 23. Memory-intelligence overhead

- estimate 0.174 s;
- plan 0.153 s;
- pressure 0.082 s;
- moe inspect 0.164 s;
- inspect requires explicit model load (~1.5 s 1.5B CPU, ~4.1 s 7B CPU);
- extended calibration 2 contexts ~1.7 s.

Planning is cheap relative to model load.

## 24. Quality and correctness evidence

- transfer readback verified;
- KV estimates matched measured allocations;
- weights matched tensor storage;
- no invalid snapshot from failed load;
- memory records separate from performance/quality;
- plans do not apply placement;
- no dynamic movement claim.

## 25. Unsupported operations

Dynamic weight/layer move, dynamic KV move, expert-granular move, exact
fragmentation accounting, guaranteed allocation from estimate, storage streaming
performance guarantee.

## 26. Known limitations

- CPU repack/allocator overhead approximated.
- Compute estimate not exact.
- Hybrid host/VRAM estimate optimistic for host.
- One machine; partial transfer not validated.
- MoE real routing not run.
- No multi-GPU snapshot demo.
- No automatic pressure action.
- No plan application.

## 27. Deferred work

- Apply plan safely at next load with explicit confirmation.
- Complete per-tensor residency and allocator accounting.
- Real MoE routing on a smaller MoE model.
- Multi-GPU and multi-host transfer.
- Storage working-set simulation.
- Automatic bounded pressure actions.
- Cross-machine memory evidence transfer.

## 28. Documentation index

`docs/research/R4_UNIFIED_MEMORY_RESIDENCY/`:

`README`, `ARCHITECTURE`, `CAPABILITY_AUDIT`, `ESTIMATION_AND_KV`,
`RESIDENCY_AND_TRANSFER`, `MOE_STORAGE_PRESSURE`, `PLANNER_AND_PREDICTOR`,
`CLI`, `PERSISTENCE`, `TESTING`, `REAL_RESULTS`, `PERFORMANCE`, `LIMITATIONS`,
this report.
