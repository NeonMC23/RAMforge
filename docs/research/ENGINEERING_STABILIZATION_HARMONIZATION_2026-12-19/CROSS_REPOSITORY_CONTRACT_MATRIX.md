# Cross-Repository Contract Matrix

> **Current cross-repository reconciliation update (2026-12-19):** this matrix recorded the provider snapshot observed during the RAMforge stabilization campaign (RAMforge `061bdf6`, provider public `6bf5e93` docs-only above pin `55166f9`; native 13-patch/29-file pinned tree). The later forgeCORE public `main` `635cc40` includes stabilization implementation fixes and native patch `0014` (14-patch/29-file series) that are not in RAMforge's pin; the separate [cross-repository async readiness reconciliation](../CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19/CONTRACT_RECONCILIATION.md) provides the current reconciled contract matrix, snapshot analysis, and unresolved-issue register. Historical contract conclusions remain dated to this campaign; current cross-repo status uses the reconciliation report.

**Campaign:** ENGINEERING-STABILIZATION-HARMONIZATION (2026-12-19)  
**Repository owning edits:** `NeonMC23/RAMforge` only  
**Manual validation:** **NOT TESTED**

## 1. Repository / ownership matrix

| Repository | Observed revision | Role in this campaign | Write access used | Contract/coordination status |
|---|---|---|---|---|
| `NeonMC23/RAMforge` (this repo) | Baseline `main` `1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e`; remediation commits `952d0c0`, `e13b096`, `60c0ee3`, `d0cd20d`, `bf7a4b7`, `ada97e4`, `6a0e907` | Read-only audit, then justified P0/P1 remediation and docs/tooling harmonization | Yes (RAMforge only) | Issue #13 (tracking); Project item `PVTI_lAHOBCifs84BwXpczhTBUQI`; linked to shared parent |
| `NeonMC23/forgeCORE` | Dependency pin `55166f98327187c45be245c7b734e90555ab2192`; public `main` observed at `6bf5e93b27394ea4f60f768d0d7c76c2fbef04fa` (advanced only in docs/evidence above the pinned contract code) | Read-only contract source; pinned safe `forge-core` API consumed via Cargo Git dependency; read-only audit of contract behavior | No | Pin unchanged; coordination issue #5, comment `#issuecomment-7868701666`; no forgeCORE defect claimed as needing a source change |
| `llama.cpp/ggml` native substrate | Upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 forgeCORE patches / 29 changed files; CUDA artifact reference SHA-256 `3e7319f0c166835d5d303b1d031ef199c14d1f58ced470caf27b7f1517c74071` | Read-only pinned native build used for compile/tests; verification script aligned to current manifest | No | `scripts/verify-native-r124.sh` passes (CPU-only and full CUDA-symbol verification) |
| `NeonMC23/forge` (root Forge) | Not modified/read in this continuation | Cross-repository scope reference only | No | Shared parent Project item `PVTI_lAHOBCifs84BwXpczhTBTvA` owns campaign; no duplicate parent created |
| `NeonMC23/RAMforge-Studio` | Not modified | Downstream consumer boundary only | No | No Studio API change in this campaign |

## 2. Contract surface and evidence matrix

| Contract surface | Provider/owner | RAMforge consumer path | Pinned contract state | Campaign change / evidence | Readiness notes |
|---|---|---|---|---|---|
| Model loading, device enumeration/selection | forgeCORE (`Model`, `DeviceRegistry`, `ExecutionConfig`, `DeviceInfo`) | `forgecore.rs` adapter, `InferenceService` | Public safe API at `55166f9` | F-014 rejects GPU/CPU selection vs `gpu_layers`/requested device indices mismatch before load; unit test passed | No silent CPU fallback or device metadata mismatch; real GPU model fixture load not rerun this campaign |
| Contexts, batches, decode/logits, KV clear | forgeCORE (`Context`, `Batch`, `Memory`) | `forgecore.rs`, `inference_service.rs` | Public safe API | F-008 invalidates prefix cache across epochs; unit test passed | Existing ignored real-model suites not rerun |
| Streaming/static expert boundary (CPU) | forgeCORE safe facade + RAMforge policy/budget | `expert_boundary.rs`, `dynamic_expert.rs` | Contract versions preserved | F-012 windows rolled back on errors; F-015 binding generation/counters/retention fixed; tiny-fixture hardware tests passed | Real DeepSeek CPU callback test skipped without model env; not claimed |
| Callback-scoped CUDA dynamic expert demand | forgeCORE native callback/observation APIs + RAMforge bridge | `cuda_dynamic_expert.rs` | `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION=1`, fallback contract 1 at pin | F-010/F-011 deferred budget transition, failed drain retention, poison/Drop fail-closed cleanup; fixture callback/service tests 2/2 passed | Deferred-completion failure injection and broader hardware matrix remain open |
| Quiescent external CUDA expert buffers | forgeCORE `GpuExpert*`/`GpuRuntime` APIs + RAMforge manager | `cuda_external_experts.rs` | Public safe API at pin | F-013 overwrite checks native session/resource active state while allowing synchronized persistent bindings; fixture tests 2/2 passed | Dedicated active-lease rejection test not added |
| CUDA paged-KV lifecycle/fork/COW/release | forgeCORE R14/R12.4 APIs (`gpu_paged_kv_*`, `NativeStreamingReleaseCompletion`) + RAMforge managers | `cuda_paged_kv.rs`, `paged_kv.rs`, `gpu_operational.rs`, `inference_service.rs` | R14 ownership contract and R12.4 paged-KV contract at pin | F-019..F-021 COW restore-failure retention, host COW buffer restore, release ordering and non-wedging drain; host unit tests 24/24 passed | Real GPU paged-KV suites not rerun; P2 transaction/observation/cleanup gaps listed in remediation |
| Shared host memory budget | RAMforge `MemoryBudget`/`SharedMemoryBudget` (consumed by weight/expert/KV tiers) | `shared_budget.rs`, `weight_streaming.rs`, `async_streaming.rs`, paged/expert managers | RAMforge-owned | Budget lock recovers poison for cleanup; mismatch cleanup no longer panics or loses charges; unit tests passed | Deferred P2 booking gaps remain |
| Device memory budget | RAMforge `DeviceMemoryBudget` ledger over native handles | `cuda_dynamic_expert.rs`, `cuda_external_experts.rs`, `cuda_paged_kv.rs` | RAMforge-owned | Deferred release finalizes via valid transition; failed drain entries retained; paged release ordering improved | Failed-release explicit state/device-loss and ID saturation P2 remain |
| Supervisor/journal/snapshot durable lifecycle | RAMforge `RuntimeSupervisor`, `DurableJournal`, `JournalLock` | CLI supervisor/reconcile/adaptation paths | RAMforge-owned | Kernel-backed journal lock ownership, lock-first load, torn-tail repair, sequence diagnostics; 34 focused tests passed | Deferred P2s in docs/hook naming/handoff history remain dated |
| Host staging/weight/prefetch runtime | RAMforge `host_staging.rs`, `weight_streaming.rs`, `async_streaming.rs` | `inference_service.rs` staged pipeline and expert cache | RAMforge-owned | Multi-worker errors propagated; buffer ownership/cleanup fixed; pin/cancel/accounting fixes; unit tests passed | Staging hardware failure-injection suites not validated with available fixture; no integrated async SSD→RAM→VRAM scheduler |
| Native build verification | forgeCORE native patch manifest (`patches/native-manifest.json` at pin) + RAMforge script | `scripts/verify-native-r124.sh` | 13 patches / 29 files, upstream `7fe450e...` | Script aligned to current manifest hashes/artifact reference; passes on pinned native tree | Script remains inline check of critical hashes plus modified-file count; forgeCORE manifest remains authority |

## 3. Coordination record

- **RAMforge tracking issue:** `https://github.com/NeonMC23/RAMforge/issues/13` — Project item `PVTI_lAHOBCifs84BwXpczhTBUQI`; baseline/status comments recorded during campaign.
- **forgeCORE coordination issue:** `https://github.com/NeonMC23/forgeCORE/issues/5` — read-only notification of RAMforge audit/remediation scope; no forgeCORE edits or pin changes requested.
- **Shared parent Project item:** `PVTI_lAHOBCifs84BwXpczhTBTvA` (existing campaign parent). The duplicate item previously removed is not recreated.
- **Dependency pin discipline:** no `Cargo.toml`/`Cargo.lock` forgeCORE revision change; contract test `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs` remains at the pinned revision.
- **Read-only boundary:** forgeCORE, RAMforge-Studio, root Forge and llama.cpp/ggml were not modified; models were not downloaded, copied, converted, deleted or relocated.

## 4. Cross-repo open items (not blocking this RAMforge-only campaign)

1. forgeCORE coordination for a future bounded async pipeline contract (host staging ↔ device transfer ↔ cancellation/completion/quiescence) if the next campaign is authorized.
2. forgeCORE review of native failure-completion observability if RAMforge needs an explicit failed-release terminal state beyond the current public completion contract.
3. Any forgeCORE pin advancement requires a separately authorized campaign with verified public revision and Hub coordination; this campaign keeps `55166f98327187c45be245c7b734e90555ab2192`.
4. Manual validation remains **NOT TESTED**.
