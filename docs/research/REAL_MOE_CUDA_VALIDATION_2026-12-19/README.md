# REAL-MOE-CUDA-VALIDATION-2026-12-19 — RAMforge campaign report

**Campaign:** `REAL-MOE-CUDA-VALIDATION-2026-12-19`  
**Repository:** `NeonMC23/RAMforge` only (no forgeCORE/RAMforge-Studio/root-Forge source edits; no model downloads/copies/conversions/relocations)  
**Baseline:** public `main` `3008d85ec8f402fb31f143b96883f3f4bfd00da7`; dependency pin unchanged at public forgeCORE `55166f98327187c45be245c7b734e90555ab2192`  
**Campaign window:** started `2026-12-19T12:12Z` (five-hour time box)  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB VRAM, 15 GiB host RAM, local storage only  
**Manual validation:** **NOT TESTED**

## 1. Outcome

**Success — real non-fixture MoE CUDA execution was achieved on the strongest feasible local candidate without changing the forgeCORE pin or native/API contract.**

The campaign inventoried the existing local model store (14 unique model directories, only two MoE families) and selected **DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M** (`deepseek2`, 9.653 GiB, 27 layers, 64 experts, 6 used, MLA) after coordinating with forgeCORE's independent contract audit (forgeCORE issue #4): forgeCORE's public `GpuExpertBufferDescriptor`/native callback path accepts the DeepSeek routed dtype classes (`Q4_K`, `Q5_0`, `Q8_0` with exact block-row validation), while RAMforge's earlier F32-only policy guard and all-GPU handler assumed only the F32 tiny fixture. The second MoE artifact, **Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M**, is ~74.6 GiB / ~30.3 GiB estimated active weights, uses `qwen4exp` (unsupported by RAMforge's capability registry) and `IQ2_S`/`IQ4_NL` routed dtypes; it was metadata-only and **not loaded or executed**.

Two minimal RAMforge-side changes directly justified by the selected DeepSeek model and actual execution were implemented over the existing public forgeCORE APIs:

1. Validated quantized routed-metadata admission in `cuda_dynamic_expert.rs`: exact ggml row-size arithmetic from public `DType::{block_len,type_size,is_quantized}` and descriptor byte-length checks for the validated set `F32`, `Q4_K`, `Q5_0`, `Q8_0`; all other/unknown dtypes remain rejected before budget/device work and are never reinterpreted as F32. Added unit tests for the strict policy and slice arithmetic.
2. Partial-GPU placement-aware callback handling: `install_on_session` derives loaded model layer placement from the public `ForgeCoreModel`; the handler uploads/binds only GPU-resident MoE layers and returns valid windows without cache/device work for CPU-resident layers, which remain native model-storage fallback. Quantized corruption tests use zeroed quantized blocks (finite output) while preserving the prior F32 upload-mutation test. Existing F32 tiny-fixture, R11.8 CPU and R12.3 quiescent paths are preserved; `CudaDynamicExternalExpertManager` remains unchanged.

On RTX 3050 with `gpu_layers=4` (3 GPU transformer layers: layers 24–26; 24 CPU transformer layers: layers 0–23; output on GPU), the real DeepSeek model executed normally and through the callback bridge:

- **Baseline parity:** dynamic external binding vs normal partial-GPU baseline max absolute logit diff **0.0** for both the 2-token prompt (`[1,2]`) and next token (`[3]`), matching argmax; partial-binding and post-failure recovery decodes also matched `0.0`.
- **Real callback demand:** 52 real callback demand windows across the full-binding prompt+next decode (26 MoE layers ×2 decodes): 46 CPU-layer fallback windows skipped from CUDA binding + **6 GPU-layer external windows** (3 layers ×2 decodes), no failures.
- **External CUDA consumption:** **141 callback resources** uploaded/bound/native-consumed; **296,468,480 upload bytes**; every bound resource had `consume_count > 0`, `placement = external_device`, `direct_pointer_binding_verified = true`; **`native_copied_bytes_total = 0`**.
- **Controlled external-data sensitivity:** zeroing quantized externally uploaded slices on GPU layer 24 produced finite logits changed by **0.8230342864990234** max abs diff from baseline, with 87 external consumptions and copied bytes 0; corruption cleared and recovery parity `0.0`.
- **Fallback counters:** full binding — GPU-layer fallback **0** consumptions / 0 bytes; CPU-layer fallback **414** consumptions / **779,649,024** bytes; tracked tensors 78, total experts 4992; per-tensor `fallback_bytes = fallback_consumptions × slice_bytes` verified. Partial binding (`max_experts_per_tensor=1`) — external consumption increased by 9 while GPU-layer fallback increased by **78** consumptions / **164,003,840** bytes and CPU-layer fallback by 801 / 1,503,608,832 bytes, with parity `0.0`. Subsequent full binding — external consumption increased by 87 while GPU-layer fallback delta was **0** and CPU-layer fallback continued incrementing (801), proving external vs model-storage distinction.
- **Budgets/cleanup:** device bytes reserved=committed=released **296,468,480**; device peak **75,694,080**; host staging reserved=released **296,468,480**, peak **3,063,808**; host cache/budget peak **316,178,432** (`313,114,624` before close → `0` after close); runtime owned/registered/in-flight/leases/bindings all **0** before shutdown; native live/bound/copied **0/0/0**, destroyed resources **141**. Injected post-bind failure, stale binding generation and 1-byte device-budget rejection all rolled back with zero native/device/host-staging residue; post-failure recovery matched baseline `0.0` with 87 real external consumptions.
- **Raw operational measurements (not a performance claim):** baseline prompt 3392 ms / next 527 ms; callback prompt 1531 ms / next 624 ms (baseline ran first and cache/disk warmth changed); cache hits 8, misses 39, bytes requested 296,468,480, bytes loaded/physical read 246,005,760; upload stream wait total 201,615,208 ns; whole multi-phase test 10,676 ms. No throughput/speedup conclusion is drawn.

**Qwen3.8-177B remains rejected metadata-only:** its routed `IQ4_NL`/`IQ2_S` tensors are outside mapped/validated dtype support and its footprint/architecture is infeasible on this host/device; it was never loaded or executed. Details and all earlier inventory/admission evidence are in the linked documents.

## 2. Documents and evidence

| Document | Contents |
|---|---|
| [`MODEL_INVENTORY.md`](MODEL_INVENTORY.md) | Sanitized inventory of all 14 unique existing local model directories; identifies the two MoE families and dense/audio/vision/TTS alternatives |
| [`COMPATIBILITY_MATRIX.md`](COMPATIBILITY_MATRIX.md) | Compatibility matrix, selected-target rationale, minimal RAMforge changes, forgeCORE coordination, remaining limits and exact conditions for other candidates |
| [`EXECUTION_EVIDENCE.md`](EXECUTION_EVIDENCE.md) | Real DeepSeek partial-offload CUDA test procedure, metrics, fallback arithmetic, corruption/failure/stale/budget cleanup and evidence classification |
| [`BLOCKER_EVIDENCE.md`](BLOCKER_EVIDENCE.md) | Metadata-only admission audit: DeepSeek validated-quantized acceptance, Qwen177 explicit rejection and zero payload/budget state |
| [`results/real_moe_deepseek_cuda_execution.json`](results/real_moe_deepseek_cuda_execution.json) | Sanitized machine-readable real-model RTX 3050 execution evidence |
| [`results/real_moe_metadata_admission_audit.json`](results/real_moe_metadata_admission_audit.json) | Sanitized metadata-only admission audit output |
| [`results/local_model_inventory.json`](results/local_model_inventory.json) | Sanitized machine-readable `ramforge inspect` inventory |
| [`results/VALIDATION_SUMMARY.md`](results/VALIDATION_SUMMARY.md) | Required checks/tests, commands, counts, flake note and evidence-category separation |

## 3. Answers to the required final-report questions

1. **Which local MoE models were found and evaluated?** Two unique non-fixture MoE families: `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` (`deepseek2`) and `Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M` (`qwen4exp`). Synthetic `tiny-qwen2moe` test fixtures are excluded from candidate selection; the full 14-directory local inventory is in `MODEL_INVENTORY.md`.
2. **Which model was selected, and why?** DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M. It is a real local MoE with an existing CPU dynamic-expert baseline, supported by pinned forgeCORE/native execution, and its routed expert dtype classes (`Q4_K`/`Q5_0`/`Q8_0`) are accepted by the public forgeCORE expert descriptor/native path (independently audited by forgeCORE issue #4 and exercised in RAMforge's real test). Full GPU offload cannot fit 4 GiB VRAM, so a bounded partial offload (`gpu_layers=4`, 3 MoE layers on GPU) was validated. Qwen177 was rejected for unsupported `qwen4exp`/`IQ2_S`/`IQ4_NL` compatibility, ~74.6 GiB/~30.3 GiB footprint and the campaign prohibition on forcing the 177B target.
3. **Was a real non-fixture model loaded and executed on CUDA?** **Yes** — DeepSeek-Coder-V2-Lite Q4_K_M loaded and decoded normally on RTX 3050 with partial GPU offload, and executed identically through the callback-scoped dynamic CUDA bridge. Qwen177 was metadata-only and never loaded/executed.
4. **Was callback-scoped external CUDA consumption proven during active decode?** **Yes** — real post-top-k callback windows during active decode uploaded/bound real quantized routed experts on GPU layers 24–26; 141 native external consumptions, all resources reported `external_device` and `consume_count > 0`, with `copied_bytes = 0`; 46 CPU-layer callbacks were correctly left on native model-storage fallback.
5. **What were the actual native consumption and fallback counters?** Full binding: 141 external consumptions / 0 copied bytes; GPU-layer fallback 0; CPU-layer fallback 414 consumptions / 779,649,024 bytes (78 tracked tensors, 4992 expert slots, per-tensor arithmetic exact). Partial binding: +9 external consumptions, +78 GPU fallback consumptions / 164,003,840 bytes, +801 CPU fallback consumptions / 1,503,608,832 bytes. Full-binding recovery: +87 external consumptions, 0 new GPU fallback, +801 CPU fallback. Details in `EXECUTION_EVIDENCE.md` and JSON.
6. **What parity and corruption-sensitivity evidence was obtained?** Normal partial-GPU baseline vs dynamic external binding max abs logit diff **0.0** on prompt and next token (argmax identical); partial-binding parity `0.0`; recovery parity `0.0`; zeroed quantized external slices on layer 24 produced finite logits changed by **0.8230342864990234** with copied bytes 0; post-failure recovery parity `0.0`. Prior R11.8 real CPU DeepSeek regression independently passed with exact parity and corrupt-buffer diff 10.232242.
7. **What were the host/device budget peaks and cleanup results?** Device reserved/committed/released 296,468,480 bytes, peak 75,694,080, outstanding 0; host staging 296,468,480 reserved/released, peak 3,063,808, outstanding 0; host budget peak 316,178,432 (`313,114,624` before close -> 0 after close); native live/bound/copied 0/0/0, destroyed 141; runtime owned/registered/in-flight/leases/bindings 0; injected post-bind failure, stale generation and 1-byte device-budget rejection left zero residue; post-failure recovery succeeded.
8. **What runtime or architecture limitations blocked other candidates?** Qwen177's `qwen4exp` is not in RAMforge's validated execution capability registry and its `IQ4_NL`/`IQ2_S` routed dtypes are unmapped/unsupported by the callback `DType`/matrix validator; its ~74.6 GiB file and ~30.3 GiB active estimate exceed host/device memory and it must not be run. DeepSeek full GPU offload cannot fit 4 GiB VRAM; only partial-layer offload with CPU fallback is validated. Only validated routed dtypes `F32`, `Q4_K`, `Q5_0`, `Q8_0` are admitted; F16/BF16/other quantized types remain unvalidated.
9. **What performance measurements were obtained, under what conditions?** Raw bounded measurements only (baseline prompt 3392 ms / next 527 ms; callback prompt 1531 ms / next 624 ms; upload stream wait 201,615,208 ns; cache hits 8/misses 39, 246,005,760 loaded bytes; total multi-phase test 10,676 ms). Baseline ran before callback on cold/warming storage/page cache; this is not a controlled throughput benchmark and no speedup/performance claim is made.
10. **What remains before larger MoE models can be supported?** Additional public forgeCORE/contract and RAMforge adapter validation for further dtypes/layouts (F16/BF16/other quantized types, and new mappings for IQ2/IQ4 families), hardware/memory strategies for much larger models (full offload/out-of-core/async overlap beyond the validated partial layer placement), `qwen4exp` capability validation if ever in scope, inclusion of shared/dense-expert fallback accounting, in-flight cancellation/device-loss/fault-injection, broader real-model matrix/performance evidence, and separate manual validation. The 177B target remains out of scope and must not be forced.

## 4. Evidence classification

| Category | Result |
|---|---|
| Real non-fixture MoE CUDA callback execution | **Passed** — DeepSeek-Coder-V2-Lite Q4_K_M partial offload on RTX 3050; 52 demand windows (46 CPU fallback + 6 GPU external), 141 native external consumptions, copied bytes 0; parity/corruption/fallback/budgets/cleanup verified |
| Real non-fixture model metadata-only admission | **Passed audit** — DeepSeek validated quantized admission accepted; Qwen177 rejected before budget/device work; no model execution in audit test |
| Real non-fixture CPU dynamic-expert regression (R11.8) | **Passed** 3/3 focused: DeepSeek Q4_K_M CPU exact parity, 52 windows, 1872 native consumptions, copied 0, corrupt diff 10.232242, budget residue 0; tiny fixture + service integration also passed |
| Real fixture CUDA callback demand/fallback (R12.3/F32 tiny) | **Passed** 2/2 focused regression; separate fixture-only scope |
| Real fixture CUDA quiescent-boundary regression (R12.3/F32 tiny) | **Passed** 2/2 focused regression; separate fixture-only scope |
| Workspace checks/tests | `cargo check` and `cargo clippy` exit 0; workspace tests see `results/VALIDATION_SUMMARY.md` (parallel and serial standard-env runs; includes flake note) |
| Native series verification | `verify-applied`/`verify-series` exit 0: 13 patches / 29 files (unchanged) |
| Manual validation | **NOT TESTED** |

## 5. Coordination and limitations

- RAMforge campaign tracking: https://github.com/NeonMC23/RAMforge/issues/12.
- forgeCORE coordination: https://github.com/NeonMC23/forgeCORE/issues/4 — forgeCORE's T+30/T+75 audit identified the native contract's accepted DeepSeek dtype classes and the RAMforge policy/footprint blockers; no native/API change was required and the pin stays `55166f9`.
- Parent Project #6 campaign item: `PVTI_lAHOBCifs84BwXpczhS_9Fs`.
- The real test uses only existing local model artifacts through environment variables; no absolute model paths are recorded in public documentation/Hub records.
- **Non-claims/limitations:** one real model (DeepSeek Q4_K_M) at one bounded partial placement (`gpu_layers=4`, context 64, prompt `[1,2]` + next `[3]`); no full-model GPU offload, no F16/BF16/other quantized CUDA callback, no `qwen4exp` execution, no 177B execution, no async SSD→RAM→VRAM overlap, no in-flight cancellation hardware test, no dense/shared-expert full fallback coverage claim, no hardware fault-injection/device-loss, no performance improvement or 177B/Studio claim. Manual validation remains **NOT TESTED**.
