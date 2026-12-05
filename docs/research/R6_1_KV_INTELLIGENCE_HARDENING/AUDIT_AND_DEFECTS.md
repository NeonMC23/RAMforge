# R6 Audit and Defect Register

This register records defects found by inspecting the R6 implementation,
reproducing its measurements and checking the pinned native source. Each entry
states whether it was corrected and what evidence supports the correction.

## Correctness defects corrected

| # | Severity | Defect | Correction | Evidence |
|---:|---|---|---|---|
| 1 | high | BF16 was treated as reference-class (`!is_quantized`), so it bypassed the quality gate. | Added `KvCacheType::is_reduced_precision`; BF16 now requires measured evidence. | Four-prompt CPU suite: BF16 regression detected, 2/8 exact, 6,328 bps. |
| 2 | high | Quality evidence matched only model, hardware, format, context and a coarse CPU/non-CPU class. A GPU device or different batch/flash/generation settings could reuse evidence incorrectly. | Version-2 evidence adds exact backend, device, K/V sides, sequences, sequence mode, batch, ubatch, flash and generation budget. Old evidence never authorizes. | Registry/query tests; apply rejects R6 v1 evidence. |
| 3 | high | Multi-prompt `evaluate_quality` treated all prompts as one determinism group. Different prompts made the run look non-deterministic, producing `insufficient_evidence`. | Added `evaluate_quality_groups` with per-prompt determinism and mixed exact/similar aggregation. | Unit tests; multi-prompt BF16/Q8 runs now report regression/quality, not false insufficiency. |
| 4 | high | Unified KV storage existed in forgeCORE but was not exposed or modelled by RAMforge. The R6 padding formula assumed split storage. | Added `kv_unified` through `ContextConfig`, `ForgeCoreContextOptions`, `RuntimePlan`, `ExecutableConfiguration` and CLI. Added unified allocation model. | Split and unified native allocations matched exactly across sequence counts. |
| 5 | high | R4/R6 memory estimate charged all KV to VRAM whenever KQV offload was enabled, even for hybrid layer splits. | KV is split by `gpu_layers / total_layers` when KQV offload is on. | CUDA 10/99-layer allocation shows a real host/device KV split. |
| 6 | medium | `model_requirements::apply_kv_cache_types` required `head_count_kv`; MHA models that omit it could not be sized. | Missing KV-head metadata falls back to query-head count (native MHA convention). | Unit test; LFM3 metadata now sizes analytically even though the native pin does not support `lfm3` execution. |
| 7 | medium | `allocated_context_tokens` could overflow on extreme context values. | Replaced arithmetic with checked implementation returning errors; added saturation shim only for the legacy helper. | Extreme-value tests. |
| 8 | medium | KV architecture accepted zero layers, zero KV heads and zero head dimensions. | `from_model` now rejects invalid dimensions; `estimate` rejects zero inputs. | Unit tests. |
| 9 | medium | Format registry claimed all quantized KV requires flash attention. Native only requires it for quantized V. | Added side-aware `format_supported_for_side` and split K/V flash fields. | Native source; `q8_0/f16` and `q4_0/f16` with flash off allocate and run. |
| 10 | medium | `QualityValidated` was accepted even when the measurement did not explicitly allow similarity. | Gate accepts it only when `allow_similar` is recorded true. | Registry tests; `kv quality` default exits non-zero for similarity-only evidence. |
| 11 | medium | A single short prompt could authorize a format. | Admission requires at least two distinct prompts and a complete scope. | `MIN_KV_QUALITY_PROMPTS`; gate tests. |
| 12 | medium | Prefix-reuse evidence lacked KV format, flash, batch, sequence mode and compatibility fields. | Extended `KvReuseObservation` and added `is_compatible_with`. | Reuse measurements and tests. |
| 13 | medium | No scenario-specific correctness evidence. | Added expected-substring fields and `--expect`; retrieval results are recorded separately from lexical status. | Retrieval suite: Q8/BF16 2/2 expected, Q4 0/2. |
| 14 | medium | Multi-sequence execution was neither exposed nor validated. | Added explicit-sequence decode, batched multi-sequence decode, `InferenceService::sequence_probe`, `sequence_generation_probe` and CLI. | Batched/sequential/reverse-order agreement on CPU and CUDA. |
| 15 | low | `kv inspect` failed hard on metadata-poor GGUF files. | Returns `supported:false` JSON with the missing-metadata reason. | Whisper, phonon and Idol inspection. |
| 16 | low | Context budget was KV-only and had no objective/ranking model. | Default budget is full weights+KV+compute+overhead; added `--kv-only`, `--objective`, `--min-context`. | Budget JSON includes host/VRAM requirements and recommendation. |
| 17 | low | Allocation evidence did not record host/device placement or buffer breakdown. | Added host/device bytes, buffers, batch/ubatch, offload and flash to observations. | CUDA hybrid allocation records. |
| 18 | low | R6 docs generalized single-prompt quality results. | Added R6 correction notices and new R6.1 tables. | Documentation review. |

## Defects found but intentionally not fixed

| # | Defect | Why not fixed | Current behavior |
|---:|---|---|---|
| A | `kv quality` reloads the model for every prompt and format. | A service-based multi-prompt runner would be a larger execution-path change; bounded prompts remain usable. | Each prompt is measured with a fresh model load; correctness is unaffected, latency is higher. |
| B | Sliding-window/hybrid cache overhead is not explicitly modelled. | No locally loadable supported SWA model was found (`lfm3` is not supported by the pin). | Native allocation observation remains authoritative; formula may under-count SWA state. |
| C | DeepSeek-V4 unified special case is not separately modelled. | No DeepSeek-V4 model is local; forgeCORE documents the exception. | Unified model would need DSV4-specific validation before use. |
| D | Mixed K/V support is not exposed by `kv budget`. | Budget currently plans symmetric pairs; quality/allocation/plan support mixed pairs. | Use `execution plan --kv-types k/v` for mixed selection. |
| E | Multi-sequence generation does not perform per-sequence EOS stopping. | The diagnostic probe is bounded and greedy; production generation remains single-sequence. | Probe stops at `max_tokens`; no claim of production scheduler. |
| F | Persistent cross-session prefix reuse is not implemented. | No safe native persistence/restore policy was validated for general workloads. | Prefix reuse is in-session and advisory; evidence explicitly says so. |
| G | Vulkan was not exercised. | Campaign time and machine safety; CUDA/CPU gave sufficient backend contrast. | No Vulkan claims. |

## Native-source facts used in the audit

- `n_ctx` is padded to 256 tokens.
- Non-unified KV divides padded context by `n_seq_max` and pads each stream.
- Unified KV uses the full padded context as one cell budget.
- Quantized V requires flash attention; quantized K does not.
- MLA/DeepSeek4 require matching K and V types.
- KV layers are placed on the layer device when KQV offload is enabled.
- `state_size` is a serialization size, not residency.

See [ARCHITECTURE_AND_SEQUENCES.md](ARCHITECTURE_AND_SEQUENCES.md) and
[ALLOCATION_VALIDATION.md](ALLOCATION_VALIDATION.md).
