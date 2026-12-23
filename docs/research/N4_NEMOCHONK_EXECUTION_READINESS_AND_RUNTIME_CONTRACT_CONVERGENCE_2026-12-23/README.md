# N4 — NemoChonk execution readiness and runtime contract convergence

**Date:** 2026-12-23
**Baseline:** RAMforge `89cca1fa334ec365ff063871f8ea850f21a5129b`; adopted forgeCORE `8fe14e3df04bad9f980c8dba09a14942056d211e`; adopted native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + N2.3 manifest `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c` (14 patches / 30 files).
**Scope:** RAMforge-only execution-readiness and runtime-contract convergence for the actual read-only `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` target. CPU-only, zero GPU layers, bounded admission unchanged. **No inference, decode, logits, sampling, generation, completion, tokenization-to-model, CUDA/GPU execution or N3 work occurred. No forgeCORE, llama.cpp/ggml, provider pin, native patch, provider API or target artifact was modified.**
**Result:** NemoChonk now has an explicit staged capability/preflight contract, non-inference execution paths are gated fail-closed, all applicable loaded-model text tokenization routes through the provider-native `tekken-num3` implementation, service unload emits a structured lifecycle/accounting report, three bounded load/context/unload cycles plateaued without mapping residue, the bounded CPU execution contract is explicit, and a separate N3 minimal-inference acceptance specification is ready. **N3 remains NO-GO / explicitly unauthorized.**

**Evidence classes used in this report:**

- **Implemented** — RAMforge source/test code changed and compiled.
- **Tested** — automated tests on synthetic/fixture inputs passed.
- **Hardware-validated** — executed against the actual target artifact on the available CPU host through the bounded path.
- **Partially validated** — only part of the claimed lifecycle/behavior was observed or attribution is indirect.
- **Untested** — not executed.
- **Unsupported** — no validated capability exists at this baseline.
- **Inconclusive** — evidence is insufficient or ambiguous.

## 1. Executive decision report

1. **What can RAMforge now demonstrably do with NemoChonk?**
   - Recognize and validate the target metadata, including strict hybrid state layout validation.
   - Classify model load eligibility, context construction eligibility, provider-native tokenizer availability and inference execution separately; NemoChonk is **yes** for metadata/load/context/tokenizer and **not-yet** for inference/decode.
   - Admit and execute bounded CPU-only native model load, all-tensor host/file-backed residency verification, native context creation with exact state accounting, provider-native `tekken-num3` text tokenization/decoding contract, service unload with structured release reporting, and repeated bounded lifecycle cycles without inference.
   - Reject every current inference/decode/generation entry point fail-closed before decode, including explicit-token service paths, sequence/batched/continuous/speculative/logit-probe service paths, benchmark/optimization execution and CLI inference commands.
2. **Which remaining issues are RAMforge-owned, provider-owned or hardware/resource-limited?**
   - **RAMforge-owned:** N3 authorization gate/scope for first decode; executing and recording N3 evidence if separately authorized; any later update of the inference execution stage after validation; ensuring legacy non-service tokenizer call sites remain gated or migrated when their scope expands.
   - **Provider-owned:** native decode-time buffer growth/delta reporting and any allocator-release/arena-trim contract beyond the existing `Drop`-based native free; provider aggregate `memory_breakdown` remains aggregate (no per-attention/indexer/SSM split); no provider defect blocks N3 evidence collection. Public forgeCORE `main` observed at `a0a826abae9d2b7d087082cbdada5a8239b689ff` (later FC-N23-07 disposition) while RAMforge remains pinned to `8fe14e3`; adoption is separate and not performed here.
   - **Hardware/resource-limited:** 53.38 GB file-backed model on a ~15.39 GiB host; decode will page-fault/touch model weights for compute; decode-time memory delta and first-decode performance are unmeasured; CUDA/GPU execution remains unsupported/untested; one/two-token validation cannot establish production throughput/quality/long-run behavior.
3. **Is the bounded execution contract sufficient for a minimal inference attempt?**
   **Sufficient as a gated contract, not as an authorization.** Static policy/accounting, effective config, provider tokenizer, finite-logit guard, cleanup report and stop conditions are explicit, and the observed process peak (`566,661,120 B`) is well below the admitted anonymous requirement (`864,755,712 B`) with ~284 MiB unused allowance plus 256 MiB policy headroom. Decode adds unmeasured logits-copy/sampler/decode-time allocations (upper expectation ~1 MiB per output at vocab 262,144 plus small sampler/workspace), and the provider does not expose a decode-time delta; N3 must measure it at the first decode and stop on guard breach.
4. **What exact conditions must be satisfied before N3 authorization?**
   - Explicit user authorization of a separate N3 mission, scope and resource budget (N4 itself never authorizes deployment).
   - A RAMforge-owned, narrowly scoped activation decision for N3 evidence (the current service/CLI inference gate remains fail-closed and must not be weakened generally; N3 needs an explicitly authorized crate/test/probe path or scoped capability update).
   - Acceptance of the specification in `N3_MINIMAL_INFERENCE_ACCEPTANCE_SPEC.md` (linked below), including mandatory explicit-token decode, finite-logit checks, token progression, text-prompt/streaming/error checks, determinism policy, cleanup/process checks and external resource guards.
   - Re-verification of artifact SHA-256/sizes/mtimes, adopted provider pin/native manifest, clean worktree and bounded policy defaults at campaign start.
   - No provider-owned blocking defect required; optional provider decode-delta/allocator diagnostics are documented but not assumed.
5. **What is the updated technical readiness and confidence range?**
   **~78% technical readiness (range ~70–84%, medium confidence; not an execution-success probability).** M1/M2/M3/M4 readiness stages are complete; N4 closes capability-stage consistency, loaded-model tokenizer unification, lifecycle diagnostics/cycle evidence, the bounded contract and the N3 acceptance spec. End-to-end inference/decode/logits/generation remains **0% (not attempted/not authorized)**, and production readiness is not claimed.

## 2. Baseline and exact repository/provider/upstream state

- RAMforge before edits: `89cca1fa334ec365ff063871f8ea850f21a5129b`, clean worktree, local/origin/public match; M3-B report at `docs/research/M3B_NEMOCHONK_NATIVE_BRINGUP_AND_READINESS_CONVERGENCE_2026-12-23/README.md`.
- Adopted provider pin unchanged: forgeCORE `8fe14e3df04bad9f980c8dba09a14942056d211e`.
- Adopted native baseline unchanged: `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`) + N2.3 manifest `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c` (14 patches / 30 changed files). `scripts/verify-native-r124.sh` re-verified the native pin, 30 changed files, patch 0014 checksum, source hashes including `src/llama-kv-cache.cpp` `19d87fce...`, CPU libraries present and reference CUDA artifact digest `a4f1e49c...`; exit 0.
- Public forgeCORE `main` observed at `a0a826abae9d2b7d087082cbdada5a8239b689ff` (`docs(evidence): record FC-N23-07 A1/A2 hardening disposition`), ahead of the adopted pin; not adopted or reviewed as part of N4. No provider edit, pin change or provider issue was created.
- Target artifact read-only and unchanged; final verification:
  - Shard 1: `49,524,185,280` B, mtime `2026-12-19 22:54:26.424055346 +0100`, SHA-256 `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d`.
  - Shard 2: `3,858,659,584` B, mtime `2026-12-19 22:47:23.885159254 +0100`, SHA-256 `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4`.
- No leftover `ramforge`/`llama`/probe process remained after the N4 probe or workspace tests.

## 3. Capability and preflight architecture

### 3.1 Existing mechanism and why NemoChonk was inconsistent

The baseline capability system had three overlapping mechanisms:

- `support::ARCHITECTURES` represented architecture recognition with `inspect`, `plan`, `tokenizer`, `legacy_run` and `forgecore_run`; `legacy_run`/`forgecore_run` meant **inference execution** claims.
- `support::capability_assessment` emitted `metadata_recognized`, `architecture_registered`, `generic_planning_supported`, and per-backend `implemented`/`validated`/`model_preflight_available`; it did not expose model load, context construction or tokenizer availability separately.
- `RuntimePlan::resolve_bounded_cpu` built the bounded CPU plan and `InferenceService::load/create_session` performed admission, load, residency verification and context validation. This bounded path did **not** consult the architecture registry, so M3-B could load/context NemoChonk while generic inspection still reported it unregistered/unsupported.
- `ServiceCapabilities::for_plan` unconditionally advertised `streaming=true` and `cooperative_cancellation=true` regardless of inference support, and service decode/generation methods had no architecture inference gate. CLI `generate`/calibration/schedule paths either warned on unregistered architectures or did not check inference capability at all; `run_forgecore_inference` warned "may fail" and proceeded.
- The committed M3-B probe file existed but the `#[cfg(test)] mod nemochonk_probe;` declaration was missing from `inference_service.rs` in the baseline commit; the file was therefore not compiled by the baseline test suite. N4 restored the module declaration so both the M3-B probe and the new N4 probe compile and the ignored tests are discoverable.

### 3.2 Changes implemented

- Added a `nemochonk` entry to `ARCHITECTURES` with explicit stage fields:
  - `inspect=true`, `plan=true`;
  - `metadata_validation=Supported`;
  - `forgecore_model_load=Supported`;
  - `forgecore_context=Supported`;
  - `forgecore_tokenizer=Supported`;
  - `legacy_run=NotYet`;
  - `forgecore_run=NotYet` (inference execution not validated).
- Added `metadata_validation`, `forgecore_model_load`, `forgecore_context`, `forgecore_tokenizer` fields to `ArchitectureCapability`; existing architectures set their established stages (`llama/qwen2/gptneox/deepseek2` supported, inspect-only entries not-yet).
- Added additive `CapabilityStages` to `ModelCapabilityAssessment` with:
  - `architecture_recognition`;
  - per-model `metadata_validation` + `metadata_validation_reasons` (NemoChonk uses strict `HybridStateLayout::from_architecture`; unsupported variants stay registered but are **not** load/context eligible);
  - `forgecore_model_load_eligible`;
  - `forgecore_context_construction_eligible`;
  - `tokenizer_available` + `tokenizer_kind`;
  - `legacy_inference_execution_supported`;
  - `forgecore_inference_execution_supported`.
  Existing assessment fields are preserved for JSON/API compatibility.
- Added `ensure_forgecore_inference_supported(architecture)` (fail-closed for unregistered and not-yet architectures) and `registered_forgecore_inference_reason(architecture)` (CLI helper preserving unknown-architecture legacy warning behavior while rejecting registered unvalidated architectures).
- `InferenceService`:
  - `ServiceCapabilities` now reports `inference_execution_supported`, `inference_execution_reason`, `tokenizer_contract`; `streaming`/`cooperative_cancellation` are false for NemoChonk and notes state that inference/decode/generation entry points are unavailable while load/context/tokenizer/lifecycle stages remain available.
  - Inference/decode entry points call `ensure_inference_execution_supported()` before model/context/token work: `generate`, `generate_from_tokens`, `generate_with_prompt_tokens`, `generate_cuda_paged_kv`, `generate_speculative`, `sequence_probe`, `sequence_generation_probe`, `batched_generate`, `continuous_generate`, `contiguous_logit_probe`, `cuda_paged_kv_logit_probe`, `cuda_paged_kv_begin_sequence`, `cuda_paged_kv_begin_sequence_prompt`, `cuda_paged_kv_decode_sequence`.
  - `bounded_cpu_service_contract()` returns a structured `BoundedCpuServiceContract` with stage status, capacity stage, bounded policy, CPU-only/prefetch/repack/single-sequence plan values, KV/flash settings, tokenizer contract, input-mode constraints, cooperative-cancellation availability and explicit decode-measurement/stop notes.
  - Bounded CPU load now applies the plan's K/V dtype to the stored requirements before admission, and effective-context re-admission re-applies dtype/context accounting before storing effective requirements (fixing a latent stored-requirement drift for F32 plans; M3-B's F32 decision was already correct because admission recomputed on a clone, but service state now matches the decision).
- `benchmark_runner::run_benchmark` rejects architectures without validated inference execution before service creation/load.
- CLI:
  - `support` table prints metadata-validation/load/context/tokenizer/inference columns; `inspect` and `plan` human output print the staged assessment and metadata-validation reasons; JSON `capability_assessment` carries the additive `stages` object.
  - `run_forgecore_inference`, `run_calibration`, `run_schedule_continuous`, `run_optimize_monitor`, `run_schedule_batch`, and `run_optimization` reject registered unvalidated inference architectures before model load/tokenization.
  - `streaming_overlap::run_forward_overlap` (legacy pure-tokenizer overlap diagnostic) now rejects architectures unsupported by the legacy executor before tokenization.
- Provider-owned boundary: forged stage fields are RAMforge policy/validation facts; no new provider API was requested. A provider-side inference-execution registration is not required for RAMforge's own admission gate.

### 3.3 Actual target evidence (metadata-only CLI + N4 bounded probe)

`ramforge inspect <target-shard-1> --json` reported:

- `architecture="nemochonk"`, `execution_supported=false` (legacy scope), `forgecore_execution_supported=false` (inference scope);
- `capability_assessment.metadata_recognized=true`, `architecture_registered=true`;
- `stages`:
  - `architecture_recognition=true`;
  - `metadata_validation=true` with no reasons;
  - `forgecore_model_load_eligible=true`;
  - `forgecore_context_construction_eligible=true`;
  - `tokenizer_available=true`, `tokenizer_kind="provider-native tekken-num3"`;
  - `legacy_inference_execution_supported=false`;
  - `forgecore_inference_execution_supported=false`;
- limitation: "architecture 'nemochonk' is validated for metadata, model load, context construction and tokenizer availability, but inference/decode execution is not validated; load/context success does not imply inference support".

`ramforge support` displayed:

```text
nemochonk  yes yes yes yes yes yes not-yet not-yet provider-native tekken-num3
NemoChonk hybrid attention/SSM/indexer MoE architecture; metadata validation,
bounded CPU native model load, context construction and provider-native
tekken-num3 tokenizer are validated on the target; inference/decode execution
is not validated and remains unsupported
```

The N4 bounded probe also confirmed `contract_before`/cycle contract `capacity_stage = "metadata/load/context/tokenizer-validated; inference-execution-not-validated"` and `inference_execution_supported=false` with the explicit rejection reason listing all stages. No inference API was called to produce this evidence.

## 4. Tokenizer contract unification

### 4.1 Authoritative contract

New module `crates/ramforge-runtime/src/tokenizer_contract.rs` (exported from `ramforge-runtime`) defines:

- `TokenizerContract::new(&ForgeCoreModel)` — opens provider-native tokenizer, validates provider `n_vocab == model.metadata().vocab_size` (when model vocab is nonzero), exposes provider info/special IDs.
- `encode_prompt(text)` — model-configured special-token addition (`add_special=true`), no parsing of special-token spellings (`parse_special=false`), matching the established prompt contract.
- `encode(text, add_special, parse_special)` and `decode(tokens, remove_special, unparse_special)` — explicit provider-native operations for diagnostics/tests.
- `streaming_decoder()` / `ProviderStreamingDecoder::new(&ForgeCoreModel)` — re-decodes the generated token prefix through the provider tokenizer and emits only newly completed suffix; incomplete UTF-8 is held until completed, unfinished trailing UTF-8 emits one replacement marker at finish, and any non-UTF-8 provider error fails closed; prefix mutation is rejected with `TokenizerContractError::EmittedPrefixChanged`.
- `TokenizerContractError` typed variants `Provider`, `VocabularyMismatch`, `EmittedPrefixChanged`.

`InferenceService` now uses this contract for loaded-model prompt encoding, non-streaming output decode and streaming generation decode. Provider tokenizer info is validated/stored at service load when the architecture declares provider tokenizer support; EOS stop ID prefers provider special IDs. Pure-Rust tokenizer remains available for metadata/pre-load fallback and legacy architectures, but loaded target text paths never use it. Service `capabilities()` exposes the tokenizer contract name.

### 4.2 Complete tokenizer call-site inventory

| Call site | Scope | Before | N4 outcome / disposition |
|---|---|---|---|
| `crates/ramforge-runtime/src/inference_service.rs` (`encode_prompt_text`, decode, streaming) | Loaded service text path | Pure-Rust fallback in some paths; M3-B had partial provider routing | **Migrated** to `TokenizerContract` + `ProviderStreamingDecoder`; pure fallback only when no model is loaded (unreachable for ready generation). Provider info stored at load. |
| `crates/ramforge-runtime/src/tokenizer_contract.rs` | Contract layer | New | **Implemented**; authoritative provider-native encode/decode/streaming/error contract. |
| `crates/ramforge-runtime/src/forgecore.rs` | Adapter tokenizer API | Provider wrappers from M3-B | Retained; contract is built on the safe safe-API wrappers; no raw FFI. |
| `crates/ramforge-cli/src/main.rs` `run_forgecore_inference` | ForgeCore inference CLI prompt + streaming text | Pure `Tokenizer::from_gguf`, pure decoder | **Migrated** to provider contract/decoder; gated before model load for unvalidated inference architectures. |
| `crates/ramforge-cli/src/main.rs` `run_speculative_inference` | ForgeCore speculative CLI | Passed pure tokenizer | **Migrated** to provider contract/decoder; only reachable from gated `run_forgecore_inference`. |
| `crates/ramforge-cli/src/main.rs` `run_calibration` | Native lifecycle calibration/generation | Pure tokenizer before model load | **Migrated** to provider contract after model load; gated before model load. |
| `crates/ramforge-cli/src/main.rs` `run_optimization` / `run_profile_optimization` / `run_benchmark` callers | Benchmark/optimization execution | No capability gate; service lacked inference gate | **Gated** at CLI and runtime benchmark/service; no target inference reachable. |
| `crates/ramforge-cli/src/main.rs` `run_schedule_continuous` | Continuous schedule CLI pre-load prompt counts | Pure tokenizer | **Intentionally retained** for legacy/supported architectures; **gated** before tokenizer/model for registered unvalidated architectures such as NemoChonk. |
| `crates/ramforge-cli/src/main.rs` `run_optimize_monitor` | Continuous monitor pre-load prompt counts | Pure tokenizer | Same as above: **gated** for NemoChonk; pure path retained for supported architectures. |
| `crates/ramforge-cli/src/main.rs` `run_schedule_batch` | Batch schedule CLI pre-load prompt counts | Pure tokenizer | Same as above: **gated** for NemoChonk; pure path retained for supported architectures. |
| `crates/ramforge-runtime/src/native_kv_state_bench.rs` | Native KV-state benchmark decode | Pure tokenizer before model load | **Migrated** to provider contract after model load; additionally gated by `ensure_forgecore_inference_supported`. |
| `crates/ramforge-runtime/src/inference.rs` legacy `InferenceEngine` | Legacy managed-memory executor | Pure tokenizer | **Retained**; legacy executor supports only `llama`/`qwen2` and rejects NemoChonk via `LlamaConfig::from_gguf`/`ensure_model_execution_supported` before execution. Generic tokenizer is appropriate for those supported architectures. |
| `crates/ramforge-runtime/src/streaming_overlap.rs` `run_forward_overlap` | Legacy streaming overlap diagnostic | Pure tokenizer before legacy config check | **Gated** with `ensure_model_execution_supported` before tokenization; pure tokenizer retained only for legacy-executable architectures. |
| `crates/ramforge-cli/src/tui/mod.rs` | Legacy TUI runtime prompt count | Pure tokenizer | **Retained**; TUI uses legacy `InferenceEngine`, which rejects NemoChonk. |
| `crates/ramforge-runtime/src/orchestration.rs` test assertion | Legacy orchestration test | Pure tokenizer decode assertion | **Retained** as legacy fixture test; no target path. |
| `crates/ramforge-runtime/tests/forgecore_adapter.rs` | Fixture tokenizer regression + new contract test | Pure round-trip test | Added `TokenizerContract`/streaming equality/out-of-range test on fixture; existing fixture tokenizer test remains for legacy fixture comparison. |
| `crates/ramforge-runtime/tests/speculative_real.rs`, `native_kv_state_real.rs`, `inference_service_real.rs` | Fixture tests for supported models | Pure tokenizer where applicable | **Retained** as fixture tests for llama/pythia supported models; target-specific tokenizer coverage comes from the N4 target probe. |
| `crates/ramforge-runtime/src/inference_service/nemochonk_probe.rs` | Target-gated probes (M3-B + N4) | M3-B probe file unregistered in baseline | **Restored module declaration**; target-gated N4 probe validates contract, streaming equality, special/unparse/default and out-of-range behavior on actual target. |

**Retained pure-Rust rationale:** the pure tokenizer is valid for the legacy `llama`/`qwen2` fixture/generic cases and for pre-load scheduler request sizing on supported architectures; every NemoChonk path either uses the provider-native contract or rejects before tokenization. No broad tokenizer rewrite was performed and existing supported-architecture fixture tests remain intact.

### 4.3 Target-specific tokenizer validation (N4 probe)

`nemochonk_n4_lifecycle_and_tokenizer_probe` (ignored, gated by `FORGE_NEMOCHONK_GGUF`) opened the provider-native tokenizer on the loaded target and asserted:

- `vocab_type=Bpe`, `n_vocab=262,144`, `adds_bos=true`, `adds_eos=false`, BOS `1`, EOS `2`, PAD `11`, NL `1010`;
- for 11 cases — `The capital of France is`, `Hello, world!`, `hello   world\nnext`, `2+2=4; 1234567`, `café naïve — résumé`, `日本語のテスト`, `emoji 😀 test`, `<s>[INST] hi [/INST]`, ` leading space`, `trailing space `, empty string — provider prompt encoding, non-streaming decode and token-by-token streaming decode all matched (`all_streaming_equal=true`), preserving whitespace, trailing space and Unicode;
- service `encode_prompt_text("2+2=4; 1234567 café 😀")` equaled provider `encode_prompt` (`service_matches_provider=true`);
- special token ID 1 decoded with default options to empty (control skipped) and with `unparse_special=true` to `<s>`;
- out-of-range decode returned typed error `token id 4294967295 out of range (vocab size 262144)`.

**Evidence class:** provider tokenizer operation **Hardware-validated** on actual target; streaming/contract equivalence **Hardware-validated** at tokenizer level; tokenization-to-model/decode **Untested / not authorized**.

## 5. Lifecycle, teardown and ownership findings

### 5.1 Resource ownership map

| Resource | Owner | Release boundary / behavior |
|---|---|---|
| Service prefix cache, staging status/plan, pinned pool, bounded policy/admission/residency/requirements/profile, errors, last unload report | RAMforge `InferenceService` | Cleared/reset at `unload()`; policy retained until service dropped; report retained for diagnostics. |
| Provider-native tokenizer view / special-token metadata | RAMforge cached `ForgeCoreTokenizerInfo` + provider model | Provider view borrows model; service clears info at unload; model native free follows. |
| Native model object (`llama_model`) | forgeCORE `ModelInner` behind model/context ownership | Provider `Drop` calls `llama_model_free`; GPU-quarantine path may intentionally retain until process restart (not triggered by CPU-only target path). |
| Native context, compute buffers, hybrid KV/SSM/indexer state | forgeCORE `Context` | Service clears `session` before `model`; provider `Context::drop` synchronizes, clears observers, frees native context (`llama_free`); context keeps model alive via ownership/ref until dropped. |
| GGUF file mappings (both shards) | OS/kernel mapping owned by model loader | Removed when native model is freed; verified mapping count `2 -> 0` and mapped bytes `53,363,580,928 -> 0`. |
| Process heap/native allocator arenas, Rust allocator, libc/C++ runtime caches | Process allocator/runtime | **Not owned/releasable via provider contract**; may retain freed memory in arenas until process exit. No RSS forcing/trimming performed. |
| Thread-local/process-global state | Backend/library/OS | CPU backend/library state not exposed as a service-owned release contract; process exit releases. GPU runtime not entered. |

### 5.2 Unload reporting implemented

- Added `InferenceService::unload_with_report() -> ServiceUnloadReport` and `last_unload_report()`; `unload()` calls it and discards the report for existing callers.
- `ServiceUnloadReport` records previous service state, model/context IDs and provider lifetime snapshots, mapping paths before/after, RSS/PSS/anonymous memory before/after, presence of model/session/tokenizer after, final state and new errors, plus notes separating service/mapping release from allocator retention.
- `MappingResidency` now derives `Serialize`/`Deserialize`; mapping paths come from loaded tensor mappings (all shards) with plan path fallback.
- No attempt is made to force RSS to baseline or destroy legitimate shared caches.

### 5.3 Three-cycle bounded lifecycle evidence (hardware-validated)

`N4_CYCLES=3`, requested context 64, batch/ubatch 1, sequence 1, threads 2, K/V F16, CPU-only, GPU layers 0, no repack, `mmap-no-prefetch`; each cycle constructs a fresh `InferenceService`, admits, loads, creates context, unloads, then drops the service. Plan metadata/GGUF parsing objects were released before cycles began. No inference/decode occurred.

| Metric | Cycle 1 | Cycle 2 | Cycle 3 |
|---|---:|---:|---:|
| Baseline RSS before load (B) | 132,780,032 | 431,632,384 | 508,907,520 |
| Load admission | admitted | admitted | admitted |
| Load elapsed (ms) | 2,123 | 1,843 | 1,794 |
| RSS after load (B) | 507,232,256 | 508,907,520 | 509,833,216 |
| Context elapsed (ms) | 149 | 137 | 144 |
| RSS after context (B) | 565,538,816 | 565,735,424 | 566,661,120 |
| Native context bytes (B) | 59,441,152 | 59,441,152 | 59,441,152 |
| Native compute bytes (B) | 2,095,840 | 2,095,840 | 2,095,840 |
| Tensors host/file-backed | 1,048 / 1,048 | 1,048 / 1,048 | 1,048 / 1,048 |
| Context admission anonymous / headroom (B) | 864,755,712 / 1,133,191,168 | same | same |
| Mapping before (count / bytes) | 2 / 53,363,580,928 | 2 / 53,363,580,928 | 2 / 53,363,580,928 |
| Mapping after (count / bytes) | 0 / 0 | 0 / 0 | 0 / 0 |
| Model instance / context ID | 1 / 1 | 2 / 1 | 3 / 1 |
| Unload state / errors | terminated / [] | terminated / [] | terminated / [] |
| RSS immediately after unload (B) | 431,632,384 | 508,907,520 | 509,833,216 |
| RSS after service drop (B) | 431,632,384 | 508,907,520 | 509,833,216 |
| PSS after unload (B) | 429,079,552 | 506,354,688 | 507,280,384 |

Observed trend:

- Load/context timings stable (~1.8–2.1 s load, ~137–149 ms context); context memory accounting exact and unchanged each cycle; post-context residency `within=true` every cycle.
- After-unload RSS: `431,632,384 -> 508,907,520 -> 509,833,216 B` (increase `+77,275,136 B` between cycles 1–2, then `+925,696 B` between cycles 2–3): **one-time retention followed by plateau**, not monotonic large growth in this 3-cycle sample.
- Residual over initial post-plan RSS (`132,378,624 B`) after cycle 3 is ~`377.5 MB`; over test-harness start (`14,364,672 B`) ~`495.5 MB`. Mapping bytes are zero and provider objects are dropped; the residual is consistent with process/native allocator/arena retention (Rust/libc/C++ heap) and possibly library/thread caches, **not** retained GGUF mappings. The exact split cannot be attributed with available provider APIs.
- External wrapper observed peak test-process RSS `566,661,120 B` and minimum available host memory `8,590,991,360 B`; no resource guard triggered; process exited 0 after 7.93 s; no leftover process or artifact change.
- The bounded probe's assertion `mapping_after.mapping_count == 0`, state `terminated`, empty errors, model/session/tokenizer absent after unload, `last_unload_report_matches=true`, and all 3 requested cycles complete passed.

**Classification:**

- Service-level ownership clearing: **Hardware-validated** (state terminated, IDs cleared, presence flags false, report matches).
- Native object destruction: **Hardware-validated indirectly** (provider Drop source trace + mapping removal + new instance IDs each cycle); no native destruction counter is exposed.
- Mapping removal: **Hardware-validated** (2 mappings/53.36 GB mapped -> 0).
- Allocator/heap retention: **Partially validated / Inconclusive attribution**; plateau observed over 3 cycles, no provider trim/release contract, process exit clean.
- Process-exit cleanup: **Hardware-validated at process lifecycle** (exit 0, reaped, no leftover); post-exit RSS is intentionally not comparable.

**Limits:** only three cycles on one plan/config, no long soak, no forced allocation-failure path, no decode-time allocations, and no CUDA runtime; this is evidence against a large unbounded per-cycle leak in this bounded scope, not a leak-free proof for arbitrary duration or decode workloads.

## 6. Bounded CPU execution contract and resource envelope

`BoundedCpuServiceContract` (returned by `InferenceService::bounded_cpu_service_contract()`, serialized in probe evidence) makes the following explicit:

- **Architecture/stages:** architecture `nemochonk`, registered true, metadata validation true, inference execution false with reason; capacity stage `metadata/load/context/tokenizer-validated; inference-execution-not-validated`.
- **Policy:** max context `4,096`, max sequences `1`, host utilization `8,000 bps` (80%), safety headroom `268,435,456 B` (256 MiB).
- **Placement/config:** execution mode CPU, backend cpu, device cpu, GPU layers `0`, load mode `mmap-no-prefetch`, weight repacking `false`, `offload_kqv=false`, `op_offload=false`, flash attention `auto`; requested context `64` (effective native `256`, per-sequence 256), batch `1`, micro-batch `1`, sequence max `1`, threads `2`/batch `2`.
- **Memory planning vs native observation (F16 cycle):**

| Component | Admission estimate/bytes | Native observation / note |
|---|---:|---|
| model-file / model-payload (file-backed) | 53,382,844,864 / 53,363,567,164 | 53,363,567,164 tensor bytes mapped; mapping resident bytes 0 before decode (no prefetch) |
| attention KV | 2,097,152 (estimated) | included in native context total; exact aggregate match |
| indexer cache | 524,288 (estimated) | included |
| recurrent/SSM state | 56,819,712 (estimated) | included |
| **context total** | **59,441,152 predicted** | **59,441,152 native** (exact) |
| compute buffers | 268,437,504 (estimated) | **2,095,840 native** |
| runtime overhead | 536,870,912 (estimated) | process RSS includes runtime/heap; no separate provider split |
| safety headroom | 268,435,456 | not allocated; kept free |
| **host anonymous requirement** | **864,749,568 initial; 864,755,712 post-context re-admission** | post-context context+compute 61,536,992; within=true |
| **requirement + headroom** | 1,133,185,024 initial; 1,133,191,168 post-context | host available 8.6–9.3 GB in probe cycles |

- **Tokenizer/input modes:** authoritative `provider-native tekken-num3`; provider-native tokenizer true; explicit token input API exists but inference gate makes execution unavailable until N3 authorization; text prompt requires validated inference and never falls back to pure-Rust tokenization for the target.
- **Cancellation/teardown/stop conditions:** `cooperative_cancellation_available=false` for NemoChonk at this stage (service gate rejects before cancellation loop); for future N3, cancellation is checked between token decodes; finite-logit rejection (M5) and typed errors remain required; service unload report records state/mapping/process metrics; safe stop on admission/effective-config/residency failure, resource guard breach, non-finite logits, tokenizer/decoder error, cancellation or incomplete cleanup.

**Decode resource assessment (no decode performed):**

- Native source inspection at adopted `b13531`: context creation already reserves the CPU compute graph; with bounded `n_batch=1` and default `n_outputs_max` resolving to `n_batch` (`n_outputs_max_per_seq=1`), a single-token decode uses the same single-output graph class; the context compute buffer measured `2,095,840 B` includes the scheduler-compute buffer and logits tensor. A first decode could still trigger lazy graph/backend/allocator growth or page faults of file-backed weights; source inspection is not a measurement.
- RAMforge copies provider logits into an owned `Vec<f32>`: at `n_vocab=262,144`, one output row is `1,048,576 B`; sampler scratch is small; per-token decode temporaries are not separately exposed.
- Missing facts: exact first-decode native allocation delta, lazy compute-buffer re-reserve (if any), allocator arena growth, per-token RSS/PSS, and file-backed page-residency changes under decode; provider `memory_breakdown` is point-in-time aggregate and does not expose a delta event.
- Current admission has `864,755,712 - 566,661,120 = 298,094,592 B` (~284 MiB) of unused anonymous allowance relative to observed process peak, plus `268,435,456 B` headroom below host available. Existing conservative compute/runtime allowances statically cover expected logits/sampler/decode scratch (roughly ~1–2 MiB expected for one output); however this is an **engineering estimate, not a decode guarantee**. N3 must measure before/after first decode and stop if growth exceeds admitted anonymous requirement or the external resource guard.

## 7. First-inference acceptance specification for N3

The detailed, reviewable specification is in [`N3_MINIMAL_INFERENCE_ACCEPTANCE_SPEC.md`](N3_MINIMAL_INFERENCE_ACCEPTANCE_SPEC.md). Summary of mandatory boundaries:

- **Authorization:** separate explicit user authorization; N4 does not authorize N3; current RAMforge inference gates must remain fail-closed unless the N3 authorization explicitly scopes a dedicated bounded probe/activation path.
- **Configuration:** actual bounded CPU-only M3-B/N4 configuration (context request 64 → effective 256, batch/ubatch 1, sequence 1, threads 2, F16 K/V primary, CPU-only, GPU layers 0, `mmap-no-prefetch`, no repack, default bounded policy, provider-native tokenizer).
- **Minimal experiment:** one bounded prompt decode + one deterministic greedy continuation decode per path (explicit-token mandatory; text-prompt mandatory when authorized); finite logits of exact `n_vocab` at every output; valid token IDs; no NaNs/Infs; stop at max tokens/EOS/cancel; no long generation.
- **Determinism:** repeat the same explicit-token and text-prompt sequence in a second fresh context under identical binary/config/threads; require identical greedy token IDs; record logit checksums/max-absolute differences as diagnostics and require finite logits. No broad determinism claim from one/two tokens.
- **Text/streaming:** provider tokenizer prompt IDs cross-checked against `TokenizerContract`; streaming pieces concatenated equal non-streaming decoded text/report text; Unicode/trailing-space/special-literal handling retained.
- **Error/cancellation recovery:** invalid prompt token ID rejected before native decode; invalid config/admission rejected typed; pre-cancelled request returns cancellation without residue; mid-decode cancellation is best-effort diagnostic unless deterministic; provider tokenizer out-of-range error typed.
- **Lifecycle/process:** service unload report `terminated`, IDs null, mappings 0, errors empty; process exits 0; no leftover; record in-process RSS/PSS residual and process-exit behavior; do not claim zero RSS residue if allocator retention persists.
- **Resource guards:** external bounded timeout and RSS/available/cgroup guards; stop on breach; no automatic retry after failure; preserve artifact integrity and provider pin.
- **Success definition:** all mandatory criteria pass with no guard breach/crash/residue; one/two tokens establish only the decode transition, logits validity, tokenizer/text/streaming/error/cleanup basics and fixed-config repeatability, **not** production readiness, quality, speed, long-context behavior or CUDA capability.

## 8. Tests, builds, static analysis and exact scope

- Full workspace: `scripts/test.sh --workspace` → **1,327 passed / 0 failed / 140 ignored** (M3-B baseline 1,322/0/138; +5 active tests; +2 ignored target probes now compiled). 140 ignored includes opt-in CUDA/real-model/bench tests and the two target-gated NemoChonk probes.
- New/changed focused coverage:
  - `support::tests::test_nemochonk_registration_distinguishes_stages_and_inference` — stage registry, inference rejection, valid target-like metadata, invalid variant fail-closed.
  - `inference_service::tests::nemochonk_service_capabilities_keep_load_and_inference_stages_separate` — service capability/stage/contract separation.
  - `inference_service::tests::inference_entry_points_reject_unvalidated_nemochonk_execution` — `generate`, explicit-token generation, sequence probe, sequence generation probe and contiguous logit probe fail closed.
  - `inference_service::tests::unload_report_separates_service_state_from_process_residue`.
  - `forgecore_adapter::forgecore_tokenizer_contract_streaming_matches_non_streaming_on_fixture` — provider contract streaming/non-streaming equality and out-of-range error on fixture.
  - Updated `metadata_foundations` and support planner tests for registered-but-invalid NemoChonk metadata stage truth; existing fixture/legacy tests continue.
- Target-gated N4 probe: `nemochonk_n4_lifecycle_and_tokenizer_probe` (ignored; `FORGE_NEMOCHONK_GGUF`) — passed 1/1, 3 cycles + full tokenizer contract assertions, report written; no inference/decode invoked.
- `cargo check -p ramforge-runtime -p ramforge-cli --all-targets` exit 0; Clippy exit 0 with pre-existing warning classes (ServiceError result size, existing CLI type-complexity/unused etc.); no new probe/tokenizer/support Clippy warnings after cleanup.
- `git diff --check` clean.
- Artifact final sizes/mtimes/SHA-256 matched baseline exactly (see §2); native verifier exit 0; no leftover processes.
- No inference/logits/sampling/generation/completion/CUDA execution occurred; no provider/native/pin/target modifications.

## 9. Known limitations, provider-owned requirements and unresolved risks

- **Inference execution remains unsupported for NemoChonk.** All service/CLI inference gates reject; N3 requires separate authorization and a scoped activation mechanism as described above.
- **Decode-time resource facts unmeasured.** First-decode native allocation delta, graph reserve behavior, logits/Rust buffer growth, page faults of mapped weights and RSS/PSS trend under decode are untested by design. Current static allowances provide conservative margin but are not measured decode guarantees.
- **Allocator retention attribution is indirect.** Three cycles plateau after an initial increase; exact Rust/native/libc arena shares are not exposed. No provider allocator trim contract exists; process exit is the only complete release boundary. Long-duration soak/resource-failure behavior untested.
- **Provider aggregate accounting.** Native context/compute breakdown is aggregate by buffer type; attention/indexer/SSM split is validated indirectly by exact aggregate and F16/F32 delta, not a per-component provider API.
- **Provider candidate ahead of pin.** forgeCORE public `main` at `a0a826a` includes later FC-N23-07 A1/A2 documentation/hardening; RAMforge pin remains `8fe14e3` and N4 did not review/adopt it. No provider issue created.
- **Legacy/pure tokenizer surfaces remain intentionally.** Legacy `llama`/`qwen2` executor/TUI/fixture tests and gated pre-load scheduler commands retain pure tokenizer where correct for supported architectures; if a future scope enables NemoChonk in those scheduler commands, they must migrate to the provider contract before use. Target CLI/service loaded paths are migrated/gated now.
- **GPU/CUDA unsupported/untested; MTP/draft unsupported for NemoChonk; no production readiness, throughput, quality, cancellation-under-active-decode or long-context claims.**
- **Provider-owned optional diagnostics (not blocking N3):** decode-time memory delta/event reporting, allocator/arena release metrics, optional per-component hybrid state exposure; route through Hub if later prioritized; do not implement inside RAMforge.

## 10. Updated readiness and evidence classifications

**Updated technical readiness: ~78% (range ~70–84%, medium confidence; not execution probability).** Basis: M1/M2/M3/M4 readiness complete; capability stages and inference gates explicit and target-checked; provider-native tokenizer contract unified for loaded target paths; lifecycle unload reporting and 3-cycle plateau evidence; bounded execution contract and N3 acceptance spec complete. Deductions remain for zero end-to-end decode/inference evidence, unmeasured decode resources, allocator retention attribution, GPU unsupported and production/long-run validation absent.

| Area | Classification | Evidence |
|---|---|---|
| Staged capability registry and per-model NemoChonk metadata validation | **Implemented + Tested + Hardware-validated (metadata)** | Support unit tests; target `inspect --json` stages; unsupported variant test |
| Inference fail-closed gates (service/CLI/benchmark) | **Implemented + Tested (synthetic/service)** | Service unit tests; source traces; no target inference invoked |
| Provider-native tokenizer contract + streaming | **Implemented + Tested (fixture) + Hardware-validated (target tokenizer)** | New contract module, fixture test, N4 target probe 11 cases/equality/errors |
| Pure-Rust tokenizer on target pre-tokenizer | **Unsupported / not target-correct** | M3-B disparity evidence; retained only legacy/pre-load/gated paths |
| Service unload report | **Implemented + Tested + Hardware-validated** | Unit test; 3 target cycles with report fields/IDs/mappings |
| Native object destruction / mapping removal | **Hardware-validated (mapping removal); indirect for object destruction** | 2->0 mappings each cycle, new model IDs, provider Drop trace |
| Allocator retention / in-process RSS baseline return | **Partially validated / Inconclusive attribution** | 3-cycle plateau; no provider trim contract |
| Repeated bounded load/context/unload cycles | **Hardware-validated (3 cycles, bounded)** | N4 probe report; no guard trigger; no unbounded growth observed |
| Bounded execution contract | **Implemented + Hardware-validated (plan/admission/config/tokenizer)** | `BoundedCpuServiceContract` target probe output; admission/effective checks |
| Decode-time memory delta / inference behavior | **Untested / not authorized** | No decode/logits/generation |
| N3 minimal-inference acceptance specification | **Implemented (document)** | Separate spec file |
| CUDA/GPU execution | **Unsupported / Untested** | CPU-only, zero GPU layers |
| Provider/native change required for N3 | **None observed / no blocking provider defect** | Pin unchanged; optional diagnostics documented |

## 11. Publication and Hub synchronization

- Report: `docs/research/N4_NEMOCHONK_EXECUTION_READINESS_AND_RUNTIME_CONTRACT_CONVERGENCE_2026-12-23/README.md`.
- Acceptance spec: `docs/research/N4_NEMOCHONK_EXECUTION_READINESS_AND_RUNTIME_CONTRACT_CONVERGENCE_2026-12-23/N3_MINIMAL_INFERENCE_ACCEPTANCE_SPEC.md`.
- Docs index and roadmap updated; tracking issue and Hub status recorded in closeout.
- **Manual validation: NOT TESTED. NemoChonk inference/decode/generation: NOT TESTED / NOT AUTHORIZED. N3: NO-GO.**
