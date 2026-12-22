# M5 — Bounded CPU runtime safety closure (2026-12-22)

**Campaign:** `M5-BOUNDED-CPU-RUNTIME-SAFETY-CLOSURE` (RAMforge repository only)
**Status:** **implementation and automated tests complete** for X1 effective bounded context/sequence enforcement and X2 finite-logit safety; N3 remains **NO-GO / not started / not authorized**.
**Starting baseline:** RAMforge public `main` `20c2adba0a5e8fb7d3fce46c05fa776a781fd03c` (N2-I convergence docs; N2-R code `795250e48cca8ee9f771104a64c3bc2fc72a935d`)
**Implementation commit:** `56af2c6d3fa6b5de06a4a407d327802f030afc59` (`feat(runtime): enforce bounded effective config and finite logits (M5)`)
**Dependency pin:** forgeCORE `55166f98327187c45be245c7b734e90555ab2192` unchanged; native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 changed files unchanged
**Tracking/coordination:** RAMforge issue #24 / Project item `PVTI_lAHOBCifs84BwXpczhT4fdY`; shared M5 campaign item `PVTI_lAHOBCifs84BwXpczhT4fgo` (draft `DI_lAHOBCifs84BwXpczgMOqWE`); N2-I convergence issue #23 / report `docs/research/N2I_PROVIDER_READINESS_CONVERGENCE_2026-12-22/README.md`; N2-R issue #22 / report `docs/research/N2R_BOUNDED_CPU_EXECUTION_FOUNDATIONS_2026-12-22/README.md`
**Manual validation:** **NOT TESTED**

**Scope non-claims:** RAMforge runtime implementation and automated tests only. No forgeCORE/llama.cpp/ggml/provider pin/native patch/API/ABI or other-repository changes; no NemoChonk artifact access/load, real model context creation, tokenizer execution, inference/decode or hardware validation; no N3 authorization; no unrelated sampling redesign, GPU execution or async streaming work. No forgeCORE task was created because no new provider-owned dependency was established. Manual validation remains **NOT TESTED**.

---

## 1. Outcome

Both RAMforge-owned consumer safety gaps identified by N2-I are closed in source and covered by automated tests:

1. **X1 — Effective bounded context/sequence enforcement:** after native `Context::open`, RAMforge reads back the effective context/sequence/batch configuration and enforces it against the active `BoundedCpuPolicy`. Policy violations fail closed with typed `ServiceError::BoundedCpuAdmissionRejected` (`ContextLimitExceeded`, `MultipleSequencesNotAllowed`, `InvalidPlan`). Accepted effective values are used to re-admit resource requirements with a fresh machine observation; rejection preserves the admission rejection code/detail (with effective configuration), unloads all runtime/model/context ownership, leaves the service `Terminated` with no model/session/tokenizer/residency, and retains the bounded policy for diagnostics/retry. On acceptance the effective requirements and admission decision replace the requested-context estimates, and effective values are recorded in the bounded residency diagnostic detail.
2. **X2 — Finite-logit safety:** a shared validator rejects NaN, +Inf and -Inf before sampling arithmetic. Direct token/text generation, batched generation, CUDA paged-KV generation, continuous generation, legacy checked sampling and speculative greedy argmax all reject non-finite logits fail-closed without substituting a finite token or reporting corrupted output as success. Existing behavior for valid finite logits is preserved.

**Validation summary:** 11 new tests; focused library tests pass; full workspace **1,314 passed / 0 failed / 138 ignored** across 44 targets in both parallel and serial runs (N2-R baseline 1,303 + 11); `cargo check --workspace --all-targets --locked` and `cargo clippy --workspace --all-targets --locked` exit 0 (pre-existing warning classes remain; no `-D warnings` claim); `git diff --check` clean. No real model context was created or inference run.

---

## 2. X1 — Effective bounded context enforcement

### 2.1 New bounded CPU contract types/helpers

In `crates/ramforge-runtime/src/bounded_cpu.rs` (re-exported from `ramforge_runtime`):

- **`BoundedCpuEffectiveConfiguration`** records requested `context_tokens`/`sequence_max` and native-readback `effective_context_tokens` (`n_ctx`), `effective_context_tokens_per_sequence` (`n_ctx_seq`), `effective_sequence_max` (`n_seq_max`), `effective_batch_tokens` (`n_batch`) and `effective_ubatch_tokens` (`n_ubatch`). `summary()` formats all requested/effective values for diagnostics.
- **`validate_bounded_cpu_effective_configuration(policy, effective)`** validates policy and effective readback:
  - any zero effective context/per-sequence/sequence/batch/ubatch → `BoundedCpuRejectionCode::InvalidPlan`;
  - inconsistent values (`n_ctx_seq > n_ctx`, `n_batch > n_ctx`, `n_ubatch > n_batch`) → `InvalidPlan`;
  - effective `n_ctx` or `n_ctx_seq` above `policy.max_context_tokens` → `ContextLimitExceeded` with requested/effective/limit detail;
  - effective `n_seq_max` above `policy.max_sequences` → `MultipleSequencesNotAllowed` with requested/effective/limit detail;
  - otherwise `Ok(())`. Equal-to-limit and backend-padded values within policy are accepted; requested 64 with effective 256 is accepted under default policy 4,096 and rejected under a custom policy limit 128.
- **`effective_bounded_cpu_requirements(requirements, effective_context_tokens, effective_batch_tokens)`** clones `ModelRequirements` with the effective context/batch values for post-normalization admission (rejects zero values and validates the resulting requirements with `InvalidPlan` on failure).

### 2.2 Service lifecycle and enforcement (`InferenceService::create_session`)

For bounded services, after opening the native context with the requested plan values and before retaining `self.session`:

1. Read effective values from the live native session (`context_length()`, `context_length_per_sequence()`, `effective_sequence_max()`, `effective_batch_tokens()`, `effective_ubatch_tokens()`).
2. Run `validate_bounded_cpu_effective_configuration` against the attached policy. A rejection drops the local native session, records a typed rejected `BoundedCpuAdmissionDecision` (from the pre-context admitted decision with the rejection code/detail), unloads the service, and returns `ServiceError::BoundedCpuAdmissionRejected(Box<...>)`.
3. Build effective `ModelRequirements` with `effective_bounded_cpu_requirements`, sample a fresh `MachineProfile`, and run `evaluate_bounded_cpu_admission` against the plan/policy. A rejection drops the local session, preserves the decision's rejection code (e.g. `InsufficientHostMemory`, `HostUtilizationExceeded`, `HostMemoryUnavailable`, `RequiredResourcesUnknown`) with effective-configuration detail, unloads, stores the rejected decision, and returns `ServiceError::BoundedCpuAdmissionRejected`.
4. On success, update stored `bounded_cpu_requirements` and `bounded_cpu_admission` to the effective values/decision, retain the session, and call `verify_bounded_cpu_context(effective)`. The residency report records `effective context configuration: requested ... effective ...`; the post-context measured host `context_bytes + compute_bytes` check compares against the effective admission's anonymous allowance.
5. Missing planning requirements/model profile at this boundary also fail closed as `InvalidPlan` with unload cleanup rather than leaving model ownership attached.

**Cleanup/failure guarantees:** `reject_bounded_cpu_decision` and `reject_bounded_cpu_with_rejection` call `unload()` (clears `session`, `draft_session`, `model`, `draft_model`, `tokenizer`, staging/pipeline state, `bounded_cpu_admission`, `bounded_cpu_residency`, `bounded_cpu_requirements`, `bounded_cpu_model_profile`; sets state `Terminated`) and then store only the rejected decision; the attached `bounded_cpu_policy` is retained. Local sessions are dropped before rejection returns. No partially initialized model/context ownership remains after an effective-policy or post-normalization re-admission rejection. The non-bounded path keeps its existing zero-effective-context check and behavior.

**Error semantics summary:**

| Condition | Result |
|---|---|
| Effective zero or inconsistent context/sequence/batch/ubatch | `BoundedCpuAdmissionRejected` with `InvalidPlan` |
| Effective padded `n_ctx` or `n_ctx_seq` > `max_context_tokens` | `BoundedCpuAdmissionRejected` with `ContextLimitExceeded` |
| Effective `n_seq_max` > `max_sequences` | `BoundedCpuAdmissionRejected` with `MultipleSequencesNotAllowed` |
| Effective values within policy but effective resource requirement exceeds memory/utilization/unknown-state/availability checks | `BoundedCpuAdmissionRejected` preserving the admission rejection code with effective configuration detail |
| Effective values accepted and effective re-admission passes | Stored requirements/admission updated to effective values; session retained; effective values recorded; measured host context/compute must remain within effective admitted anonymous allowance |

---

## 3. X2 — Finite-logit safety

### 3.1 Shared numerical contract

In `crates/ramforge-runtime/src/sampling.rs`:

- **`validate_finite_logits(logits: &[f32]) -> Result<(), String>`** scans logits before sampling and returns a deterministic error for the first invalid entry:
  - NaN → `logits contain NaN at index {index}`;
  - positive infinity → `logits contain +Inf at index {index}`;
  - negative infinity → `logits contain -Inf at index {index}`.
- **`Sampler::sample_checked_with_rng`** calls `validate_finite_logits` after the existing empty-logits compatibility check and before greedy/temperature/top-k/top-p sampling arithmetic for both temperature 0 and temperature > 0. Empty logits retain existing `Ok(0)` behavior; all valid finite logits retain existing sampling semantics.
- `Sampler::sample_checked` inherits the guard. The infallible compatibility `Sampler::sample` now reports `"sampler failed"` on failure (including non-finite logits) rather than silently sampling; runtime generation paths use checked sampling.

### 3.2 Generation entry-point coverage and failure semantics

| Entry point | Path / behavior |
|---|---|
| Direct text generation (`generate`) and explicit token generation (`generate_from_tokens`) | Both use `generate_with_prompt_tokens`; its sampling loop now calls `sample_generation_token(&sampler, logits.values())` (`Sampler::sample_checked` mapped to `ServiceError::Execution("sampling failed: {error}")`). On rejection, no token is pushed/decoded/streamed, service state returns to `Ready` (prefix cache remains cleared), and the typed execution error is returned. |
| Batched generation | Uses `sample_checked_with_rng`; sampling errors (including non-finite logits) map to `ServiceError::Execution("sampling failed: {error}")` instead of `Configuration`. |
| CUDA paged-KV generation | Uses `sample_generation_token`; on rejection runs existing `cleanup_pool_after_generate_error` with boundary `"generate.sampling"`, records cleanup report if returned, sets state `Ready`, and returns the error. |
| Continuous generation (`run_continuous_session` / `continuous_generate`) | Uses `sample_checked_with_rng`; a non-finite logits error marks that request outcome `Failed` (or `RecoveryRequired` if release/reservation cleanup fails), records error `sampling failed: logits contain ...`, emits no generated token, releases the sequence and reservations, and continues/terminates the session without corrupting other state. |
| Legacy inference sampler path (`inference.rs`) | Uses `sample_checked`, so the same finite validator applies; error propagates through existing result handling. |
| Speculative greedy decoding | `verify_candidates` validates prompt/target logits and `finite_argmax` validates draft/fallback logits before argmax, returning `ForgeCoreAdapterError::Logits("sampling failed: logits contain ...")` (service maps to execution error). Bounded CPU rejects speculative drafts at load, so this is defense in depth outside the bounded path. |

**Consistent failure semantics:** all three invalid classes are rejected before any sampling arithmetic with explicit NaN/+Inf/-Inf classification, never replaced by finite values or exposed as successful generated tokens. Direct/token and continuous generation share the same `Sampler` finite validator and include the same `"logits contain <kind> at index <i>"` diagnostic.

---

## 4. Tests and validation actually performed

Environment: existing verified pinned native tree via `FORGE_LLAMA_DIR` + `LD_LIBRARY_PATH`; no native rebuild, pin change, model artifact load, real model context or inference. All new tests are pure/synthetic/mock/fixture tests.

### 4.1 New regression tests (11)

| Test | Scope |
|---|---|
| `bounded_cpu::tests::effective_context_padding_cannot_bypass_policy` | Requested 64 → effective `n_ctx=256`/`n_ctx_seq=256` rejected with `ContextLimitExceeded` under policy max 128; boundary 128 accepted; default policy 4,096 accepts padded 256. |
| `bounded_cpu::tests::effective_sequence_configuration_cannot_exceed_policy` | Effective `n_seq_max=2` rejected with `MultipleSequencesNotAllowed` under max sequences 1; accepted when policy allows 2. |
| `bounded_cpu::tests::effective_invalid_or_inconsistent_limits_fail_closed_as_invalid_plan` | Zero context/per-sequence/sequence/batch/ubatch and inconsistent `n_ctx_seq`/batch/ubatch relationships return `InvalidPlan`. |
| `bounded_cpu::tests::post_normalization_requirements_are_re_admitted_or_rejected_safely` | Effective requirement update (256→512) increases KV/anonymous estimates; generous host admits both; tight host admits requested but rejects effective with `InsufficientHostMemory`; zero effective context rejected `InvalidPlan`. |
| `tests/bounded_cpu_foundations.rs::effective_native_configuration_is_policy_checked_for_bounded_plans` | Public API integration with synthetic metadata fixture: padded context/sequence rejection/acceptance and effective requirements update/zero rejection. |
| `inference_service::tests::bounded_rejection_cleanup_clears_runtime_state_and_retains_policy` | Both direct rejected-decision and effective-rejection cleanup paths: returns `BoundedCpuAdmissionRejected`, state `Terminated`, no model/session/tokenizer/draft/session/residency/requirements/profile, policy retained, rejection code/detail stored. |
| `inference_service::tests::sampling_helper_rejects_non_finite_logits_and_preserves_finite_greedy` | Direct-generation sampling helper rejects NaN/+Inf/-Inf with `ServiceError::Execution("sampling failed: logits contain ...")`; valid finite greedy preserves argmax. |
| `sampling::tests::non_finite_logits_are_rejected_before_sampling` | `validate_finite_logits`, `sample_checked_with_rng` (greedy and temperature) and `sample_checked` reject NaN/+Inf/-Inf at the correct index with consistent messages. |
| `sampling::tests::finite_logits_preserve_existing_sampling_semantics` | Greedy/temperature/top-k finite behavior preserved. |
| `runtime_intel::continuous::tests::continuous_generation_rejects_non_finite_logits_before_sampling` | Mock continuous engine returning NaN/+Inf/-Inf logits yields request state `Failed`, zero generated tokens, `sampling failed: logits contain ... at index ...` error, sequence released, ledger/sequences remaining zero. |
| `speculative::tests::verifies_non_finite_logits_are_rejected_before_argmax` | Speculative finite-argmax/verify rejects NaN/+Inf/-Inf before argmax. |

### 4.2 Commands and results

| Command | Result |
|---|---|
| `cargo test --workspace --locked --lib --tests` | **1,314 passed / 0 failed / 138 ignored** across 44 targets |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | **1,314 passed / 0 failed / 138 ignored** across 44 targets |
| `cargo test -p ramforge-runtime --lib --locked` | **1,005 passed / 0 failed / 2 ignored** |
| `cargo test -p ramforge-runtime --test bounded_cpu_foundations --locked` | 5 passed / 0 failed (4 prior + 1 new effective-config integration test) |
| `cargo check --workspace --all-targets --locked` | exit 0 (pre-existing warnings; no new errors) |
| `cargo clippy --workspace --all-targets --locked` | exit 0 (workspace warnings remain; including existing `result_large_err` class for functions returning `ServiceError`; no `-D warnings` claim) |
| `rustfmt --check` on `bounded_cpu.rs`, `speculative.rs`, `tests/bounded_cpu_foundations.rs` | clean (baseline bulk-format not applied to unrelated legacy files, matching N2-R policy) |
| `git diff --check` | clean |

**Not performed:** NemoChonk artifact access/load, any real model context creation, real loaded-model effective-configuration readback, real token/text/batched/continuous/speculative generation, CUDA/RTX/hardware validation, non-Linux testing, manual validation. **Manual validation: NOT TESTED.**

---

## 5. Remaining limitations and untested paths

- **No native `Context::open` execution in M5:** X1 logic is compiled and unit/integration-tested from pure validation/re-admission and service cleanup helpers; the live `create_session` native open/readback success and rejection paths were not exercised against a real model context. Actual native effective values (e.g. requested 64 → effective 256) remain provider-probe evidence from forgeCORE N2-I, to be re-measured on the real target after native pin adoption (M2/M6).
- **Direct generation real-model path:** the guarded helper used by `generate`/`generate_from_tokens` is unit-tested, and continuous generation is exercised with a mock engine returning non-finite logits; no real loaded-model direct/continuous generation was executed. Real finite-logit/determinism evidence remains N3/M6.
- **CUDA paged-KV path:** sampling-failure cleanup uses the existing cleanup helper and compiles, but no GPU/hardware path was run; bounded CPU rejects CUDA paged-KV at load.
- **Speculative path:** guarded at argmax/verification boundaries; bounded CPU rejects drafts at load; no real speculative run was performed.
- **Compatibility API:** `Sampler::sample` remains infallible for API compatibility and will panic on failure (including non-finite logits/scratch allocation); internal generation paths use checked sampling. External callers should use `sample_checked`/`sample_checked_with_rng`.
- **Effective configuration scope:** validation covers native-visible `n_ctx`, `n_ctx_seq`, `n_seq_max`, `n_batch`, `n_ubatch`. KV dtype/flash/unified-KV readback remains requested/forwarded per pinned provider contract (no native KV dtype getter).
- **N3 constraints unchanged:** M1–M4 (native pin advancement + 14-patch rebase/adoption, target residency/memory/cleanup, authoritative KV/SSM/indexer state bytes, `tekken-num3` validation/tokenizer decision) and M6 (explicit N3 authorization) remain open/unauthorized; N3 remains **NO-GO**. NemoChonk remains unsupported/non-executable.

---

## 6. Provider pin, external repositories and coordination state

- **No provider/native/provider-repo changes:** forgeCORE pin remains `55166f98327187c45be245c7b734e90555ab2192`; `Cargo.toml`/`Cargo.lock` unchanged; native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 files unchanged; no forgeCORE/llama.cpp/ggml/other-repository edit; no forgeCORE task created (no new provider-owned dependency established).
- **Tracking/coordination:** RAMforge issue #24 (`https://github.com/NeonMC23/RAMforge/issues/24`, item `PVTI_lAHOBCifs84BwXpczhT4fdY`); shared M5 campaign item `PVTI_lAHOBCifs84BwXpczhT4fgo` (draft `DI_lAHOBCifs84BwXpczgMOqWE`), Workstream Runtime, Work Type Feature, Owner RAMforge/Shared, Priority High, Roadmap Milestone `M5-BOUNDED-CPU-RUNTIME-SAFETY-CLOSURE`.
- **Docs updates:** new M5 report, `docs/README.md`, `docs/roadmap/DEVELOPMENT_ROADMAP.md`, N2-I convergence §9 addendum, N2-R §10 addendum.
- **Git state at implementation:** code commit `56af2c6d3fa6b5de06a4a407d327802f030afc59` on `main`; documentation commit containing this report and closeout Hub/issue readback recorded in issue #24 and the final Project #6 README readback. Local/origin/public synchronization and clean worktree verified; no untracked work remains.
- **N3 status:** **NO-GO** for NemoChonk bounded CPU N3; M5 closure resolves only X1/X2 and does not authorize N3, native pin adoption, model loading, inference or hardware validation. **Manual validation: NOT TESTED.**

---

## 7. M1–M4 readiness phase addendum (2026-12-22)

The next Hub phase `M1-M4-NEMOCHONK-NATIVE-READINESS` opened with RAMforge readiness assessment [`../M1M4_NEMOCHONK_NATIVE_READINESS_2026-12-22/README.md`](../M1M4_NEMOCHONK_NATIVE_READINESS_2026-12-22/README.md) (RAMforge issue #25 / shared Hub phase `PVTI_lAHOBCifs84BwXpczhT5-Ps`). M5 remains complete and valid for RAMforge bounded CPU safety; target native readiness remains absent/unverified: M1 design-only (N2.1 target `517de4be6`/`b13531` proposed, 14 patches need re-authoring, target unbuilt; N2.2 #12 open), M2 target runtime guarantees unverified, M3 authoritative state bytes absent, M4 `tekken-num3` source-only/unvalidated. **N3 remains NO-GO**; no RAMforge/provider/native pin or model execution change; manual validation NOT TESTED.
