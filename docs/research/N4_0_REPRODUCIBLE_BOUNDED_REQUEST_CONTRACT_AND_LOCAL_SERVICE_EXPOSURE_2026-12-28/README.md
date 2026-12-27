# N4.0 — Reproducible Bounded Request Contract & Local Service Exposure

**Date:** 2026-12-28
**Repository:** `NeonMC23/RAMforge` only.
**Mission:** inspect current RAMforge code/docs/roadmap/Hub state, identify the highest-value generic runtime capability that fits RAMforge ownership and does not require GPU validation, implement and publish it, and synchronize Hub/Project #6.

**Baseline:** published N3.9 local/public `main` `086bb279b51768fc027bcae8acb1b6417710cb81` (N3.9 implementation `6ec23c6a93bb756b29d3de9ed853ea2c2125d80d`, docs/evidence `086bb279...`, official binary `9ae1212f...`). Public `main` was rechecked before implementation and matched local `main`.

**Implementation commit:** `00bab95d683c4b6d8c109b01ba10d530b57815cb` — `feat(runtime): add reproducible bounded request contract and service protocol`.

**Docs/evidence publication:** this report, compact tracked evidence, docs index/roadmap/README/RUNTIME_OPERATIONS updates and new validation plans are committed together. Final public HEAD and post-publication integrity are recorded externally in `n4-0-evidence/verification/publication.txt` and `final-post-publish-integrity.txt`.

**Provider/native baseline (read-only, unchanged):** forgeCORE `fce6ffce74214aef90be996d4854395aaf85ca02`; native llama.cpp/ggml b13531 `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c` (14 patches / 30 files); reference CUDA artifact `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`. `Cargo.toml`/`Cargo.lock`, provider/native source, patches, manifests, artifacts and model files were not modified. Existing forgeCORE handoffs #20/#19 remain open; no new handoff is required (`evidence/provider-boundary-record-n40.md`).

> **Post-publication validation addendum (2026-12-28):** N4.0 was validated together with N4.1 in the authorized N4.0+N4.1 validation campaign (`docs/research/N4_0_N4_1_VALIDATION_CAMPAIGN_2026-12-28/README.md`). Final tree: compilation/check exit 0 after a genuine N4.1 session look-up borrow fix (`441a3e5`), Clippy exit 0, workspace **1,405 passed / 0 failed / 160 ignored**, dense CPU fixture bounded 3/0 + session 8/0, prefix-reuse/cancellation fixtures 1/0 each, and N4.0 JSON-lines 37/37 checks passed (seed/stop/validation/timeout/resources/report/context/mapping/prefix/legacy rejection). GPU/CUDA/NemoChonk/DeepSeek hardware validation remains Deferred / Not tested; no hardware/performance/production claim. The original N4.0 validation prohibition/status below is retained as historical publication context.

**Validation boundary (critical):** under the explicit N4.0 mission prohibition, **NO validation was executed**: no unit/integration/workspace/regression tests, `cargo check`/build, Clippy/lints, `rustfmt`/format checks, benchmarks/performance experiments, model loads, inference/decode/generation, CUDA/GPU probes/workloads, native verifier or hardware validation. No user workload (including Satisfactory) was interrupted or asked to release VRAM. N3.9 test results are prior-campaign evidence only and are **not** inherited as N4.0 validation. N4.0 source changes and source tests are **Implemented (source only) / Unexecuted / Untested**.

## 1. Selected limitation and evidence

The highest-value generic runtime gap within RAMforge ownership was the mismatch between the existing bounded request/session capability and the official local integration surface:

1. **The JSON-lines service could not express the bounded request contract.** `crates/ramforge-runtime/src/service_server.rs` exposed `generate` with only `prompt`/`prompt_tokens`, `max_tokens`, `temperature`, `top_k`, `top_p` (plus unrelated staging fields). It had no command for `InferenceService::generate_bounded`, so clients could not request or receive:
   - per-request resource guards (`min_host_available_bytes`, anonymous/file-backed limits),
   - request timeout or max prompt tokens,
   - context reuse policy (`full_kv_reset`/`prefix_reuse`),
   - observation profile,
   - explicit stop tokens,
   - typed stop outcomes (`resource_limit`, `timeout`, `cancelled`, `sink_error`, etc.) and the full `BoundedGenerationReport`,
   - provider-safe release of resident mapping pages.
2. **Single-request sampling was not reproducible.** `GenerationOptions`/`TokenGenerationOptions` had no seed; `generate_with_prompt_tokens` and `generate_cuda_paged_kv` constructed `Sampler` and called `sample_generation_token`, which uses thread-local/RNG sampling for `temperature > 0`. Callers could not reproduce a sampled request without external RNG capture. `BoundedGenerationRequest` had `stop_tokens` but no `seed`, so bounded and `ExecutionSession` requests could not be explicitly seeded; `SessionCampaignRequestSpec` also had no seed and built bounded requests with `temperature: 0.0`.
3. **Stop-token control was inconsistent across paths.** `BoundedGenerationRequest`, `BatchedGenerationRequest` and `ContinuousGenerationRequest` had `stop_tokens`, but legacy single-request `generate`/`generate_from_tokens` (and therefore the existing JSON-lines `generate`) honored only EOS and had no stop-token input.
4. **The service CLI could not enable prefix reuse.** `serve` did not expose `--prefix-reuse`, so bounded requests with `context_reuse: "prefix_reuse"` could not be enabled on dense CPU plans even though the service already supported the prefix-reuse path and `ExecutionSession` capability negotiation depends on configuration.

This is a functional capability gap, not observability/assurance-only work: it makes the existing structured execution/guard contract usable by the official `ramforge serve --stdio` integration surface and makes sampled generation reproducible across single, bounded, session-campaign and service paths. It is generic (no model names/fingerprints/branches), provider/native-independent and implementable in pure RAMforge Rust without GPU validation.

## 2. Implemented capability and how it works

### 2.1 Additive deterministic sampling and stop-token controls

`crates/ramforge-runtime/src/inference_service.rs`:

- Added `GenerationControls` (serde-default fields `seed: Option<u64>`, `stop_tokens: Vec<u32>`) and validated `stop_tokens.len() <= 64`.
- Added `InferenceService::generate_with_controls` and `generate_from_tokens_with_controls`; legacy `generate`/`generate_from_tokens` now delegate to them with `GenerationControls::default()`, preserving the existing API and behavior.
- When `seed` is `Some`, a dedicated `StdRng::seed_from_u64` is created per request and non-greedy sampling calls `Sampler::sample_checked_with_rng`; when `None`, the existing thread-local `sample_generation_token` path is retained. Greedy requests remain argmax (including the validated greedy-argmax fast path in bounded generation).
- Stop tokens are checked after EOS and before the sampled token is pushed/emitted; `stop_reason` becomes `"stop_token"` and the stop token is not emitted. Applied consistently to legacy text/token generation, the CUDA paged-KV single-request path, bounded generation, and (existing) batched/continuous paths.
- Added additive `GenerationStats::sampling_seed: Option<u64>` (serde default) recording the requested seed when supplied; populated in bounded and legacy/CUDA paged single-request stats (`None` for the unchanged greedy-only speculative path).

`crates/ramforge-runtime/src/bounded_generation.rs`, `execution_session.rs`, `session_campaign.rs`, `n3_campaign.rs`:

- `BoundedGenerationRequest` gains `#[serde(default)] seed: Option<u64>`; `BoundedGenerationReport` echoes `seed`. `generate_bounded` uses a per-request seeded `StdRng` for non-greedy sampling while preserving all existing validation, checkpoints, resource guards, cancellation/timeout behavior, emissions, observations and context dispositions.
- `SessionRequestRecord` gains `#[serde(default)] requested_seed: Option<u64>` for accepted and rejected attempts; `SessionCampaignRequestSpec` gains `#[serde(default)] seed: Option<u64>` and maps it into `bounded_request()`. N3 campaign and existing test request literals explicitly use `seed: None`; old JSON payloads without `seed` continue to deserialize as `None`.
- Existing `BatchedGenerationRequest`/`ContinuousGenerationRequest` seed behavior is preserved; speculative decoding remains greedy-only and unchanged.

### 2.2 JSON-lines bounded request and lifecycle commands

`crates/ramforge-runtime/src/service_server.rs`:

- Extended `LineRequest` with serde-default fields: `max_generated_tokens`, `max_prompt_tokens`, `seed`, `stop_tokens`, `timeout_ms`, `resource_limits`, `context_reuse` (default `service_default`/`ServiceDefault`), `observation_profile` (default `full`).
- Existing `generate` now accepts `seed` and `stop_tokens` and passes them through `generate_with_controls`/`generate_from_tokens_with_controls`. It explicitly rejects bounded-only fields (`max_generated_tokens`, `max_prompt_tokens`, `timeout_ms`, `resource_limits`, non-default `context_reuse`, non-default `observation_profile`) with `event: "error", kind: "invalid_request"` so guards/timeouts are never silently ignored; clients must use `generate_bounded`.
- New `generate_bounded` command builds and validates a `BoundedGenerationRequest` from the request line:
  - requires exactly one of non-empty `prompt` or `prompt_tokens`;
  - uses `max_generated_tokens` when supplied, otherwise the existing `max_tokens` field (default 32);
  - maps temperature/top-k/top-p/seed/stop_tokens/max_prompt_tokens/timeout_ms/resource_limits/context_reuse/observation_profile;
  - streams `token` events through the bounded sink;
  - terminates with `done` for completed (includes text/token_ids/stats/full `bounded` report), `cancelled` for cancelled (includes partial text/tokens/bounded report), or `error` with `kind` set to the typed stop reason label and the full bounded report for timeout/resource_limit/sink_error/invalid/native/observation failures;
  - carries `id`, `successful`, and `request_elapsed_ns`; transport sink failure remains a fatal `ServiceServerError::Io` as in existing `generate`.
- New `release_mapping_pages` command invokes `InferenceService::release_resident_mapping_pages()` and returns `status` plus `mapping_residency` (or typed error event). This lets bounded service sessions use the existing provider-safe mapping page release operation before subsequent requests.
- Existing commands/events (`capabilities`, `status`, `bounded_cpu`, `gpu_execution`, `execution_policy`, `provider_safety`, `hybrid_pipeline`, `stage_*`, `memory`, `architecture`, `hierarchy`, `load`, `session`, `unload`, `generate`, `cancel`) keep their names and default behavior; `cancel` remains the shared cooperative flag and cancels an in-flight bounded request at the next checkpoint.
- `ServiceCapabilities.api_version` remains `8` (consistent with prior additive service extension precedent in N2-R); new fields/commands are additive and serde-defaulted. `GenerationControls` is re-exported from `ramforge-runtime`.

### 2.3 Service CLI prefix-reuse configuration

`crates/ramforge-cli/src/main.rs`:

- `ramforge serve` gains opt-in `--prefix-reuse` (default false), passed to `InferenceService::with_prefix_reuse`. This enables bounded `context_reuse=prefix_reuse` on dense CPU paths where the existing trim/fallback capability is available; hybrid models still fail closed/fall back per existing bounded/prefix contract, and no native partial-trim behavior is invented.

### 2.4 Source tests added (unexecuted)

- `service_server::tests::bounded_request_maps_service_fields_and_validates_exclusivity`
- `service_server::tests::legacy_generate_rejects_bounded_only_fields`
- extended `service_server::tests::request_defaults_are_bounded`
- existing `BoundedGenerationRequest`, `SessionCampaignRequestSpec` and test helper literals updated for the additive optional seed.

## 3. Boundaries, compatibility and explicit non-capabilities

- **Defaults preserved:** no seed → unchanged thread-local sampling; greedy → argmax; empty stop tokens → unchanged; legacy service `generate` without new fields behaves as before; existing bounded/session/continuous/batched/GPU/MoE admission, budgets, lifecycle, fail-closed behavior and provider/native pins are untouched.
- **Additive serialization:** new request/report/stats/session fields are serde-defaulted; existing JSON payloads without them continue to deserialize. No existing field or command was removed or renamed. Bounded report schema version remains 1.
- **Fail-closed boundary:** bounded-only request fields on legacy `generate` are rejected; invalid bounded shape/bounds are rejected before native decode via existing `BoundedGenerationRequest::validate`; no backend/strategy/thread fallback is introduced.
- **Not added / not claimed:** no concurrent/multi-request daemon, no queue/priority scheduler in `serve`, no `ExecutionSession` budget/policy protocol over JSON-lines, no network transport/auth, no string stop sequences or grammar, no repetition/frequency penalty/min-p sampling, no runtime prefetch/overlap/cache policy change, no native telemetry, no native/provider/Studio change, no GPU/model/hardware validation.
- **Seed scope:** a seed makes the RNG stream reproducible for one request on the existing sampler path; it is not a claim of cross-architecture/cross-backend/quantized bitwise logit equality or stable output across changed prompts/contexts/kernels. Greedy requests ignore the RNG; `sampling_seed` records the requested seed even when greedy. Batched/continuous requests retain their existing per-request seed semantics; speculative remains greedy-only.
- **Prefix reuse scope:** existing bounded prefix trim/fallback behavior is preserved; only service configuration exposure is added. Hybrid/recurrent state partial prefix reuse remains unsupported/not claimed.
- **Single model/context:** the service still owns one model/context and executes one request at a time; bounded requests still use the existing synchronous service contract.

## 4. Decisions, trade-offs and limitations

1. **Added a `GenerationControls` parameter instead of adding fields to `GenerationOptions`/`TokenGenerationOptions`.** This preserves Rust struct-literal/API compatibility across existing callers/tests/CLI/benchmarks and keeps legacy defaults explicit. Trade-off: callers wanting seed/stop control in Rust use the new `generate_with_controls`/`generate_from_tokens_with_controls` methods; the JSON-lines service exposes the fields directly.
2. **Rejected bounded-only fields on legacy `generate` rather than silently ignoring or auto-routing.** Trade-off: clients must choose the command whose contract they want; prevents timeout/resource guards from being silently dropped. Existing legacy requests using only legacy fields remain valid.
3. **Kept bounded generation single-request and its existing validation/observation machinery.** The implementation reuses `sampling_rng` only inside the existing bounded loop and does not weaken checkpoints/guards or add a second inference stack.
4. **No session-level JSON-lines budgets/queue in N4.0.** That would be a larger stateful protocol change and cannot be validated under the N4.0 no-execution boundary; this report records it as a future step.
5. **Validation gap is the primary limitation.** Because no compile/test/lint/format/runtime command was executed, the source diff and source tests are not compile-verified and no runtime behavior is experimentally verified in N4.0. A real compile/test/JSONL fixture pass is required before relying on this capability in production.

## 5. Unexecuted validation and future questions

**Status table**

| Check | Status in N4.0 | Planned future procedure |
|---|---|---|
| `cargo check --workspace --all-targets --offline --locked` | **NOT EXECUTED** | exit 0, no new warnings/errors |
| `cargo clippy --workspace --all-targets --offline --locked` | **NOT EXECUTED** | exit 0, no new warnings |
| `scripts/test.sh --workspace --offline --locked` | **NOT EXECUTED** | all suites pass, record exact counts |
| Focused `service_server`/`bounded_generation`/`session_campaign` tests | **NOT EXECUTED** | new unit tests pass |
| Fixture `bounded_generation_fixture*` / `execution_session_fixture*` | **NOT EXECUTED** | preserved lifecycle/guard/prefix tests pass; add seeded/stop checks |
| JSON-lines `generate_bounded`/`generate`/`release_mapping_pages` fixture protocol | **NOT EXECUTED** | deterministic seed/stop/timeout/resource/invalid/cancel/clean unload checks |
| `serve --prefix-reuse` dense CPU differential | **NOT EXECUTED** | reused tokens > 0, token parity, fail-closed when disabled |
| Native verifier/pin/artifact integrity | **NOT EXECUTED** | unchanged pins/manifest/artifacts |
| GPU/hardware/NemoChonk validation | **NOT EXECUTED / Deferred** | optional separately authorized exclusive-GPU campaign only; no requirement for N4.0 acceptance |

Exact future commands, expected results and a ready request set are recorded in:
- `evidence/validation-plan-unexecuted.txt`
- `evidence/future-validation-requests.jsonl`
- external `/home/neon/Documents/CODE LOCAL/forge/n4-0-evidence/verification/validation-not-executed.txt`

Future validation should answer: does the workspace compile with all struct literals updated and no new Clippy warnings? Do repeated same-seed non-greedy requests produce identical token IDs and `stats.sampling_seed`? Is the stop token excluded from output with `stop_reason=stop_token` on both legacy and bounded paths? Does `generate_bounded` preserve timeout/resource-limit/invalid-request/cancellation semantics and terminal event contract over JSON-lines? Does `release_mapping_pages` leave the context reusable? Does `--prefix-reuse` behave identically for dense CPU prefix reuse and reject explicit reuse when disabled? These remain open until executed in a separately authorized validation window.

## 6. Publication, integrity and Hub state

- **Implementation commit:** `00bab95d683c4b6d8c109b01ba10d530b57815cb` on top of public `086bb279b51768fc027bcae8acb1b6417710cb81` (no provider/native/Cargo lock changes).
- **Docs/evidence commit:** this report and companion documentation/evidence; public HEAD/publication record external (`n4-0-evidence/verification/publication.txt`).
- **Base synchronization:** public `main` was rechecked before implementation and before publication; if it advances during docs publication, rebase/merge normally without rewriting history and record final sync.
- **Hub:** RAMforge issue #57 (`N4.0 — Reproducible bounded request contract & local service exposure — RAMforge implementation/evidence`), Project #6 item `PVTI_lAHOBCifs84BwXpczhVpUMI` (status updated to Done after publication; Repository Scope RAMforge, Workstream Runtime, Priority High, Work Type Feature, Owner RAMforge). forgeCORE #20/#19 remain open and distinct; no new handoff.
- **Worktree/process integrity:** clean worktree and zero RAMforge processes after publication are recorded externally; no validation binaries were built or run in N4.0.

## 7. Recommended next step

1. **First, execute the unexecuted compile/test/JSONL fixture validation above** in a separately authorized window (no GPU requirement for acceptance). Fix any compile/lint/behavior issues before treating the capability as production-ready.
2. After validation, if continued runtime advancement is desired, the next generic limitation is a **bounded `ExecutionSession` lifecycle protocol over `serve --stdio`** (session policy/budget admission, exhaustion/rejection codes, reset/release reports) so JSON-lines clients can use the N3.2 session contract rather than only single-request guards; keep it separate from this implementation and preserve no-concurrency/single-model semantics unless a validated scheduler is designed.
