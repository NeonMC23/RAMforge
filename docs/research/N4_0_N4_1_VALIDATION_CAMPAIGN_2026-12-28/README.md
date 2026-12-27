# N4.0 + N4.1 Validation Campaign

**Date:** 2026-12-28
**Repository:** `NeonMC23/RAMforge` only.
**Scope:** compile/static validation, N4.0 bounded request contract validation, N4.1 bounded ExecutionSession JSON-lines protocol validation, dense CPU fixture/workspace regression and integrity checks. No runtime feature expansion; no forgeCORE/native changes; no GPU/NemoChonk/DeepSeek/hardware benchmarks and no interruption of user workloads.

**Baseline:** published public/local `main` `a99b349dba12a6176b72d9b958e7c63deb1b320b` (N4.0 implementation `00bab95d683c4b6d8c109b01ba10d530b57815cb`, N4.0 docs `9d834918fe891beb229dd8d5b57ec6f85bfd6fa8`; N4.1 implementation `1190397bfbb071e68a3e1ba9565784f3ad4a89bd`, N4.1 docs/public `a99b349...`).
**Validation fix commit:** `441a3e5eeaee5b9fcdd721d367dd1f6e8c5ef7a3` — `fix(runtime): correct N4.1 session lookup borrowing and cleanup verification coverage`.
**Docs/evidence publication:** this report, tracked compact evidence, addenda/status updates in N4.0/N4.1 reports, `docs/SERVICE_PROTOCOL.md`, docs index/roadmap/README updates; final public HEAD and integrity are recorded externally in `n4-validation-evidence/verification/publication.txt` and `final-post-publish-integrity.txt`.

**Provider/native baseline (unchanged):** forgeCORE `fce6ffce74214aef90be996d4854395aaf85ca02`; native `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`; reference CUDA artifact `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`; `Cargo.toml`/`Cargo.lock` unchanged (SHA-256 recorded in evidence). `scripts/verify-native-r124.sh --skip-cuda` exit 0. forgeCORE #20/#19 remain open; no new handoff.

**Official validation binary:** `target/debug/ramforge` SHA-256 `2912bc4eb92a9647040dcc44b81eedf0d26ea63d11469c0b655e2ddc9e2792ed` built from the validation-fix tree (debug build). Fixture `pythia-70m.Q8_0.gguf` SHA-256 `94788a58bb81431b7058837ec2371c303edb20384b615f0afabfa81539294e0d`.

## 1. Exact baseline/HEAD, branch, worktree and remote state

At mission start:
- branch `main`; local HEAD = origin/main tracking = public `main` = `a99b349dba12a6176b72d9b958e7c63deb1b320b`; clean worktree; `origin` URL `git@github.com:NeonMC23/RAMforge.git` (publication used HTTPS with authenticated gh credential helper).
- No unrelated worktree changes; only N4.0/N4.1-touched runtime files were modified during validation.

Final state after validation fix/docs publication is recorded externally (local/origin/public HEAD, branch, clean worktree, zero processes) and in completion report.

## 2. Commands actually executed and results

All commands used canonical native CPU build `FORGE_LLAMA_DIR=/home/neon/Documents/CODE LOCAL/forge/native`, `FORGE_LLAMA_BUILD_DIR=build`, `LD_LIBRARY_PATH=<native>/build/bin`, `--offline --locked`. Fixture tests used `FORGE_TEST_MODEL=/home/neon/Documents/CODE LOCAL/forge/target/fixtures/pythia-70m.Q8_0.gguf` (dense CPU fixture, not NemoChonk/DeepSeek/GPU).

1. `cargo check --workspace --all-targets --offline --locked`
   - **Initial run:** FAILED `E0499` in `crates/ramforge-runtime/src/service_server.rs` `lookup_session` (first mutable borrow returned for `Found`; second mutable borrow pattern for `InvalidId`). This was a genuine N4.1 compile defect.
   - **After fix:** **EXIT 0**; existing warnings only (`execution_intel/preflight.rs` pre-existing `unused_mut`, `ramforge-core` unused optional deps).
2. `cargo clippy --workspace --all-targets --offline --locked`
   - **EXIT 0**; **0 errors**; 191 warning lines initially, **184 warning lines** after targeted cleanup (109 inference_service, 10 ramforge-cli, 5 gpu_operational, 4 service_server, etc.; pre-existing warning classes/ServiceServerError size warnings). No new N4.1 borrow/type/lint errors.
3. `cargo build -p ramforge-cli --bin ramforge --offline --locked`
   - **EXIT 0**; binary SHA-256 above.
4. Focused unit tests (`cargo test -p ramforge-runtime --lib <filter> --offline --locked`):
   - `service_server::tests`: **10 passed / 0 failed** (includes new cleanup verification negative-residual test).
   - `execution_session::tests`: **2 passed / 0 failed**.
   - `bounded_generation::tests`: **14 passed / 0 failed**.
   - `session_campaign::tests`: **2 passed / 0 failed**.
5. Workspace regression: `env -u FORGE_TEST_MODEL bash scripts/test.sh --workspace --offline --locked`
   - **EXIT 0**; **1,405 passed / 0 failed / 160 ignored across 48 suites**.
6. Dense CPU fixture tests (`cargo test -p ramforge-runtime --test inference_service_real <filter> --offline --locked -- --ignored`):
   - `bounded_generation_fixture`: **3 passed / 0 failed**.
   - `execution_session_fixture`: **8 passed / 0 failed**.
   - `prefix_reuse_matches_fresh_generation`: **1 passed / 0 failed**.
   - `service_cancellation_is_explicit`: **1 passed / 0 failed**.
7. JSON-lines validation (`python3 /tmp/opencode/validate_n40_n41.py all` using `serve --stdio` with dense CPU fixture, recorded external `tools/validate_n40_n41.py`): **124 assertions passed / 0 failed** (N4.0 37, N4.1 87). Covered streaming events, failure paths, budgets, cleanup, bypass prevention and direct restoration.
8. Formatting:
   - `rustfmt --edition 2021 --config skip_children=true --check` on all N4.0/N4.1-touched runtime files (`service_server.rs`, `execution_session.rs`, `inference_service.rs`, `bounded_generation.rs`, `session_campaign.rs`, `n3_campaign.rs`): **all clean after formatting**.
   - Full `cargo fmt --all -- --check`: **EXIT 1**, 1,064 pre-existing diff sections / 15,592 lines (mostly `ramforge-cli/src/main.rs` legacy soak helpers, `lib.rs` module ordering, and other unrelated files). Pre-existing drift; not introduced by N4.0/N4.1. `crates/ramforge-cli/src/main.rs` still has pre-existing unrelated formatting drift; `lib.rs` module ordering drift pre-existing.
   - `git diff --check`: **EXIT 0**.
9. Native/provider integrity: `FORGE_LLAMA_DIR=<native> bash scripts/verify-native-r124.sh --skip-cuda`
   - **EXIT 0**; native pin `517de4be...`, 14-patch/30-file series, source hashes and CPU libraries verified unchanged.
10. Model/hardware boundary: **no GPU workloads, no NemoChonk or DeepSeek loads, no CUDA/hardware benchmarks, no user workload interruption**. No `nvidia-smi`/GPU workload was run.

## 3. N4.0 validation results

All executed on the dense CPU fixture via direct JSON-lines `generate`/`generate_bounded` (plus workspace/fixture regression). **PASS — 37 JSON-lines assertions**:

- **Same-seed non-greedy reproducibility / reported seed:** legacy `generate` with `temperature=0.7, top_k=8, seed=42` repeated produced identical token IDs `[247, 2201, 5054, 1612]`; `stats.sampling_seed=42`; default sampling seed `null`. `generate_bounded` `seed=123` repeated produced identical `[352, 15, 187, 187]`, `bounded.seed=123`, `generation.stats.sampling_seed=123`.
- **Stop-token exclusion and typed stop reason:** legacy text, legacy explicit tokens, and bounded requests with a baseline-derived second-token stop token produced only tokens before the stop token (`[253]` for text; `[253, 253]` for explicit-token baseline `[253,253,1072,1039]` stop `1072`; bounded same) and `stop_reason="stop_token"`; no stop token emitted.
- **Bounded validation and prompt/token exclusivity:** both `prompt` and `prompt_tokens`, neither, `max_generated_tokens=0`, `timeout_ms=0` all returned `event:error, kind:invalid_request`.
- **Timeout, cancellation, resource-limit behavior:** impossible prefill timeout returned `kind:timeout`, `bounded.outcome=timed_out`; cooperative cancel line after first stream token returned `event:cancelled`, `bounded.outcome=cancelled`, service remained usable; `max_anonymous_bytes=1` returned `kind:resource_limit`, `bounded.outcome=resource_limit`, `context_disposition=unchanged`, service ready.
- **Complete bounded reports/context:** `done` included `text`, `token_ids`, `stats`, full `bounded` report; report echoed `seed`, `requested_context_reuse`, `outcome`, `stop_tokens`, observations/emission summary; top-level text/tokens matched report; generation succeeded after failure paths.
- **Mapping-page release and reuse:** `release_mapping_pages` returned `event:result` with `status.state=ready` and `mapping_residency`; immediately following bounded generation succeeded.
- **Prefix reuse enabled/disabled:** with `serve --prefix-reuse`, a shared-prefix `context_reuse=prefix_reuse` bounded request reported `prefix_reused_tokens=5` and completed; without flag, explicit `prefix_reuse` returned `kind:invalid_request`, `bounded.stop_reason=invalid_request`. Existing fixture `prefix_reuse_matches_fresh_generation` passed.
- **Legacy bounded-only field rejection:** `generate` with `timeout_ms` or `resource_limits` returned `kind:invalid_request` without decode.
- Existing bounded fixture suite 3/3 passed including context-length stop, mid-decode resource guard, invalid input/context disposition and prompt-processing timeout.

## 4. N4.1 validation results

All executed via JSON-lines `session_*` commands on dense CPU fixture plus existing session fixture suite. **PASS — 87 JSON-lines assertions** + fixture 8/8:

- **`session_open` / policy validation / identity:** invalid `max_requests=0` and `4097` returned `invalid_session_policy` without consuming direct service; supplied `session_id` returned `invalid_request`; valid open returned monotonic `session_id=1` with `state=ready/healthy`, full snapshot and initial budget; duplicate open returned `session_active`; after complete/cancel, new open returned sequential IDs `2` then `3`; old IDs rejected (`no_active_session` or `invalid_session_id` when a new session is active); unsupported `allow_prefix_reuse` on prefix-disabled service returned `session_open_failed` with snapshot/budget and active failed session; prefix-enabled `allow_prefix_reuse` succeeded.
- **`session_status` / budget reporting:** missing `session_id` returned `missing_session_id`; unknown ID returned `invalid_session_id` with active id, snapshot and budget; valid status returned snapshot/budget; remaining request/token/duration values updated after accepted requests; duration expiry reported remaining 0 and next request exhausted `time_limit`.
- **`session_request` streaming/terminal reports:** token events carried `session_id`; accepted completion returned `done` with `accepted:true`, sequence, record, bounded report, budget, state/health; same-seed reproducibility within session (`[13,253,581,342]`); request-level timeout returned `error kind:timeout accepted:true state_after:ready`; request-level resource limit returned `error kind:resource_limit accepted:true unchanged context`; request-level failures recorded counters and session remained usable/cleanup-able.
- **Budget enforcement/exhaustion:** `max_requests=2` exhausted with `reason=request_limit`, remaining 0, third request rejected `session_rejected` code `exhausted` with no tokens; rejected reset/release returned `invalid_session_transition`; token budget `4`: oversized request rejected pre-decode `token_budget` without consuming budget, subsequent 3 accepted remaining 1, next 2 rejected `token_budget`, exact remaining 1 accepted → exhausted `token_budget`/remaining 0; duration ms=1 after sleep exhausts `time_limit`; resource policy `max_file_backed_resident_bytes=1048576` opened with zero baseline, first request completed and session exhausted `resource_limit` with detail, further requests rejected; exhaustion never reset by status/reset/release.
- **Session request validation/rejections:** invalid prompt/tokens shape returned `invalid_request` and did not increment attempts; failed-open session requests rejected `session_rejected` code `failed`; exhausted/oversubscribed rejections included typed `rejection.code`.
- **Reset/release transitions:** `session_reset_context` on ready succeeded with `report.success=true`, context_create_count increment, new context id; `session_release_mapping_pages` on ready succeeded and retained ready state; reset/release in exhausted/failed states rejected `invalid_session_transition` with snapshot/budget.
- **Cooperative cancellation:** in-flight `session_request` (after first token) with exact `{"command":"cancel"}` returned `cancelled`, `accepted:true`, session_id, cancelled bounded report, accepted_requests=1; session status showed `cancelled_requests=1`, state ready; follow-up request succeeded sequence 2.
- **`session_complete` / `session_cancel` / cleanup / restoration:** both returned `event:result` with `terminal_reason` (`completed`/`cancelled`), `cleanup_ok:true`, unload report `state_after=terminated`, `errors=[]`, model/session/tokenizer absent after unload, mapping_after zero/absent; direct mode restored terminated and old ID rejected; direct `load` restored ready and direct `generate_bounded` worked; new `session_open` on terminated service reloaded with next monotonic ID. Cleanup verification helper unit test covers errors, model/session/tokenizer residual, mapping_count/mapped_bytes residual and non-terminated state false cases.
- **Bypass prevention / compatibility while active:** all mutating direct commands (`generate`, `generate_bounded`, `load`, `session`, `unload`, `stage_prepare`, `stage_commit`, `stage_abort`, `release_mapping_pages`) returned `session_active` with active ID/state/budget; read-only `status`/`capabilities` still returned result; no budget bypass occurred.
- Existing `execution_session_fixture` suite **8/8 passed** (sustained lifecycle/context reuse, budgets/reuse/rejection/open failures, performance profile/mapping skip/time-limit exhaustion/thread & observation profile matrix/sustained workload matrix/hybrid pipeline lifecycle).

## 5. Regression and integrity results

- Workspace **1,405 passed / 0 failed / 160 ignored** (48 suites), including all prior N3.x/FC-ASYNC/legacy tests. No legacy regressions observed.
- Direct mode remained compatible before session open and after session cleanup/reload; fixture bounded/session suites preserved prior behavior; top-level direct `generate`/`generate_bounded`/mapping release/prefix-reuse tests passed.
- Only N4.0/N4.1 runtime files (`execution_session.rs`, `service_server.rs`) differed from baseline; `Cargo.toml`/`Cargo.lock` SHA-256 unchanged from baseline (`00849e5c...`, `6d8d46dc...`); native verifier exit 0 with pins/manifest/source hashes unchanged; fixture hash unchanged; no forgeCORE/native/Studio edits; no RAMforge processes left after tests.
- No hardware-dependent checks executed; GPU/CUDA state untouched.

## 6. Fixes and commits

Validation fix commit `441a3e5eeaee5b9fcdd721d367dd1f6e8c5ef7a3`:
1. **Genuine N4.1 compile defect fixed:** `lookup_session` combined duplicate `Some(ServerOwner::Session(active))` match arms into one arm with `if active.session_id == session_id { Found(active) } else { InvalidId { ...owned snapshot/budget... } }`, resolving `E0499` without changing semantics or introducing broad refactoring.
2. **Formatting:** scoped rustfmt applied to `service_server.rs` and `execution_session.rs` (the only touched files with formatting diffs).
3. **Clippy cleanup:** targeted internal `#[allow]` attributes for pre-existing large error/enum classes on new internal helpers and removed a redundant closure; no behavior change.
4. **Focused regression coverage:** added `session_cleanup_verification_detects_errors_and_residual_state` unit test covering clean vs residual/error unload reports.

No other validation failures were found; no expectations were weakened and no unrelated tests or subsystems were changed.

## 7. GPU/hardware validation still deferred

**Deferred / Not tested:** all CUDA/GPU workload execution, NemoChonk/DeepSeek real-model inference, CUDA fixture/hardware suites, GPU memory/lifecycle/residency/placement validation, hardware benchmarks, N3.9 working-set-first A/B, and native GPU artifact validation beyond CPU-only verifier. No GPU readiness, output parity, throughput, lifecycle hardware or production readiness claim is inferred from CPU/dense-fixture tests. User workloads were not interrupted or asked to release VRAM.

## 8. Remaining production-readiness gaps

- N4.0/N4.1 are now compile-verified and validated on dense CPU fixture + JSON-lines + workspace, but **not hardware/GPU validated** and not exercised on production model sizes/architectures or NemoChonk/DeepSeek.
- Actual provider/native cleanup failure and residual-state injection (as opposed to successful cleanup reports and verification-helper unit cases) remains **not hardware/fault-injected**; cleanup failure reporting path not forced through a real provider failure in this campaign.
- Full repository formatting remains non-clean due extensive pre-existing drift (`cargo fmt --all -- --check` exits 1); scoped touched runtime files are clean. Clippy retains pre-existing warning classes (184 lines / 0 errors).
- Session protocol remains single-active-session, synchronous, non-persistent, no queue/preemption/network/auth; no concurrent session/request stress, long-duration soak, or cross-process resume validation.
- No performance/throughput/quality claim for N4.0/N4.1; tests are correctness/contract checks only.

## 9. Recommended next capability campaign

First optionally schedule a separately authorized exclusive-GPU validation campaign for N4.x session/bounded protocol on representative GPU model(s) if hardware validation is desired (without interrupting user workloads); otherwise, the next generic capability candidate after this validated baseline is **bounded single-context request queueing/scheduling or explicit session checkpoint/resume/context-branch integration over provider-owned native state**, each requiring its own design/lifecycle/failure validation before expansion. Keep forgeCORE/native ownership unchanged unless a concrete provider contract gap is identified and documented as a separate handoff.

## Evidence manifest

- Tracked compact: this report `README.md`; `evidence/validation-summary.txt`; `evidence/baseline-and-fix.txt`.
- External full root `/home/neon/Documents/CODE LOCAL/forge/n4-validation-evidence/`: `verification/cargo-check.txt`, `clippy.txt`, `workspace-tests.txt`, `focused-tests.txt`, `bounded-fixture-tests.txt`, `session-fixture-tests.txt`, `prefix-reuse-fixture.txt`, `cancellation-fixture.txt`, `jsonl-protocol-validation.txt`, `native-verify.txt`, `fmt-all-check.txt`, `build-cli.txt`, `tools/validate_n40_n41.py`, `baseline-and-fix.txt`, and later `verification/publication.txt` / `final-post-publish-integrity.txt` / `tracked-artifact-hashes.txt`.
