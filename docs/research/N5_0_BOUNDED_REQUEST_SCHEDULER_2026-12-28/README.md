# N5.0 — Bounded Request Scheduler over the Local JSON-lines Service

**Date:** 2026-12-28
**Scope:** RAMforge-only. No forgeCORE/native modification, no Studio work, no network daemon/auth, no GPU/NemoChonk/DeepSeek/hardware runs.
**Selected limitation / evidence:** the validated N4.0/N4.1 local service (`409b1b6`) handled one request at a time synchronously. A client had no bounded way to submit multiple requests, set queue capacity, preserve request identity/lifecycle, order work fairly across sessions/clients, enforce queue-wait/execution deadlines, or cancel queued/active work while preserving session budgets. N5.0 adds a dedicated single-context bounded request scheduler rather than reusing `runtime_intel::scheduler::Scheduler` (which targets multi-sequence batching/continuous admission).

**Tracking:** RAMforge issue [#61](https://github.com/NeonMC23/RAMforge/issues/61); provider compile handoff forgeCORE issue [#25](https://github.com/NeonMC23/forgeCORE/issues/25); Project #6 item and final public HEAD recorded externally in the N5.0 publication/integrity records.

## 1. Scheduling architecture and policy

- New module `crates/ramforge-runtime/src/request_scheduler.rs` (re-exported from `lib.rs`). It owns only logical queue state, admission, deadlines, request identity and deterministic selection. Execution stays on existing `InferenceService::generate_bounded` / `ExecutionSession::execute_bounded` so bounded guards, budgets, cleanup and provider ownership are not duplicated.
- Configuration (`RequestSchedulerConfig`):
  - `policy`: `fair_share` (default) or `fifo`;
  - `max_queue`: default `16`, allowed `1..=4096` (counts **queued** waiting requests; the active request is not included);
  - `max_history`: default `64`, allowed `1..=4096` (retained terminal records; oldest finished terminal records are evicted and counted).
- `scheduler_configure` is accepted only while idle; partial fields update the current configuration, invalid bounds return `invalid_scheduler_config`, busy config returns `scheduler_busy` with current scheduler status.
- Request identity: process-local monotonic `request_id` starting at `1`; assigned only on admission, never reused, and a queue-full/invalid rejection does not consume an ID.
- Fairness group: `session:{session_id}:{fairness_key}` when session-scoped, otherwise `direct:{fairness_key}`; omitted or empty default key is `default`; custom keys are 1..=64 bytes without control characters.
- Policy selection while idle:
  - `fifo`: lowest `(submitted_at_ms, request_id)` — submission/FIFO order;
  - `fair_share` (default): lowest `(cumulative_served_work_units_for_group, submitted_at_ms, request_id)` — least-served group first, FIFO within a group. Served work is `1 + prompt_tokens + generated_tokens` from completed/rejected/failed bounded reports (minimum `1` when no report exists), updated at terminal completion including rejected session requests and cancelled/other terminal outcomes.
- Fairness/starvation limits: fair-share is work-conserving per fairness group, alternates groups with equal served work and prevents a busy group from permanently starving another queued group under normal completion; group accounting is cumulative for the scheduler lifetime (not decayed or reset by `scheduler_configure`/idle), so historical heavy users remain disadvantaged relative to new groups. FIFO can starve later requests behind continuous earlier submissions. Fairness is **not** real-time or preemptive: once a request is active it runs to completion/timeout/cancel before reselection. There is no aging, EDF/priority class, preemption, multi-model/multi-context parallelism, or cross-process fairness. Because queue capacity counts waiting requests and submissions are handled cooperatively between token emissions, a fast client can fill the queue before slow clients submit.

## 2. Protocol and compatibility changes

Additive JSON-lines fields on `LineRequest` (`request_id`, `fairness_key`, `max_queue_wait_ms`, `scheduler_policy`, `max_queue`, `max_history`) and commands:

| Command | Request | Response / events |
|---|---|---|
| `scheduler_configure` | optional `scheduler_policy` (`fifo`/`fair_share`), `max_queue`, `max_history` | `result` with `config` and `scheduler` status, or `scheduler_busy` / `invalid_scheduler_config` |
| `scheduler_status` | none | `result` with `active_session_id` and `scheduler` (`config`, `queued_count`, `active_request_id`, `retained_terminal_records`, `active`, `queued` summaries, `fairness_groups`, `counters`) |
| `scheduler_submit` | bounded request fields + optional `fairness_key`, `max_queue_wait_ms`, `session_id` when a session is active | immediate `result` with `scheduled:true`, `request_id`, `queue_depth`, `active_request_id`, `max_queue`, `policy`, full `request` record; errors `queue_full`, `invalid_request`, `session_active`, `invalid_session_id`, `no_active_session`, `internal_state` |
| `scheduler_request_status` | `request_id` | `result` with full `request` record, or `request_not_found` |
| `scheduler_cancel` | `request_id` | queued: `result` with `cancelled:true`, `cancel_requested:true`, `request` and an immediate `scheduler_terminal` event; active: `result` with `cancelled:false`, `cancel_requested:true`, state `cancelling`, plus cooperative cancellation; terminal/unknown: `request_already_terminal` / `request_not_found` |
| existing `cancel` | exact legacy line | remains global cooperative cancellation; result `cancelled:true`; also cancels active scheduler request |

- Streaming during a scheduled request uses async events: `scheduler_token` (`id:null`, `event`, `request_id`, `session_id`, `text`) and terminal `scheduler_terminal` (`id:null`, `event`, `request_id`, `session_id`, `state`, full `request` record including optional `bounded`/`session_record`/`rejection`, timing and terminal reason).
- Lifecycle states: `queued`, `running`, `cancelling`, and terminal `completed`, `cancelled`, `expired`, `timed_out`, `rejected`, `failed`.
  - queued record -> `running` on selection (queue wait recorded), or `cancelled` (`cancelled_while_queued`) / `expired` (`queue_wait_timeout`);
  - running -> `cancelling` on `scheduler_cancel`/`cancel`, then terminal `cancelled` (`cancel_requested`, or `service_shutdown` on stdin EOF/shutdown), `timed_out` (`execution_timeout`), `completed`, `rejected` (`session_rejected` / `execution_rejected`), or `failed` (`resource_limit`/bounded failure/lifecycle failure);
  - queued `max_queue_wait_ms` (>0) deadline is checked on control lines/polls and before selection; execution deadline uses existing bounded `timeout_ms` guards.
- Fail-closed bypass protection: whenever the scheduler has an active or queued request, every non-scheduler command except the legacy `cancel` line is rejected with `scheduler_busy` (including direct `generate`/`generate_bounded`, `load`/`unload`, session commands and `session_status`); responses include scheduler status/active session. Direct and session behavior is unchanged whenever the scheduler is idle. A session-scoped scheduler submission must carry the active `session_id`; direct-mode submission with a session ID fails `no_active_session`, and mismatched session IDs fail `invalid_session_id`.
- Session budgets: each scheduled session job executes through `ExecutionSession::execute_bounded`, so request limits, token budgets, duration limits and resource guards remain authoritative; session-budget rejection produces `rejected` with the typed session `rejection` and `bounded:null` without decode. Exhaustion remains recorded and is never reset by the scheduler.
- Shutdown/EOF: the reader thread delivers lines; while busy, control lines are serviced cooperatively via bounded polling (up to 64 lines per token callback / 64 before forcing one job) and stdin disconnect marks input closed, cancels active/queued work (`service_shutdown`) and drains terminal events before exit. Existing legacy synchronous execution uses blocking receive when idle.
- Error kinds added: `invalid_scheduler_config`, `scheduler_busy`, `queue_full`, `request_not_found`, `request_already_terminal`, plus existing `invalid_request`, `session_active`, `invalid_session_id`, `no_active_session`, `internal_state`.
- Compatibility: direct synchronous mode, N4.0 bounded request fields/`generate_bounded`/`release_mapping_pages`/`--prefix-reuse`, and N4.1 `session_*` protocol are unchanged when the scheduler is idle; all N4 JSON-lines checks pass in regression. No provider/native/Studio API change.

## 3. Executed validation (dense CPU baseline + integrated diagnostic)

**Dense CPU fixture:** `/home/neon/Documents/CODE LOCAL/forge/target/fixtures/pythia-70m.Q8_0.gguf` SHA-256 `94788a58bb81431b7058837ec2371c303edb20384b615f0afabfa81539294e0d`. No GPU/CUDA/NemoChonk/DeepSeek/hardware workloads were run.

### 3.1 N5.0 baseline tree (implementation `789d7bb` on N4-validated base `409b1b6`)

All commands used `FORGE_LLAMA_DIR=/home/neon/Documents/CODE LOCAL/forge/native`, `FORGE_LLAMA_BUILD_DIR=build`, `LD_LIBRARY_PATH=<native>/build/bin`, `--offline --locked`.

- `cargo build -p ramforge-cli --bin ramforge --offline --locked`: **EXIT 0**; binary SHA-256 `9af5169c6396208a92aeac8a9ee2ed1d5cc5ea15e9238a02c32575eb0e898218`.
- `cargo check --workspace --all-targets --offline --locked`: **EXIT 0**.
- `cargo clippy --workspace --all-targets --offline --locked`: **EXIT 0**, **0 errors**, **183 warning lines** (pre-existing warning classes; new scheduler errors handled with targeted allows/cleanup).
- Focused unit tests: `request_scheduler::tests` **10/0**, `service_server::tests` **12/0** (incl. new scheduler parsing/error-code tests), `execution_session::tests` **2/0**, `bounded_generation::tests` **14/0**, `session_campaign::tests` **2/0**.
- Workspace regression: **1,417 passed / 0 failed / 160 ignored across 48 suites**.
- Dense CPU fixture ignored suites: `bounded_generation_fixture` **3/0**, `execution_session_fixture` **8/0**, `prefix_reuse_matches_fresh_generation` **1/0**, `service_cancellation_is_explicit` **1/0**.
- JSON-lines N5.0 harness (`validate_n50.py all`): **100/100 assertions passed**. Coverage: default config/configure validation; bounded queue cap/admission rejection/no ID consumption; FIFO order/timestamps; fair-share rotation/starvation avoidance across `direct:*` groups; fair-share vs FIFO policy switch; `scheduler_status`/`request_status`/monotonic IDs; invalid request/fairness key/queue wait; busy configure/direct/session bypass rejection; queued queue-wait expiry; active and queued cancel; terminal/unknown cancel guards; execution timeout and resource-limit failure mapping; legacy `cancel`; session budgets (request limit, token oversize/remaining/exact exhaustion, duration limit), session scheduler rejections/exhaustion, cleanup and reload; history eviction; service shutdown terminal drain; direct mode restoration.
- N4.0/N4.1 regression harness: **124/124 assertions passed**.
- Scoped rustfmt clean on `request_scheduler.rs`/`service_server.rs`; full `cargo fmt --all -- --check` remains pre-existing drift; `git diff --check` exit 0; original native verifier at old 14-patch tree exit 0 on baseline.

### 3.2 Concurrent public main integration (`26a4970`) and external blocker

Public `main` advanced during N5.0 work from `409b1b6` to `26a4970` (FC-PAGED-KV consumer adoption pinning forgeCORE `5e80585` and 16 native patches). N5.0 was rebased cleanly (`9d71a85`) and one public-main RAMforge macro-hygiene compile bug (`clear_kv_or_fail!` in `inference_service.rs` capturing a definition-site `session`) was fixed in `ef5fb7a`.

**Clean integrated check is blocked by external forgeCORE `5e80585`:**
`cargo check --workspace --all-targets --offline --locked` (with a temporary 16-patch CPU native tree, because the canonical tree is still 14-patch) fails inside `forge-core` (`crates/forge-core/src/context/gpu_paged_kv.rs`) with 5 errors: one `E0521` (`&'static str` operation over-constrained) and four `E0502` (mutable/immutable `observation` field borrow overlap at lines 264/273). Public forgeCORE has no newer fix commit. This is documented as a separate handoff in forgeCORE issue [#25](https://github.com/NeonMC23/forgeCORE/issues/25) and `docs/handoff/FORGECORE_5E80585_COMPILE_FIX_HANDOFF_2026-12-28.md`; canonical forgeCORE/native trees were not modified.

**Temporary validation scaffolding (not committed / not a clean-dependency claim):**
- Fresh 16-patch CPU native tree `/var/tmp/ramforge-native-n50-cpu16`: full patch replay `verify-applied`/`verify-series` passed (16 patches / 30 files, manifest `68576294...`), CPU-only CMake build succeeded, `scripts/verify-native-r124.sh --root <temp> --skip-cuda` **exit 0** (patch hashes, source hashes, CPU libs, 3 additive symbols), libllama SHA-256 `55b1dd4200fb855d08332026fc2f595c5f86dc52593e91890ee35f63c7a8bfd4`. Canonical `/home/neon/Documents/CODE LOCAL/forge/native` remains old 14-patch untouched.
- Temporary local copy of forgeCORE `5e80585` with only the 5 compile fixes above (never committed/published): integrated `cargo check --workspace --all-targets` **EXIT 0**; diagnostic binary SHA-256 `82065247bfd51514569047571df7a848523e2155db09ea9f194e3af27ff383d8`; focused tests **10/12/2/14/2**; N5.0 JSON-lines **100/100**; N4.0/N4.1 **124/124**. A full integrated workspace test run hit `/tmp` tmpfs space exhaustion during test binary linking (not a test failure); workspace regression evidence remains the 1,417/0/160 baseline run.

### 3.3 Deferred hardware validation

**Deferred / Not tested:** CUDA/GPU workloads, NemoChonk/DeepSeek inference, hardware benchmarks, real-device queue latency/throughput, CUDA-linked integration, fault injection for provider shutdown/cleanup errors, long-duration soak/high-concurrency stress beyond the dense-fixture JSON-lines checks, and 16-patch CUDA artifact rebuild/digest verification. No performance, production or hardware readiness claim.

## 4. Commits, branch, worktree, remote and Hub

- Baseline public/local `main` at start: `409b1b6c8b3a86ba2c74e8d51d77c6447681894e` (N4 validation); public `main` later advanced to `26a4970ba77e8d5f57c65c29e6a790bfbc5fcc3d` (FC-PAGED-KV adoption).
- N5.0 implementation commit (pre-rebase validation tree): `789d7bb` — `feat(runtime): add bounded request scheduler to local service`.
- Rebased N5.0 commit: `9d71a85` — on top of `26a4970` (clean rebase).
- Integration fix: `ef5fb7a` — `fix(runtime): pass active session into bounded KV clear macro`.
- Docs/evidence commit and final public HEAD: recorded externally in `/home/neon/Documents/CODE LOCAL/forge/n5-validation-evidence/verification/publication.txt` and `final-post-publish-integrity.txt`.
- Branch/worktree/remote: local branch `main` in canonical worktree `/home/neon/Documents/CODE LOCAL/forge/RAMforge`; origin fetch/push via HTTPS (`https://github.com/NeonMC23/RAMforge.git`), tracking `origin/main`; no force-push or history rewrite. Publication used normal fast-forward after final fetch check.
- Hub: RAMforge issue #61 created for N5.0; forgeCORE issue #25 created for the external compile handoff; RAMforge issue #60 commented with the compile finding and RAMforge macro fix; Project #6 item/status and closing comments synchronized; final status recorded externally.
- External evidence root: `/home/neon/Documents/CODE LOCAL/forge/n5-validation-evidence/` (full logs, tools, baseline/blocker/diagnostic summaries, publication/integrity records).

## 5. Remaining gaps and next recommendation

1. **Resolve forgeCORE compile blocker** (separate provider handoff #25) and publish a forgeCORE patch/revision; then update the RAMforge pin in a separately scoped adoption and run clean `cargo check`/Clippy/workspace/fixture/N5+N4 JSON-lines validation on integrated `main`. Until then, **public `main` cannot compile cleanly with its pinned forgeCORE dependency**, and N5.0 integrated validation rests on the temporary diagnostic forgeCORE patch and temporary 16-patch CPU native tree.
2. Re-run N5.0 JSON-lines/fixture campaign after the forgeCORE/native pin repair and record clean evidence; verify 16-patch canonical native build/CUDA digest only under separate authorization.
3. Optional follow-on scheduler work (separate scope): aging/weighted fairness, client-side backpressure/streaming submit acknowledgment for high-concurrency clients, queue-wait cancellation while idle-blocking receive (currently expiry is evaluated on control lines/polls/selection), multi-session/multi-context scheduling, and throughput/latency measurements on authorized hardware. No such work was implemented in N5.0.

## Evidence manifest

- Tracked compact: this report; `evidence/baseline-and-integration.txt`; handoff `docs/handoff/FORGECORE_5E80585_COMPILE_FIX_HANDOFF_2026-12-28.md`.
- External full root `/home/neon/Documents/CODE LOCAL/forge/n5-validation-evidence/`: `verification/` logs (build, check, clippy, focused tests, workspace, fixtures, N5 JSON-lines, N4 regression, native verifier, fmt/diff, integrated clean-failure log, diagnostic integrated check/tests/harness, native 16-patch replay/build), `tools/` (`validate_n50.py`, `validate_n40_n41.py`), `baseline-and-integration.txt`, and post-publish `publication.txt` / `final-post-publish-integrity.txt`.


## 6. Post-publication resolution (2026-12-31)

The external forgeCORE `5e80585` compile blocker recorded in section 3.2 was
corrected publicly in forgeCORE issue #25 (`ba4c740` B2 status lifetime/borrow
fix; `954bbb6` follow-up all-target test compile fixes; executed CPU validation
evidence at public `10ed781afb45f712b7628a8b024ed6c9d2a79a70`). RAMforge adopted
that exact public revision in commit `3c8a75c` (`chore(deps): adopt forgeCORE
10ed781 compile recovery`), updating `Cargo.toml`, all three `Cargo.lock`
source entries, `R12_4_FORGECORE_REV`, `EXPECTED_FORGECORE_REV` and the verifier
header; no local patch or native modification was used.

Integrated validation against the real published dependency on the separated
16-patch CPU native tree (`/var/tmp/ramforge-native-n50-cpu16`; canonical
old 14-patch tree untouched):
- `cargo check --workspace --all-targets --offline --locked` **exit 0**;
  dependency contract test **3/0**;
- Clippy **exit 0, 0 errors**, 190 warning lines (pre-existing classes);
- workspace **1,419 passed / 0 failed / 160 ignored across 48 suites**;
- focused unit tests request_scheduler **10/0**, service_server **12/0**,
  execution_session **2/0**, bounded_generation **14/0**, session_campaign
  **2/0**;
- dense CPU fixture bounded **3/0**, session **8/0**, prefix reuse **1/0**,
  cancellation **1/0**;
- N5.0 JSON-lines harness **100/100** and N4.0/N4.1 regression **124/124**;
- 16-patch CPU native verifier **exit 0** (manifest `68576294...`, 3 additive
  symbols), `cargo tree` resolves forge-core/forge-staging/forge-sys to
  `10ed781...`; `git diff --check` exit 0.
- Full details/evidence: `docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/README.md`
  and external `/home/neon/Documents/CODE LOCAL/forge/fc25-recovery-evidence/`.

N5.0 is unblocked on the integrated public CPU baseline; Hub issue #61 /
Project #6 item `PVTI_lAHOBCifs84BwXpczhVqV7A` and forgeCORE issue #25 are
updated after publication. GPU/CUDA/NemoChonk/DeepSeek/hardware validation
remains deferred/not tested.
