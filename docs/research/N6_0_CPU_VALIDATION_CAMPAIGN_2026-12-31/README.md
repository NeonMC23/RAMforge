# N6.0 CPU Validation Campaign — Session Checkpoints, Restore and Context Branching

**Date:** 2026-12-31  
**Repository:** RAMforge (`NeonMC23/RAMforge`) only.  
**Scope:** authorized CPU-only validation of N6.0 bounded session checkpoints/restore/context branching, plus N4.0/N4.1/N5.0 regression and native CPU provenance checks. No CUDA/GPU, real-model NemoChonk/DeepSeek, hardware benchmark/fault injection, forgeCORE/Studio changes, or canonical native modification.

**Starting state:** branch `main`, clean, local/origin/public HEAD
`4d019269d48f9797586c0c3af42c7cb790358241`; forgeCORE pin
`10ed781afb45f712b7628a8b024ed6c9d2a79a70` (Cargo.toml + 3 Cargo.lock entries);
remote `origin` `git@github.com:NeonMC23/RAMforge.git` (fetch/push via HTTPS).

**Native provenance (verified, unchanged):** separated CPU tree
`/var/tmp/ramforge-native-n50-cpu16`: upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, 30 changed files, 16-patch series
`verify-applied`/`verify-series` both PASS, manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`,
`include/llama.h` SHA-256
`8056ea7c256c4ffb3a4e134064b4cec1cd2486e1740f1a9a386133549140651f`,
`libllama.so.1.2.0` SHA-256
`55b1dd4200fb855d08332026fc2f595c5f86dc52593e91890ee35f63c7a8bfd4`.
Canonical native tree was not modified or rebuilt.

**Dense CPU fixture:** `/home/neon/Documents/CODE LOCAL/forge/target/fixtures/pythia-70m.Q8_0.gguf`,
SHA-256 `94788a58bb81431b7058837ec2371c303edb20384f615f0afabfa81539294e0d`.
No model downloads or unrelated machine changes.

## 1. Validation fix commit

During validation, additional fail-closed regression coverage/testability
helpers were added (no runtime behavior weakening):
- `execution_session.rs`: extracted `checkpoint_context_mismatch` and
  `checkpoint_restore_failure_lifecycle` helpers used by `restore_checkpoint`;
  unit test for incompatible context key and ready/failed failure lifecycle.
- `inference_service.rs`: unit test for prefix-reuse/provider-paged-KV
  unsupported reasons, and an ignored dense-CPU test that commits a corrupt
  native snapshot into the bounded cache and verifies restore fails, clears
  the reusable prefix, increments `restores_failed`, releases its lease and
  keeps accounting coherent.

Commit `cb68a22` `fix(runtime): harden and cover checkpoint fail-closed guards`.
No fixture/protocol assertion was weakened. No functional N6.0 defect was
found in the core lifecycle; one harness-only issue (hard-coded `session_id=1`
after a second monotonic `session_open`) was corrected in the validation tool,
and the new corrupt-import test passes.

## 2. Commands and results (all executed on final source state)

Environment: `FORGE_LLAMA_DIR=/var/tmp/ramforge-native-n50-cpu16`,
`FORGE_LLAMA_BUILD_DIR=build`, `LD_LIBRARY_PATH=<tree>/build/bin`,
`FORGE_TEST_MODEL=<pythia fixture>` for fixture commands; `--offline --locked`.

| Command | Result |
|---|---|
| `cargo check --workspace --all-targets --offline --locked` | **EXIT 0**; only pre-existing warnings (`cuda_paged_kv.rs` unused import, `preflight.rs` unused mut, `ramforge-core` unused optional deps) |
| `cargo clippy --workspace --all-targets --offline --locked` | **EXIT 0, 0 errors**, 190 warning lines (same pre-existing warning classes/count as pre-N6 baseline) |
| `cargo test -p ramforge-runtime --lib native_kv_state::tests --offline --locked` | **9 passed / 0 failed** |
| `cargo test -p ramforge-runtime --lib execution_session::tests --offline --locked` | **4 passed / 0 failed** |
| `cargo test -p ramforge-runtime --lib service_server::tests --offline --locked` | **13 passed / 0 failed** |
| `cargo test -p ramforge-runtime --lib request_scheduler::tests --offline --locked` | **10 passed / 0 failed** |
| `cargo test -p ramforge-runtime --test forgecore_dependency_contract --offline --locked` | **3 passed / 0 failed** |
| `env -u FORGE_TEST_MODEL bash scripts/test.sh --workspace --offline --locked` | **EXIT 0; 1,424 passed / 0 failed / 161 ignored across 48 suites** |
| `cargo test -p ramforge-runtime --test inference_service_real bounded_generation_fixture --offline --locked -- --ignored` | **3 passed / 0 failed** |
| `... execution_session_fixture ...` | **8 passed / 0 failed** |
| `... prefix_reuse_matches_fresh_generation ...` | **1 passed / 0 failed** |
| `... service_cancellation_is_explicit ...` | **1 passed / 0 failed** |
| `cargo test -p ramforge-runtime --lib inference_service::tests::native_kv_checkpoint_corrupt_import_failure_clears_prefix_and_accounts_failure --offline --locked -- --ignored` | **1 passed / 0 failed** (corrupt state magic, prefix cleared, `restores_failed=2`, leases 0, accounting ok) |
| `bash scripts/verify-native-r124.sh --root /var/tmp/ramforge-native-n50-cpu16 --skip-cuda` | **EXIT 0** (pin/patch/hash/CPU libs/3 additive symbols) |
| `git diff --check` | **EXIT 0** |
| scoped `rustfmt --edition 2021 --config skip_children=true --check` | `execution_session.rs`, `native_kv_state.rs`, `service_server.rs`, `session_campaign.rs`, `tests/inference_service_real.rs`: **exit 0**. `inference_service.rs`: exit 1 with **12 pre-existing** diff sections (none in N6 additions; our one added-line diff was fixed). `lib.rs`: exit 1 with **42 pre-existing** module-order formatting sections unrelated to N6. |

Binary built from final source: `target/debug/ramforge` SHA-256
`5c6b920a6009a39a2442cce0e8b9aa8e2dbf48d740c4ad9c43754b005aa8c32e`.

## 3. N6.0 checkpoint / restore / branching JSON-lines campaign

Harness: `/home/neon/Documents/CODE LOCAL/forge/n6-0-validation-evidence/tools/validate_n60.py`
against `ramforge serve --stdio --prefix-reuse` with the dense CPU fixture and
structured JSON-lines assertions (not exit-code-only). Result: **105/105
assertions passed** (basic 39, eviction/capacity/accounting 27, negative/busy/
cancel 39).

**Lifecycle/branching verified:**
- `session_open` accepted opt-in checkpoint cache with `allow_prefix_reuse`;
  the initial `session_request` established reusable KV.
- `session_checkpoint_create` returned monotonic `checkpoint_id`, exact
  resident `tokens == prompt_tokens + token_ids[..continuation_tokens_decoded]`
  (9 tokens for 6-token prompt + generated `[5,6,6,6]` with 3 continuation
  decodes — final sampled token excluded), `token_count=9`, `bytes=110876`,
  `budget.used_bytes == bytes`, cache `entries=1`, context key and ready state.
- `session_checkpoint_list` verified active resident token count, entry
  identity/tokens/unpinned metadata, cache accounting `ok=true`, issues `[]`.
- `session_reset_context` succeeded and cleared active resident token tracking
  (`active_kv_tokens=null`).
- `session_checkpoint_restore` after reset succeeded: restored 9 tokens /
  110876 bytes, `context_reset_performed=false`, restored context key equal,
  cache lease pinned then released (`active_leases=0`, `peak_active_leases>=1`,
  `restores_succeeded=1`).
- Branch A (`checkpoint tokens + [101,102]`, greedy max 3) reported
  `prefix_reused_tokens=9` and token IDs/text equal to a fresh direct
  `full_kv_reset` baseline.
- Second restore in ready state succeeded; Branch B
  (`checkpoint tokens + [301,302]`, greedy max 3) reported
  `prefix_reused_tokens=9` and token IDs/text equal to its fresh full-reset
  baseline.
- A request with explicit `context_reuse=full_kv_reset` after restore reported
  `prefix_reused_tokens=0` and identical deterministic output, documenting that
  explicit full reset clears restored prefix.
- `session_checkpoint_release` freed 110876 bytes, set cache entries 0,
  budget used 0, explicit releases 1, without altering live context; subsequent
  restore/release/unknown id returned `checkpoint_not_found`.
- New checkpoint after release received monotonic id 2; `session_complete`
  returned `cleanup_ok=true`, `checkpoint_cleanup.success=true`,
  `shutdown_complete=true`, entries/bytes released and budget 0; snapshot
  recorded cleanup; old session checkpoint list rejected `no_active_session`.
- Second session `session_cancel` cleanup likewise released cached snapshot/
  budget and rejected old-session restore (`no_active_session`).

**Eviction / capacity / accounting verified:**
- LRU `max_entries=1`: creating second checkpoint evicted unpinned first
  (`evictions=1`, `evicted_bytes>=bytes1`, entries=1, accounting ok); evicted ID
  restore returned `checkpoint_not_found`; retained ID restored; cleanup
  released one entry.
- `reject` policy `max_entries=1`: second checkpoint rejected
  `checkpoint_capacity_exceeded`, `capacity_rejections=1`, existing entry
  retained; after explicit release second checkpoint admitted; cleanup clean.
- Tiny `max_snapshot_bytes=1024`: create rejected
  `checkpoint_snapshot_too_large`, entries 0, cleanup clean.
- `min_prefix_tokens=4` with one-token prompt/max 1 generated token: create
  rejected `checkpoint_prefix_too_short`, cleanup clean.

**Negative / unsupported / busy verified:**
- No `checkpoint_cache`: create/list/restore/release all rejected
  `checkpoint_unsupported`; normal session request/cleanup unchanged.
- `checkpoint_cache` with `full_kv_reset_per_request` and invalid cache config
  (`max_entries=0`) rejected `invalid_session_policy` leaving direct mode.
- Missing `checkpoint_id` restore/release rejected `invalid_request`.
- Missing gateway: `session_checkpoint_restore` with missing ID after cancel
  rejected `no_active_session`.
- Service prefix reuse disabled with allow-prefix-reuse session policy rejected
  `session_open_failed`; failed session cleanup succeeded.
- Scheduler busy: while long scheduled job active and while second job queued,
  create/list/restore/release all rejected `scheduler_busy`; queued/active jobs
  cancelled with terminals; scheduler idle restored checkpoint list/session
  request/create behavior; cancelled job did not produce checkpointable KV.
- Context-key mismatch guard verified by unit test
  `checkpoint_context_mismatch_and_restore_failure_lifecycle_are_fail_closed`
  (equal keys accepted; ctx=256 vs 512 rejected `checkpoint_incompatible`).
  Through the single-session service protocol this invariant is defensive:
  session cache is session-owned and context geometry is fixed for a session.
- Provider-owned CUDA paged-KV rejection verified at CPU-testable service
  contract level by
  `native_kv_checkpoint_unsupported_reasons_cover_prefix_reuse_and_provider_paged_kv`:
  provider paged-KV config yields `checkpoint_unsupported` reason; no GPU
  workload/attachment was executed.
- Import failure verified by corrupt-snapshot native CPU test: `import_seq_state`
  fails with wrong state magic, service clears prefix (not reusable), records
  `restores_failed`, releases lease/accounting. Forced clear-failure
  fault-injection and cross-session mismatch remain unexercised (clear-failure
  branch source-reviewed; session-local cache/preconditions make protocol-level
  mismatch unreachable).

## 4. Regression campaigns

- N5.0 JSON-lines scheduler regression: **100/100 assertions passed**
  (queue capacity/admission, FIFO/fair-share, IDs/history, deadlines,
  queued/active cancellation, session budgets, shutdown/cleanup, busy
  protection, direct/session restoration).
- N4.0/N4.1 JSON-lines regression: **124/124 assertions passed** (bounded
  generation/seed/stop/timeout/resource/prefix reuse, session lifecycle,
  budgets/history, reset/release, cancellation/complete/cancel cleanup,
  session_active bypass protection/direct restoration).
- Workspace and fixture suites above passed; no legacy regression observed.

## 5. Warnings / limitations

- No validation failures remain for the authorized CPU scope.
- Pre-existing warnings remain: `cuda_paged_kv.rs` unused import,
  `execution_intel/preflight.rs` unused mut, `ramforge-core` unused optional
  deps; Clippy 190 warning lines / 0 errors (unchanged from baseline).
- Pre-existing full-file rustfmt drift remains in `inference_service.rs` (12
  sections) and `lib.rs` (42 sections); all other N6-touched files are clean;
  no N6-added formatting diff remains.
- N6 checkpoints remain process-local, session-owned contiguous-KV host-RAM
  snapshots; no durable files/cross-process resume/multi-context concurrency.
- Forced native KV clear-failure fault injection was not performed; corrupt
  snapshot import failure was exercised and fail-closed lifecycle guard unit
  tested.
- **GPU/CUDA, RTX 3050, NemoChonk/DeepSeek, hardware benchmarks/fault injection,
  and canonical 16-patch native rebuild/CUDA digest remain Deferred / Not
  tested.** CPU validation is not hardware validation.

## 6. Evidence, commits and publication

- Validation fix commit: `cb68a22` `fix(runtime): harden and cover checkpoint fail-closed guards`.
- Validation report/evidence commit and final public HEAD are recorded
  externally in `/home/neon/Documents/CODE LOCAL/forge/n6-0-validation-evidence/verification/publication.txt`
  and `final-post-publish-integrity.txt`.
- Full external logs/tools: `/home/neon/Documents/CODE LOCAL/forge/n6-0-validation-evidence/`
  (`verification/final2-*` final runs, `tools/validate_n60.py`, `validate_n50.py`,
  `validate_n40_n41.py`; earlier `final-*` and harness-fix failure log retained).
- Hub: issue #62 updated with executed results and closed; Project #6 item
  `PVTI_lAHOBCifs84BwXpczhW6TRM` moved to **Done** only after all required CPU
  validation passed.
