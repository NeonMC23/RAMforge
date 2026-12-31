# FC-PAGED-KV compile recovery, forgeCORE #25 correction and N5.0 integration recovery

**Date:** 2026-12-31  
**Scope:** cross-repository recovery across forgeCORE (compile correction and
CPU validation) and RAMforge (public pin adoption, integrated CPU validation
and N5.0 unblocking). Provider/native ownership preserved; no Studio changes;
no CUDA/GPU workloads or hardware validation.

## 1. Initial state

**forgeCORE canonical worktree** `/home/neon/Documents/CODE LOCAL/forge/forgeCORE`:
branch `main` at `33765e3244c8e33b4dc66cebc79a583768666c19` (a divergent local
R15 line), with a pre-existing unstaged modification to
`docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md` (129 insertions / 20
deletions) that was preserved untouched. Public `main` was
`5e805850d0e1eed7a5d6023e69f474b028791665` (FC-PAGED-KV-D08);
`git ls-remote` and local origin agreed. Remote `origin` is SSH
`git@github.com:NeonMC23/forgeCORE.git`; fetch/push used HTTPS with the
authenticated `gh` credential helper. An existing campaign worktree
`/var/tmp/forgecore-paged-d08` was clean at `5e80585`.

**RAMforge canonical worktree** `/home/neon/Documents/CODE LOCAL/forge/RAMforge`:
branch `main`, clean, local/origin/public `main` at
`7038c0e2e862dcbcceb270880d14dbbe63473776`; remote `origin`
`git@github.com:NeonMC23/RAMforge.git`; fetch/push via HTTPS. N5.0 scheduler
implementation was at `9d71a85` / integration fix `ef5fb7a`; forgeCORE pin was
`5e805850d0e1eed7a5d6023e69f474b028791665`, native prerequisite 16 patches /
30 files on `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` / manifest
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
Canonical `/home/neon/Documents/CODE LOCAL/forge/native` remained the old
14-patch build; CPU validation used the previously prepared separated
16-patch tree `/var/tmp/ramforge-native-n50-cpu16` without modifying native
sources or manifests.

## 2. forgeCORE root causes and correction

Public `5e80585` failed compilation in
`crates/forge-core/src/context/gpu_paged_kv.rs` with five library errors:

1. **E0521:** `map_paged_status` required `operation: &'static str`, but
   `validate_sequence_mirror` passes a borrowed `operation: &str`. The helper
   formats the label into owned `GpuError` strings, so the static bound was
   unnecessary.
2. **Four E0502 (two call sites, two field reads each):** the initial
   registered-block and active-sequence mismatch checks read
   `observation.<field>` inside `format!` arguments while also passing
   `&mut observation` to `record_mirror_issue`, overlapping mutable and
   immutable borrows. The field values must be copied before the mutable call;
   detail strings, first-detail-wins priority and `Inconsistent` verdict are
   preserved.

A concurrent forgeCORE session published `ba4c740` (B2 mirror-integrity
compile correction, including four unit tests for non-static operation labels,
registered-block/sequence mismatch details and coherent counts) and `b76b470`
(source-only evidence). That history was preserved and adopted as the base.
Our CPU validation then exposed additional all-target compile errors not
covered by the five library diagnostics:

- Two `E0277` errors in `gpu/expert.rs` tests because crate-private
  `PreparedExpertBindGroup` / `PreparedExpertUnbindGroup` lacked `Debug` for
  `expect_err` formatting.
- One `E0599` test assertion expecting a nonexistent `GpuError::NotBound`
  variant; the existing mapping is `GpuError::InvalidState("expert resource is
  not bound: ...")`. The test input also reused resource ID `182` with a new
  generation, tripping duplicate-ID validation before the intended
  stale-generation path; it now uses existing resource `181` with stale
  generation `2`.
- Two `E0599` errors in the new ignored ownership test:
  `context.synchronize().unwrap()` called `.unwrap()` on unit-returning
  `Context::synchronize`; both calls were corrected to `context.synchronize();`.

Follow-up commit `954bbb6` contains these fixes (including crate-private
`Debug` derives and the test corrections; no public API, native patch/ABI,
coordination, lease/retention/quarantine or byte-transaction safety behavior
changed). Documentation commit `10ed781` records executed CPU validation in the
existing issue #25 evidence report and updates current forgeCORE status
references. The native pin/patch series and manifest are unchanged.

## 3. forgeCORE validation (CPU only)

Commands used `FORGE_LLAMA_DIR=/var/tmp/ramforge-native-n50-cpu16`,
`FORGE_LLAMA_BUILD_DIR=build`, `LD_LIBRARY_PATH=<temp>/build/bin`,
`--offline --locked`.

- Baseline `cargo check --workspace --all-targets`: failed with the five library
  errors plus the three initial test-target errors above.
- Final `cargo check --workspace --all-targets`: **exit 0**.
- `cargo test -p forge-core --lib context::gpu_paged_kv::tests`: **4/0**;
  `gpu::expert::tests`: **14/0**;
  `--test gpu_paged_kv_cpu_contract`: **3/0**;
  `--test public_api_contract`: **6/0**.
- `cargo test -p forge-core --lib`: **215 passed / 0 failed / 5 ignored**
  (plus 14 nested child-process test invocations reported within the run).
- `cargo test --workspace`: **576 passed / 0 failed / 90 ignored across 61 test
  binaries** (74 result blocks including 13 nested child-process runs).
- `cargo clippy --workspace --all-targets`: **exit 0, 0 errors**, 11
  pre-existing warning lines (manual saturating arithmetic, large error
  variants, range loop); none introduced by the correction.
- `rustfmt --edition 2021 --config skip_children=true --check` on touched Rust
  files exit 0; `git diff --check` exit 0; `verify-native-pin.sh` exit 0;
  `check-docs.sh` exit 0 (809 links / 157 files, 0 missing);
  `check-fixtures.sh` exit 0 (5 fixtures OK).

**forgeCORE commits/public HEAD:** `ba4c740` (upstream B2 compile fix),
`b76b470` (upstream source-only evidence), `954bbb6` (all-target compile
fixes), `10ed781` (executed-validation evidence/docs); public `main` =
`10ed781afb45f712b7628a8b024ed6c9d2a79a70`; implementation worktree
`/var/tmp/forgecore-fc25-compile`, branch `fix/fc25-paged-kv-compile` clean.

## 4. RAMforge pin adoption and integrated validation

RAMforge adopted the exact public forgeCORE commit
`10ed781afb45f712b7628a8b024ed6c9d2a79a70` in commit `3c8a75c`:
`Cargo.toml` workspace `forge-core` rev; all three `Cargo.lock` source entries
(`forge-core`, `forge-staging`, `forge-sys`); `R12_4_FORGECORE_REV` in
`gpu_runtime.rs`; `EXPECTED_FORGECORE_REV` in
`forgecore_dependency_contract.rs`; and `scripts/verify-native-r124.sh`
comment. No local `[patch]` override or sibling path dependency exists; no
native source, manifest or patch change was made.

Validation against the real public Git dependency on the separated 16-patch
CPU native tree:

- `cargo check --workspace --all-targets --offline --locked`: **exit 0**.
- `cargo test -p ramforge-runtime --test forgecore_dependency_contract`:
  **3/0**, confirming pin/lock/no-patch/direct-dependency contracts and all
  paged-KV transaction contract constants.
- Focused runtime unit tests: `request_scheduler` **10/0**, `service_server`
  **12/0**, `execution_session` **2/0**, `bounded_generation` **14/0**,
  `session_campaign` **2/0**.
- `cargo build -p ramforge-cli --bin ramforge`: **exit 0**; binary SHA-256
  `6a2c4fb951318d65b06dc43b2a7be96194db6686e605dab2bfca2af354ab5e5e`.
- `cargo clippy --workspace --all-targets`: **exit 0, 0 errors**, 190 warning
  lines (pre-existing warning classes; includes upstream additions from the
  FC-PAGED-KV adoption; no new warnings from pin-only files).
- `env -u FORGE_TEST_MODEL bash scripts/test.sh --workspace --offline --locked`:
  **1,419 passed / 0 failed / 160 ignored across 48 suites** (up from 1,405
  N4 baseline / 1,417 N5 baseline due to added upstream/contract tests).
- Dense CPU fixture `pythia-70m.Q8_0.gguf` (SHA-256 `94788a58...`):
  `bounded_generation_fixture` **3/0**, `execution_session_fixture` **8/0**,
  `prefix_reuse_matches_fresh_generation` **1/0**,
  `service_cancellation_is_explicit` **1/0**.
- N5.0 JSON-lines scheduler harness: **100/100 assertions passed** (queue
  capacity/admission, FIFO/fair-share, identity/history, queue-wait/execution
  deadlines, queued/active cancellation, session budgets, shutdown/cleanup,
  busy-command rejection, direct/session restoration).
- N4.0/N4.1 JSON-lines regression: **124/124 assertions passed**.
- Native/pin integrity: `scripts/verify-native-r124.sh --root
  /var/tmp/ramforge-native-n50-cpu16 --skip-cuda` **exit 0** (pin
  `517de4be...`, 16 patches/30 files, manifest `68576294...`, source hashes,
  CPU libraries, 3 additive 0015/0016 symbols); forgeCORE
  `verify-native-pin.sh` also exit 0; canonical old 14-patch tree remains
  untouched and correctly fails the 16-patch verifier. `cargo tree` resolves
  all three forge crates to `10ed781...`.
- `git diff --check` exit 0; `sh -n scripts/verify-native-r124.sh` exit 0.
  `rustfmt --check` on `gpu_runtime.rs` passes; `forgecore_dependency_contract.rs`
  retains a pre-existing formatting diff unrelated to the one-line constant
  change (not reformatted).

**Remaining warnings/failures/limitations:** no test/build failures remain in
the integrated CPU baseline. Pre-existing warnings remain (forgeCORE 11
warning lines; RAMforge 190 Clippy warning lines; full-repo rustfmt drift
remains pre-existing). Canonical native tree is still 14-patch; a clean
canonical 16-patch rebuild and CUDA artifact digest verification remain
deferred. No CUDA/GPU workloads, NemoChonk/DeepSeek loads, benchmarks or
hardware fault injection were executed; no hardware-readiness claim is made.
N5.0 scheduler limits remain as documented (single active request, no
preemption/aging, fair-share cumulative lifetime work, JSON-line cooperative
polling, no multi-context).

## 5. Cross-repository coordination / Hub

- forgeCORE issue #25: corrected at `ba4c740`, all-target fixes at `954bbb6`,
  CPU validation recorded at `10ed781`; issue closed/updated after RAMforge
  adoption.
- RAMforge issue #61 / Project #6 item `PVTI_lAHOBCifs84BwXpczhVqV7A`:
  updated from Blocked to Review/Done only after integrated public pin
  adoption and required CPU validation; comment records `3c8a75c` plus final
  docs/public HEAD and N5 JSON-lines/workspace results.
- RAMforge issue #60: commented with corrected pin adoption and integrated CPU
  validation status; N5.0 unblock recorded.
- Final public HEADs, branch/worktree/remote state and publication timestamps
  are recorded externally in
  `/home/neon/Documents/CODE LOCAL/forge/fc25-recovery-evidence/verification/publication.txt`
  and `final-post-publish-integrity.txt`.

## 6. Next highest-value engineering step

Authorize and perform a clean canonical 16-patch native CPU/CUDA rebuild on a
separate campaign plan when GPU hardware is available, recording the actual
CUDA artifact digest and running the deferred RTX paged-KV/expert/byte-
transaction validation; keep that hardware milestone separate from this CPU
compile-recovery baseline. In parallel, continue the next RAMforge runtime
milestone on the now-clean integrated CPU baseline without expanding forgeCORE
scope until a concrete provider contract gap is documented.

## Evidence manifest

- Tracked: this report; `evidence/validation-summary.txt`; forgeCORE evidence
  `docs/evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md`.
- External `/home/neon/Documents/CODE LOCAL/forge/fc25-recovery-evidence/`:
  `forgecore/` logs (baseline, checks, Clippy, focused/lib/workspace tests,
  native pin/docs/fixtures), `ramforge/` logs (check, dependency contract,
  focused tests, build, Clippy, workspace, fixtures, JSON-lines, native
  verifier, hashes), `tools/` harnesses, `verification/` publication and final
  integrity records.
