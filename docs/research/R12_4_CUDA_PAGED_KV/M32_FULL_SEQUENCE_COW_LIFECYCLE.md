# R12.4 M3.2 — Full-sequence GPU paged-KV COW execution and lifecycle

Date: 2026-12-18. Repository: RAMforge. Branch: `main`.

Status: **implemented and automatically validated for the documented scope**
(real RTX 3050 Qwen2.5-1.5B-Instruct Q4_0 F16 evidence). This campaign extends
RAMforge-owned integration over the existing pinned forgeCORE R14 public APIs;
it does not modify forgeCORE, RAMforge Studio, the dependency pin, native CUDA
code or the root Forge repository. Manual validation: **NOT TESTED** (all
hardware evidence below is automated real-GPU testing; no interactive manual
run was performed or requested).

## 1. Starting point and technical audit

Mission start HEAD observed on `main`:
`d887f7f3d425f347923637ec9c7187c100020812` (clean RAMforge checkout matching
GitHub `main`). Dependency pin and public contract were unchanged:

- forgeCORE R14 `52dd15a949915c27042aa3f603487ee4bf8dffba`
  (`CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`,
  `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1`);
- native baseline `native-r1211` (llama.cpp/ggml `v0.5.0` @
  `7fe450e19305b828c199d602c23a8337aaa1f03b`, unchanged 12-patch/29-file
  series); CPU `libllama.so.0.5.0` SHA-256 `2ecd6269c94a5b8441b59818e39697a407551998fd292bf577dd959208e65a1b`
  and CUDA `libggml-cuda.so.0.25.1` SHA-256
  `64c614ddb7d64d018861fc3d6efe36383e2643d6ba6d51a57217736c430cb192`;
- primary hardware/model: NVIDIA GeForce RTX 3050 Laptop GPU (CUDA device 0,
  4 GiB class; 3790 MiB free reported at initialization), local
  Qwen2.5-1.5B-Instruct Q4_0 GGUF (`1,066,227,232` bytes), F16 KV,
  `block_tokens=3`, `context=64`, full CUDA paged-KV placement.
- No forgeCORE or Studio source, docs, branches, issues or commits were
  modified during the campaign.

Audit findings:

1. M3/M3.1 already supplied the safe manager mechanics for deferred-release
   completion, native D2D copy, sequence fork/shared ownership, transactional
   COW preparation, automatic pre-write COW on decode and read-only COW-aware
   admission. Those mechanics were not reimplemented.
2. Real-model evidence was narrow: one fork, one single-token auto-COW decode
   and single-token source parity. Full-sequence multi-token/multi-chunk
   execution on source and multiple forks, multi-block COW, fork-of-fork mixed
   ownership, ownership destruction orders and isolated failure cleanup were
   not validated.
3. RAMforge lacked an explicit service/manager **sequence unload** operation
   separate from normal finish (free-pool retention) and cancel/failure release;
   `sequences_unloaded_total` did not exist.
4. `InferenceService::cuda_paged_kv_finish_sequence` recorded a pending-release
   drain failure as an operational error but still returned `Ok(report)`,
   which could look like a clean completion while accounting remained pending.
5. Operational visibility exposed shared block snapshots and native shared
   observations, but not per-sequence shared/private block counts or aggregate
   shared/private mapped pool counts, and replies did not report the
   sequence's shared/private ownership split.

## 2. Implementation changes

### 2.1 Explicit sequence unload

- `CudaPagedKvManager::unload_sequence(session, sequence)` unbinds the exact
  sequence, releases its unique blocks through the existing forgeCORE R14
  completion/rollback path, leaves blocks still owned by sibling forks mapped
  and charged, drains pending releases, and increments
  `CudaPagedKvPoolCounters::sequences_unloaded_total`.
- `InferenceService::cuda_paged_kv_unload_sequence(sequence)` exposes that
  lifecycle operation with the same validation and escalation behavior as
  cancel (local invalid-sequence errors are recorded; runtime-level/unresolved
  release failures escalate the operational state rather than reporting clean
  unload).
- Normal finish still retains blocks in the bounded free pool per policy;
  cancel/failure still physically releases without returning failed-path blocks
  to the reusable pool.

### 2.2 Pending-release drain failure propagation on finish

`InferenceService::cuda_paged_kv_finish_sequence` now escalates a
pending-release drain failure (instead of only recording and returning `Ok`),
consistent with cancel/unload. The unbind has already happened at that point,
so the error explicitly reports that accounting may be incomplete.

### 2.3 Additive ownership diagnostics (no parallel telemetry)

All additions are bounded fields on existing structs with serde defaults for
older JSON readers:

- `CudaPagedKvSequenceSnapshot::{shared_block_count, private_block_count}`;
- `CudaPagedKvSequenceReply::{shared_block_count, private_block_count}` (from
  the sequence snapshot);
- `CudaPagedKvPoolCounts::{shared_mapped_blocks, private_mapped_blocks}`;
- `CudaPagedKvPoolCounters::sequences_unloaded_total`.

Existing snapshot fields (`blocks[].owners/shared/state`, sequence
`logical_mapping`, native shared-block resources, pending-release report,
counters, consistency check, budget snapshots) remain unchanged and are
cross-checked against the new counts in validation.

## 3. Stable identifiers and acceptance criteria

| ID | Acceptance criterion | Result |
|---|---|---|
| **M3.2-A** Full-sequence fork decode | A committed shared prefix is forked; source and fork(s) execute multiple decode iterations with multi-token chunks across page/capacity boundaries; outputs match independent contiguous behavior within documented adaptive tolerance/top-10 overlap and match a standalone paged-KV run within `1e-3`; writes on one sequence never alter sibling/source outputs. | **Verified** on RTX 3050 Qwen2.5-1.5B Q4_0 F16 (four interleaved chunked iterations per sequence; exact ownership/COW/budget assertions on every chunk). |
| **M3.2-B** Multiple forks and ownership transitions | Multiple forks share committed prefix blocks, a fork of a mixed private/shared fork shares its current mapping, every touched shared block COWs before mutation, untouched prefix blocks stay shared, written destination blocks become private to their writer, and owners/refcounts/generations remain consistent. | **Verified** (two-level forks, multi-block COW in one preparation, mixed shared/private fork, owner set transitions and native `sequence_refs` checked). |
| **M3.2-C** Lifecycle, release and failure behavior | Normal finish, explicit cancel, explicit unload, fork destruction in different orders (source first, fork-middle, fork-of-fork last), deferred release with an active native operation lease, repeated slot reuse, and decode failure after COW preparation all preserve sibling state and release/retain blocks exactly per owner/completion/quiescence rules. | **Verified** for automated real-GPU and direct-manager scenarios; unresolved lease keeps blocks `pending-release`, charged and non-reusable until lease drop + exact `Destroyed` drain. Hardware asynchronous copy failure and forgeCORE `Failed` completion injection remain validation gaps (no public hook). |
| **M3.2-D** Admission/budget consistency | COW-aware admission remains read-only (no reservations on preflight/rejection), accounts for multi-block COW demand (`cow_blocks_required`, separate logical growth, planned physical demand/bytes), rejects with COW-specific code when spare capacity is insufficient, and the manager/budget boundary revalidates actual allocation; successful path reconciles budget to `blocks * block_bytes`. | **Verified** (multi-block COW preflight accepted at 2 spare blocks; rejected with `cow_spare_capacity_insufficient` when one spare is filled; budget deltas asserted per decode; zero residue after cleanup). |
| **M3.2-E** Operational visibility | Diagnostics expose shared/private sequence and pool counts, pending-release reports, shared-block native resources, cleanup outcomes and budget reconciliation without parallel telemetry. | **Verified** (reply/snapshot/pool-count fields checked against live blocks and native shared observations in every decode and lifecycle stage). |
| **M3.2-V** Regression preservation | Workspace check/clippy/tests, CUDA paged-KV M1/M2/M3/M3.1 suites, R11.6, R11.7 and CLI read-only status remain green with unchanged forgeCORE/Studio. | **Verified** (results in §5). |

## 4. Validation scenarios and methodology

New suite: `crates/ramforge-runtime/tests/cuda_paged_kv_m32_real.rs`
(4 ignored real-GPU tests; all require the local model/CUDA build/RTX 3050).

### 4.1 Numerical baseline methodology and tolerances

- **Contiguous baseline:** real `InferenceService` contiguous-KV probe with
  `FlashAttentionMode::Disabled` (same prompt tokenization and reference
  token stream); an enabled-flash contiguous baseline supplies the measured
  spread. Allowed max absolute logit difference is
  `1.5 * baseline_spread + 0.25`, the M1/M2 methodology; top-10 overlap must be
  at least 8. If paged vs contiguous argmax differs, the baseline choice must
  remain in the actual top-10 and the actual top-vs-baseline-choice logit
  margin must be within the same tolerance (near-tie kernel reorder allowed;
  arbitrary divergence is not). This explicitly does **not** claim strict
  logit parity between paged attention and contiguous attention.
- **Standalone paged baseline:** a second paged-KV service with no forks and no
  COW executes the identical token paths with identical chunking. Every chunk
  output of source/forked paths must match this same-kernel independent run
  within **`1e-3`**, validating that COW copies and retention preserve
  full-sequence values.
- **Behavioral isolation:** source and fork use distinct continuation token
  streams; final logits must diverge (`> 1e-2`), while each sequence continues
  to track its own baseline through interleaved writes by the others.

### 4.2 Test scenarios

1. `cuda_paged_kv_m32_full_sequence_fork_decode_isolation_and_baselines`
   - Begin source with a committed prompt and two spare allocated blocks
     (multi-block table); decode a 2–4 token committed prefix extension.
   - Fork seq1 and seq2 from seq0; verify both share all source table blocks
     and native shared observations.
   - Interleave multi-token chunks (sizes 1–3) for four decode iterations on
     the source and both forks across page/capacity boundaries (including a
     16-token total context trajectory); on every decode assert:
     - exact logical blocks needing COW from live snapshot;
     - destination COW copies/bytes/counters deltas equal
       `expected_blocks * block_bytes`, one preparation only when changed;
     - old block owners lose only the writer, new destination is mapped,
       private and owned by the writer; untouched blocks remain identical;
     - budget delta equals `(new_logical_blocks + COW_blocks) * block_bytes`;
     - per-sequence shared/private counts equal reply fields and live block
       scan; pool shared/private counts equal live mapped scan; native shared
       block observations have matching `resource_id/generation` and
       `sequence_refs == owners.len()`;
     - consistency check is `ok`.
   - Finish sequences in order fork1 → source → fork2: shared prefix blocks
     stay retained for remaining owners then release on the final finish;
     cleanup completes with zero budget/blocks/sequences.
   - Run standalone paged baselines for each of the three paths, reusing slot
     0 via explicit unload, and compare every chunk within `1e-3`.

2. `cuda_paged_kv_m32_multiple_forks_unload_and_repeated_lifecycle`
   - Begin seq0 with two preallocated blocks; fork seq1 and seq2 from seq0;
     decode on seq1 to COW one shared block; fork seq3 from the mixed
     private/shared seq1.
   - Finish seq0 first (retains shared blocks for remaining owners); cancel
     seq1 (retains blocks still owned by seq2/seq3); explicitly unload seq2
     (physically releases its unique block while retaining one shared block);
     verify seq3 remains mapped with two private blocks, consistent, and
     decodes without further COW.
   - Finish seq3 to bounded free pool, reuse its blocks for a new sequence on
     slot 2 (assignment/reuse counters, mapping valid, decode works), then
     unload it releasing both blocks; assert `sequences_unloaded_total == 2`,
     cancelled/completed counters separate, zero budget/blocks/sequences and
     clean cleanup.

3. `cuda_paged_kv_m32_multiblock_admission_failure_cleanup_isolation`
   - Begin seq0 capacity 6 (two blocks), fork seq1 and seq2.
   - Preflight a 4-token continuation spanning both shared blocks: accepted with
     `logical_blocks_required=2, logical_new_blocks=0, cow_blocks_required=2,
     planned_physical_new_blocks=2, new_blocks_required=2` and no reservation.
   - Reserve one spare block (budget half full): preflight rejects with
     `cow_spare_capacity_insufficient`, `cow_blocks_required=2`,
     `available_bytes_at_evaluation=block_bytes`; release restores capacity.
   - Decode on seq1 with `[valid_token, u32::MAX]`: admission passes, automatic
     COW copies two shared blocks, native batch validation fails; sequence 1 is
     isolated/cancelled, COW destinations are released, original blocks remain
     shared between seq0 and seq2, budget returns to 2 blocks, consistency `ok`,
     operational state remains `Ready`, no boundary rejection recorded.
   - Source seq0 COWs one shared block and decodes successfully; seq2 remains
     valid/shared owner of one block and private owner of the other; then
     finish source and cancel seq2; cleanup completes zero residue.

4. `cuda_paged_kv_m32_shared_fork_deferred_release_and_lease_quiescence`
   - Direct manager: create seq0 with two blocks (3 committed tokens after
     real decode), fork seq1 and seq2; acquire one native operation lease over
     both shared blocks; finish source first, cancel seq1, unload seq2 last.
   - Both blocks enter `pending-release` with exact completions
     `release_requested=true, destroyed=false, outstanding_operations>=1`,
     remain charged (`budget.used_bytes == 2*block_bytes`,
     `pending_release_bytes == 2*block_bytes`), cannot be re-released
     (`BlockInUse`), cannot be reused (fresh reserve gets another block), and
     bounded wait times out (`PendingReleaseTimeout`).
   - Drop lease; exact completion drain finalizes both blocks, budget and pending
     bytes return to zero, snapshot is empty/clean; cleanup succeeds and native
     runtime stats report zero owned bytes/in-flight operations.

## 5. Validation commands and results

Environment: forgeCORE R14 `52dd15a949915c27042aa3f603487ee4bf8dffba`,
`native-r1211` CUDA build, local Qwen2.5-1.5B-Instruct Q4_0 model, RTX 3050.
The tiny-qwen2moe fixture path was supplied for the existing M3/M2 fixture
test; DeepSeek-Coder-V2-Lite was supplied for the preserved R11.7 MoE test.

| Command | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | exit 0; pre-existing warnings only |
| `cargo clippy --workspace --all-targets --locked` | exit 0; no warnings in new/changed M3.2 code; pre-existing workspace warnings remain |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | **1255 passed, 0 failed, 119 ignored** |
| `cargo test --workspace --locked --lib --tests` (default parallel) | **1255 passed, 0 failed, 119 ignored** |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m32_real --locked -- --ignored --nocapture --test-threads=1` | **4 passed, 0 failed** (14.04 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m3_real --locked -- --ignored --nocapture --test-threads=1` | **6 passed, 0 failed** (6.68 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1` | **13 passed, 0 failed** (24.16 s; tiny-qwen2moe fixture executed) |
| `cargo test -p ramforge-cli --test cuda_paged_status --locked -- --ignored --nocapture --test-threads=1` | **1 passed, 0 failed** (0.52 s) |
| `cargo test -p ramforge-runtime --test native_kv_state_real --locked -- --ignored --nocapture --test-threads=1` (R11.6, Qwen) | **3 passed, 0 failed** (8.94 s; split logit diff `0e0`) |
| `cargo test -p ramforge-runtime --test native_streaming_execution_real --locked -- --ignored --nocapture --test-threads=1` (R11.7, DeepSeek MoE) | **1 passed, 0 failed** (29.26 s; budget returns to 0) |

Records:
`results/m32_rtx3050_tests.log` and `results/m32_cpu_tests_summary.log`.

## 6. Failure-injection coverage, limitations and non-claims

- **Covered deterministically:** decode failure after successful automatic
  multi-block COW preparation (invalid token) with sequence-local isolation,
  destination cleanup and sibling/source preservation; pending-release timeout,
  double-release rejection, non-reuse and exact completion finalization under a
  live native operation lease; M3's existing native sync/COW failure rollback
  and stale placeholder/cell rejection tests remain green.
- **Not injectable through the current public forgeCORE contract:** hardware
  asynchronous D2D copy failure and a native `Failed` release-completion state.
  RAMforge handles `Failed` completions by surfacing an error and retaining the
  reservation rather than finalizing, but this path remains reviewed-only
  without a public injection hook. The new finish-sequence drain-error
  escalation is verified by code path review and existing error semantics, not
  by a forged native `Failed` completion.
- **Scope non-claims:** COW remains synchronous with targeted waits; no async
  COW commit scheduling, in-flight CUDA kernel cancellation, host-staged copy
  fallback, quantized KV, MLA/SWA/PLE/multi-position attention, mixed CPU/CUDA
  paged placement, `Send + Sync` handle claim, arbitrary-model/hardware
  validation or performance claim is made. Native model/context/compute VRAM
  remains outside RAMforge's `DeviceMemoryBudget`; the ledger covers only
  RAMforge-owned paged-KV blocks.
- **Real-model scope:** Qwen2.5-1.5B-Instruct Q4_0 F16, RTX 3050, block size 3
  and context 64. The evidence is multiple-token/multi-fork/full-sequence for
  this scenario, not exhaustive model/architecture/context-length coverage.
- **Manual validation: NOT TESTED.** Automated RTX 3050 runs above are the only
  hardware validation evidence.
- No forgeCORE, Studio or root Forge changes; no new native patches or
  dependency changes; the forgeCORE R14 pin remains
  `52dd15a949915c27042aa3f603487ee4bf8dffba`.
