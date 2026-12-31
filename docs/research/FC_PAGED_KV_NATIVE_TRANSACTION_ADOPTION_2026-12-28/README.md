# FC-PAGED-KV native transactional contract adoption (2026-12-28)

**Status:** **implemented in source; validation NOT EXECUTED** by explicit
mission direction. No compilation, build, native patch replay, test, benchmark,
model load, inference, GPU/hardware or verification script was run for this
campaign. Only non-build static checks (`rustfmt --edition 2021 --check` on
touched Rust files, which parsed successfully but reported existing/formatting
diffs; `git diff --check`; `sh -n` on edited shell scripts) were run. Manual
validation **NOT TESTED**. Evidence class: source inspection of published
forgeCORE contracts and RAMforge integration changes only.

**RAMforge baseline:** public `main`
`409b1b6c8b3a86ba2c74e8d51d77c6447681894e` (N4.0/N4.1 validation records).
**Tracking:** RAMforge issue [#60](https://github.com/NeonMC23/RAMforge/issues/60),
Forge Engineering Hub Project #6 item
`PVTI_lAHOBCifs84BwXpczhVqFs8` Status **Review** (Repository Scope RAMforge,
Workstream Memory, Priority High, Work Type Feature, Owner RAMforge, Roadmap
Milestone `FC-PAGED-KV Adoption`).
**Branch/worktree:** `campaign/paged-kv-native-transaction-adoption` /
`/var/tmp/ramforge-fc-paged-adoption`.
**Dependency pin:** `forge-core` git rev
`5e805850d0e1eed7a5d6023e69f474b028791665` (was
`fce6ffce74214aef90be996d4854395aaf85ca02`), package `forge-core`, canonical
`https://github.com/NeonMC23/forgeCORE.git`, no path `[patch]` override.

**Native prerequisite:** upstream llama.cpp/ggml `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`; forgeCORE **16 patches / 30
changed files** (patches 0001–0016), manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`
(was 14 patches / 30 files, manifest
`c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`).
Patch 0015 adds atomic populated model-level GPU paged-KV fork; patch 0016
adds atomic model-level expert group bind/replace/unbind. The existing native
tree at `/home/neon/Documents/CODE LOCAL/forge/native` is still the old
14-patch tree and **was not rebuilt or modified**.

## 1. Published provider contracts inspected

Inspected in the published forgeCORE worktree at `5e80585`:

- **FC-PAGED-FORK-01 / B1** (`CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION =
  1`): `Context::gpu_paged_kv_fork_sequence` is one native transaction that
  shares block tables/refcounts, copies cell/position membership and commits
  source/destination mirrors atomically. The placeholder bind +
  `Memory::copy_seq` workaround is obsolete and prohibited for populated forks.
- **FC-PAGED-KV-B2** (`PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`):
  while a model-level GPU paged-KV session is active,
  `MemoryMutationPolicy::ProviderOwnedPagedKv` fails closed generic
  `Memory` mutations (`clear` no-ops and records a rejection; `try_clear` and
  all other mutators return typed errors), legacy host paged-KV mutators and
  generic state import/export. Provider operations and observations validate
  native/mirror coherence; decode-owned committed-token lag
  (`mirror <= native`) is bounded and reconciled by provider fork/COW and
  explicit `gpu_paged_kv_sync_mirror`.
- **FC-PAGED-KV-B3** (additive native patch 0016,
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`):
  `gpu_expert_bind_group` / `gpu_expert_unbind_group` use single native group
  transactions (`llama_context_stream_bind_expert_group` /
  `llama_context_stream_unbind_expert_group`), staging Rust plans and failing
  closed on post-native commit/outcome mismatch. Callback
  `GpuExpertDemandExecution` exposes the same atomic group bind/unbind APIs.
- **FC-PAGED-KV-D08** (`CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`,
  `GpuOperationSafetyState::FailedRolledBack`): provider direct copy and COW
  stage device-local destination K/V pre-images before writes, restore dirty
  destination ranges after a failure only when commit quiescence and
  restoration are proven, and expose `FailedRolledBack` (no retention/latch)
  versus `FailedRetained` + `ProcessRestart` (retained leases/preimages,
  quarantine/latch) in `GpuPagedKvCopyOperation::safety()`. Runtime D2D
  accounting includes pre-image/restoration traffic; payload
  `bytes_copied`/`copied_blocks` accounting is unchanged.

## 2. RAMforge integration implemented (source only)

### 2.1 Pin, lockfile, native verifier and contract checks

- Updated `Cargo.toml` `forge-core` rev, all three `Cargo.lock` forgeCORE
  source entries (`forge-core`, `forge-staging`, `forge-sys`),
  `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`,
  `crates/ramforge-runtime/src/gpu_runtime.rs` (`R12_4_FORGECORE_REV` plus
  additive patch-count/changed-file/manifest constants) and
  `scripts/verify-native-r124.sh` for the 16-patch / 30-file manifest,
  updated applied `include/llama.h`, `src/llama-context.cpp`,
  `src/llama-context.h`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h`,
  `src/llama-memory.h`, `src/llama-model.cpp`, `src/llama-model.h` hashes,
  and additive libllama fork/group symbols.
- Added a contract test asserting all four provider contract versions equal 1
  and `FailedRolledBack != FailedRetained`.
- The verifier's default CUDA artifact digest is explicitly documented as the
  previously validated reference carried forward because patches 0015/0016
  change no `ggml-cuda` source; an authorized clean 16-patch rebuild must
  record/verify the actual digest (`--expected-sha256`).

### 2.2 Native populated fork; obsolete workaround removed

- `CudaPagedKvManager::fork_sequence` now calls provider
  `gpu_paged_kv_fork_sequence` directly as one transaction, validates the
  returned destination generation/block table/committed count, updates
  manager source committed-token bookkeeping from the authoritative provider
  result, and mirrors block ownership + destination sequence state
  infallibly after native success.
- Removed `sync_native_sequence_state`, placeholder bind/rollback helpers,
  and `ForgeCoreSession::copy_kv_sequence` (`Memory::copy_seq`). No generic
  cell-metadata copy, generic cell-range removal or placeholder generation
  path remains for paged-KV forks.
- Provider fork reconciles source committed-token lag internally; RAMforge
  does not rebind/advance source generations before fork or COW.

### 2.3 Generic memory/state mutation guards and provider mirror coherence

- `ForgeCoreSession` now exposes `memory_mutation_integrity`,
  `provider_owned_paged_kv_active`, fallible `try_clear_kv`,
  `gpu_paged_kv_mirror_integrity`, `gpu_paged_kv_sync_mirror` and
  `gpu_paged_kv_safety_observation`.
- `try_clear_kv`, `remove_kv_range`, `state_size`, `seq_state_size`,
  `export_seq_state` and `import_seq_state` check provider mutation policy
  before entering generic `Memory`/state I/O and return a typed State error
  while provider-owned paged-KV is active. `clear_kv()` keeps its existing
  signature but delegates to the guarded fallible path.
- All generic contiguous-KV service mutation paths now use fallible
  `try_clear_kv` and fail closed on clear failure; internal `session.clear_kv`
  calls were removed. Sequence/batched/continuous probes, bounded/contiguous
  token generation, speculative generation, contiguous logit probe and
  native KV state snapshot/restore reject provider-owned paged-KV before any
  generic mutation. `ForgeCoreContinuousEngine::release_sequence` also
  refuses generic range removal while paged-KV is active.
- `CudaPagedKvManager` exposes provider mirror integrity and explicit
  `sync_provider_mirror` (which also reconciles manager committed-token
  bookkeeping from authoritative native observations); normal fork/COW flows
  rely on provider-internal reconciliation only. Snapshots now include
  optional `provider_mirror_integrity` and `provider_mutation_integrity`
  observations. Service APIs expose mirror integrity/sync and mutation
  integrity; snapshots/diagnostics surface the provider coherence facts.

### 2.4 Atomic expert-group operations and safety propagation

- Model-level external expert bind/replace/unbind already routed through
  `ForgeCoreSession::gpu_expert_bind_group`/`gpu_expert_unbind_group`; error
  paths now map provider safety/`FailedRetained` to a typed
  `CudaExternalExpertError::ProviderQuarantined` with the provider safety
  summary, and external snapshots include optional `provider_safety`.
- Callback CUDA dynamic-expert cleanup (`CudaDynamicExpertHandler`) no longer
  issues per-resource `unbind_expert_buffer` calls. It groups bound resources
  by tensor and calls provider `unbind_expert_group` once per tensor with the
  current binding generation before releasing unbound resources; a failed
  group unbind retains resources for fail-closed retry/cleanup. Dynamic
  evidence snapshots include optional `provider_safety`.

### 2.5 Transactional copy/COW safety outcomes

- `CudaPagedKvError` adds `FailedRolledBack` and `FailedRetained` variants;
  copy/COW reports add optional `operation_safety` snapshots
  (`provider_state`, rolled-back/retained flags, recovery, process-restart
  requirement, failure/retained counts, context health). Provider
  `GpuPagedKvCopyOperation::safety()` is translated directly, preserving
  `FailedRolledBack` versus `FailedRetained`/`ProcessRestart`.
- Direct `copy_block`: submit/preflight failures with healthy provider roll
  back the reserved destination block; failures where provider safety requires
  recovery retain the destination record and return `FailedRetained` without
  releasing potentially referenced resources. Operation-completion failures
  with `FailedRolledBack` release the unowned reserved destination safely and
  return `FailedRolledBack`; `FailedRetained`/process-latch outcomes return
  `FailedRetained` and skip rollback. Successful copies report `Completed`
  safety and keep zero host staging.
- `prepare_cow_write`: successful COW relies on provider committed-token
  reconciliation (no pre-COW source rebind), reports provider `Completed`
  safety and maps its manager generation exactly once. Provider failures with
  provider recovery required retain allocated destination blocks and return
  `FailedRetained`; healthy preflight failures roll back provisionally
  allocated blocks and preserve typed errors; healthy transaction failures
  roll back provisional blocks and return `FailedRolledBack` with explicit
  provider byte-contract detail.
- Service paged-KV paths map manager failures through a safety-aware helper:
  `FailedRetained` or any provider safety requiring recovery/degraded process
  restart marks paged-KV operational state `Failed`, sets service state
  `Failed`, and appends recovery context instead of treating resources as
  reusable. `FailedRolledBack` remains operation-local. Admission preflight,
  `require_cuda_paged_kv_ready`, sequence isolation/cancellation, cleanup
  error paths and generate cleanup check provider safety and skip/fail closed
  instead of blind cleanup when retention/quarantine is reported.

## 3. Remaining bypasses / limits

- Raw `forge-sys`/native FFI is outside the safe RAMforge dependency contract;
  RAMforge does not depend on `forge-sys` or call llama.cpp FFI directly.
- Generic contiguous-KV APIs are deliberately fail-closed while provider-owned
  paged-KV is active; callers must use the provider `gpu_paged_kv_*` sequence
  APIs. This is a necessary behavior change for those unsupported combinations.
- Provider `store_layer`/`attn_layer` and raw native writes are outside D08
  byte transactions; RAMforge's paged-KV flows use the provider copy/COW/fork
  APIs and manager operations.
- COW errors do not have a per-operation provider safety handle in the
  provider API; RAMforge classifies using provider context/process safety plus
  error class, conservatively failing closed on any recovery requirement.
- Hardware fault injection/forced quarantine, async copy failure restoration,
  and real-device validation remain deferred/unrun; no runtime or hardware
  correctness is claimed.

## 4. Validation NOT EXECUTED

No tests, compile/build, Clippy, native patch replay/build, ABI probe,
benchmark, model load, inference, GPU or hardware validation ran. The native
tree was not rebuilt. `rustfmt --edition 2021 --check` parsed the touched Rust
files and reported formatting diffs (largely pre-existing formatting drift in
touched files); `git diff --check` and `sh -n` on edited shell scripts were
also run. All source changes and updated/additive tests remain
unexecuted/unverified by design.

Deferred commands when authorized:

```sh
# Fresh native b13531 + 16-patch replay/build (separate native tree; do not
# overwrite the canonical tree until validation is authorized)
export FORGE_LLAMA_DIR=/var/tmp/forge-native-fc-paged-adoption
rm -rf "$FORGE_LLAMA_DIR"
cd /var/tmp/forgecore-paged-d08
sh scripts/setup-native.sh
python3 scripts/native_patches.py verify-applied "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"
sh scripts/verify-native-pin.sh

# RAMforge dependency/contract/compile/lint/tests
cd /var/tmp/ramforge-fc-paged-adoption
git diff --check
scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR"
cargo check --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test -p ramforge-runtime --test forgecore_dependency_contract --locked
cargo test --workspace --locked

# CUDA-linked / RTX paged-KV + callback expert group scenarios (GPU required;
# do not run while another GPU workload/game owns the RTX 3050)
cd /var/tmp/forgecore-paged-d08
sh scripts/setup-native-cuda.sh
export FORGE_LLAMA_DIR=/var/tmp/forge-native-fc-paged-adoption
export FORGE_LLAMA_BUILD_DIR=build-cuda
cd /var/tmp/ramforge-fc-paged-adoption
cargo test -p ramforge-runtime --test cuda_paged_kv_m3_real --locked -- \
  --ignored --nocapture --test-threads=1
cargo test -p ramforge-runtime --test cuda_dynamic_expert_real --locked -- \
  --ignored --nocapture --test-threads=1
cargo test -p ramforge-runtime --test cuda_external_experts_real --locked -- \
  --ignored --nocapture --test-threads=1
```

Expected evidence to record: clean 16-patch native replay/verification and
actual rebuilt CUDA artifact digest; RAMforge `cargo check`/Clippy/test
results; manager/service populated fork via provider transaction with no
`Memory::copy_seq`/placeholder; provider mirror coherence and zero rejected
generic mutation attempts in normal paged-KV flows; stale destination fork
typed rejection; D08 direct copy/COW success and `FailedRolledBack` versus
`FailedRetained`/`ProcessRestart` propagation (including hardware failure
injection planned by provider D08); callback expert group atomic bind/unbind
and cleanup without per-resource unbind; fail-closed service operational state
on provider retention/quarantine.

## 5. Deferred risk list

- **Compile/type risk:** Rust borrow/type correctness of the new safety
  mapping/error variants, borrowed service error paths, provider-wrapper
  signatures and updated tests is uncompiled/unverified.
- **Native tree mismatch:** the canonical native tree is still 14-patch; the
  new verifier will fail until the 16-patch tree is built. CUDA artifact
  digest for the 16-patch build is unverified (carried-forward reference).
- **Hardware validation:** all paged-KV fork/COW/copy and expert-group
  behavior at the new provider pin remains unexecuted; provider B1/B2/B3/D08
  validation itself is also deferred in forgeCORE.
- **Generic API compatibility:** unsupported combinations with provider-owned
  paged-KV now return explicit errors instead of silently invoking generic
  mutations; callers must use `cuda_paged_kv_*` APIs.


## 6. Post-publication compile recovery and integrated CPU validation (2026-12-31)

The source-only adoption at `5e80585` was found to have five compile errors in
`forge-core` (`gpu_paged_kv.rs`: one E0521 over-constrained status-label
lifetime and four E0502 observation borrow conflicts). forgeCORE corrected
these publicly (`ba4c740`, follow-up all-target test compile fixes `954bbb6`,
CPU validation evidence `10ed781afb45f712b7628a8b024ed6c9d2a79a70`); RAMforge
adopted that exact public revision in commit `3c8a75c`.

Integrated validation on the separated canonical-16-patch-equivalent CPU native
tree passed: check exit 0, Clippy 0 errors/190 warning lines, workspace 1,419
passed / 0 failed / 160 ignored, dense-fixture suites 3/8/1/1, N5.0 JSON-lines
100/100, N4 regression 124/124, dependency contract 3/0, 16-patch CPU native
verifier exit 0. No native source/manifest was modified; canonical old 14-patch
native tree and deferred CUDA/GPU/hardware validation remain as documented in
section 5. Full recovery report:
`docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/README.md`.
