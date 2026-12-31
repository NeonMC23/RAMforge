# RAMforge × forgeCORE — GPU Validation Campaign G1–G4 (RTX 3050 Laptop GPU)

**Date:** 2026-12-31  
**Repository:** RAMforge (`NeonMC23/RAMforge`) consumer validation; pinned forgeCORE used read-only.  
**Scope:** bounded CPU/GPU validation on the actual development machine (RTX 3050 Laptop GPU, 4 GiB VRAM, 15 GiB system RAM): CUDA environment/build readiness (G1), native GPU lifecycle (G2), RAMforge GPU integration (G3), and N6.0 GPU checkpoint compatibility/rejection (G4). No NemoChonk 95B/DeepSeek/large-model campaign, no performance claim, no driver/BIOS/system changes, no forgeCORE/native patch modification, no canonical native tree modification.

## 1. Executive result

| Stage | Status | Evidence summary |
|---|---|---|
| **G1 — CUDA environment & build readiness** | **PASS** | Driver 620.85.02 / CUDA UMD 13.5; cached CUDA toolkit 13.5.37 (`nvcc` V13.5.37), CMake 3.31.6, g++ 16.2.1; RTX 3050 Laptop GPU CC 8.6 visible; fresh `build-cuda` built from verified 16-patch/30-file source tree (exit 0); runtime smoke (1 MiB H2D/D2H + sync) passed; `verify-artifact` and `verify-load` passed with CUDA0 + CPU backend devices. |
| **G2 — Native GPU lifecycle** | **PASS** (with separate forgeCORE-owned handoff) | forgeCORE CUDA tests on the fresh CUDA tree: `gpu_foundation_cuda` **7/7**, `cuda_async_real` **3/3**, `cuda_deferred_release_real` **2/2**, `cuda_paged_kv_ownership_real` **6/6**, plus CUDA runtime smoke. A separate supplementary suite `cuda_expert_transfer_real` had 2 passing tests and 1 intermittent failure (`expert_transfer_multiple_jobs_retain_distinct_resources_and_complete`, failed 2 of 3 isolated runs at line 493 expecting `Busy` for duplicate pending endpoints); attributed to forgeCORE GPU runtime/expert-transfer ownership, handed off as forgeCORE issue **#34**, not patched or bypassed. |
| **G3 — RAMforge GPU integration** | **PASS** | GPU serve sessions on pythia-70m Q8_0: `execution_mode=gpu`, `effective_gpu_layers=7`, `gpu_transformer_layers=6`, output on GPU; 34/34 JSON-lines checks for placement/resource diagnostics/bounded deterministic GPU generation/cooperative scheduler cancellation/clean unload; 23/23 checks for `--gpu-expert-residency` live admission (projected 386,280,448 B ≤ observed free 3,846,701,056 B) + actual GPU generation + clean unload; existing GPU tests 3/3 (`service_runs_on_cuda_with_native_placement`, `service_cancellation_works_on_cuda`, 3-cycle `repeated_gpu_load_unload_does_not_grow_buffers_unboundedly` with zero post-cycle-1 free-VRAM drift). |
| **G4 — N6.0 GPU compatibility** | **PASS** | Supported GPU contiguous-KV checkpoint path: **41/41** checks; checkpoint create/list/restore/branch/fresh full-reset baseline/release/cleanup all pass with 9-token prefix reuse on both branches (tokens/text equal fresh GPU baselines), checkpoint 110,876 B, clean unload, VRAM restored. Provider-owned CUDA paged-KV rejection: new ignored GPU test **1/1** passes; all four checkpoint operations fail closed with `checkpoint_unsupported`/unsupported reason containing `provider-owned CUDA paged-KV`; provider sequence/blocks/device budget and checkpoint cache accounting unchanged; paged decode continues; cleanup complete. Existing `cuda_paged_kv_tiny_qwen2moe_fixture_lifecycle` **1/1** passes as independent supported paged-KV lifecycle evidence. No speculative CUDA checkpoint support was added. |

No RAMforge production/runtime defect was found in the G1–G4 scope. One test-only regression was added (`8f0449b`) to exercise provider-owned CUDA paged-KV checkpoint rejection on the real GPU; it changes no runtime behavior. The only failing test observed is the forgeCORE-owned intermittent expert-transfer test recorded in forgeCORE #34.

## 2. Initial repository, dependency and provenance state

- **RAMforge starting HEAD:** `9bf5de8fe59ac37933911e09bc6e7f6809104355` (`main`, clean), local = `origin/main` = public `main`.
- **Branch/worktree:** `main` at `/home/neon/Documents/CODE LOCAL/forge/RAMforge`; remote `origin` `git@github.com:NeonMC23/RAMforge.git`; publication via HTTPS fast-forward.
- **forgeCORE pin:** `10ed781afb45f712b7628a8b024ed6c9d2a79a70` in `Cargo.toml` and `Cargo.lock`; unchanged. External forgeCORE public was observed at `5b480d283ab50784d5bd2b56c8e387a300079f2c` during initial inspection; it was **not** adopted and no forgeCORE file was modified.
- **Native source pin / series:** upstream llama.cpp `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; forgeCORE manifest SHA-256 `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`; **16 patches / 30 changed files**; `native_patches.py verify-applied` and `verify-series` both PASS.
- **Separated validation tree:** `/var/tmp/ramforge-native-n50-cpu16` (`src`, existing CPU `build`, fresh CUDA `build-cuda`). Source status and CPU `libllama.so.1.2.0` SHA-256 were unchanged before/after CUDA build.
- **Canonical native tree:** `Documents/CODE LOCAL/forge/native` was not rebuilt or modified; its existing `build-cuda` artifact is from the older `/var/tmp/forge-async02-native/src` build and was **not** used. Old canonical `libggml-cuda.so.1.3.0` SHA-256 remains `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`.
- **Fixtures:**
  - dense CPU/GPU pythia fixture: `/home/neon/Documents/CODE LOCAL/forge/target/fixtures/pythia-70m.Q8_0.gguf`, SHA-256 `94788a58bb81431b7058837ec2371c303edb20384b615f0afabfa81539294e0d`;
  - tiny-llama (for supported architecture / GPU paged-KV rejection fixture): copied read-only from pinned forgeCORE committed fixtures to external evidence `fixtures/tiny-llama.gguf`, SHA-256 `eaa9b83d8275f3252954ce03b60bd0d3f465108b6a17fa4555d1099b39aa856a`;
  - tiny-qwen2moe: copied read-only to external `fixtures/tiny-qwen2moe.gguf`, SHA-256 `b9fdaf407f1151ae707182986791e8e596bb818696df419527c770c57538bee8`.
  No forgeCORE fixture or source file was modified.

## 3. G1 — CUDA environment and build readiness

### Environment observed

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, PCI `00000000:01:00.0`, compute capability 8.6, 4096 MiB reported VRAM, driver `620.85.02`, CUDA UMD 13.5; initial `nvidia-smi` usage 49 MiB / free 3742 MiB (desktop `Xorg`/`kwin_wayland` left untouched; no requirement to close applications).
- CUDA toolkit: cached at `/home/neon/.cache/ramforge-toolchain/root/opt/cuda`, **CUDA 13.5.37**, `nvcc` release 13.5 / V13.5.37, `CUDA_VERSION=13050`, `libcudart.so.13.5.37`, `libcublas.so.13.10.0.20`, `libcublasLt.so.13.10.0.20`; driver API probe reports 13.5 / one device; `libcuda.so.1` at `/usr/lib/libcuda.so.1`.
- Build tools: CMake 3.31.6 at `/home/neon/.local/share/desksetup/toolchains/cmake-3.31.6/bin/cmake`; g++ 16.2.1; Rust/Cargo from system toolchain; 12 CPU cores; 15 GiB system RAM.

### Commands and results

All captures are under external `verification/`: `g1-environment.txt`, `g1-preflight.*`, `g1-runtime-smoke.*`, `g1-configure.*`, `g1-build.*`, `g1-verify-artifact-with-toolkit-lib.*`, `g1-verify-load-with-toolkit-lib.*`, `g1-artifact-hashes.txt`.

| Command | Result |
|---|---|
| `sh forgeCORE/scripts/setup-native-cuda.sh --check --json ...` | **EXIT 0**, `status=ready`, `driver_api_available=True`, `version=13050`, `devices=1`, `GPU=NVIDIA GeForce RTX 3050 Laptop GPU cc=8.6`, `source_pin=ok`, `missing=[]`. |
| `... --runtime-smoke --json ...` | **EXIT 0**, `status=ok`; compiled with CUDA 13.5.37; `device_count=1`, `runtime_version=13050`, `driver_version=13050`, `allocation_transfer_sync_ok=true`, `transfer_bytes=1048576`; GPU returned to 49 MiB / 3742 MiB. |
| `... --configure-only --json ...` | **EXIT 0**; `CMAKE_CUDA_ARCHITECTURES=86-real`, host compiler GNU 16.2.1, `GGML_CUDA=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_NCCL=OFF`, `CMAKE_HOME_DIRECTORY=/var/tmp/ramforge-native-n50-cpu16/src`. |
| `cmake --build /var/tmp/ramforge-native-n50-cpu16/build-cuda -j 3` | **EXIT 0** (bounded parallelism to stay within available RAM; completed 100%). |
| `setup-native-cuda.sh --verify-artifact --json ...` with toolkit library dir on `LD_LIBRARY_PATH` | **EXIT 0**, `status=ok`, artifact SHA-256 `f5d3ea1852b517ace68e3581a32ffb11ca637f17c0981c1353277dd2b27084c4`, `missing_libs=[]`. |
| `setup-native-cuda.sh --verify-load --json ...` with toolkit library dir on `LD_LIBRARY_PATH` | **EXIT 0**, `status=ok`, `stage=runtime_initialization`, `loaded ggml backend registry with 1 CUDA device(s)`; devices `CUDA0` = RTX 3050 Laptop GPU and `CPU`; `probe_stage=runtime_ok`. |
| `bash scripts/verify-native-r124.sh --root /var/tmp/ramforge-native-n50-cpu16 --expected-sha256 f5d3ea...` | **EXIT 0**: source pin, 16-patch/30-file state, CPU libraries, 3 additive `llama_context_*` symbols, CUDA artifact hash and 7 required CUDA procedure symbols verified. |

Note: without the cached toolkit library directory on `LD_LIBRARY_PATH`, the first `verify-load` returned exit 4 (`libcudart.so.13: cannot open shared object file`); `verify-artifact` likewise reported missing `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13` until the toolkit library directory was supplied. This is an environment loader-path requirement for the cached, non-ldconfig toolkit, resolved without modifying system configuration or forgeCORE; `scripts/verify-native-r124.sh` and the GPU runtime processes were run with `LD_LIBRARY_PATH` including `$CUDA_HOME/targets/x86_64-linux/lib` and `build-cuda/bin`.

Artifacts:
- `build-cuda/bin/libggml-cuda.so.1.3.0`: `f5d3ea1852b517ace68e3581a32ffb11ca637f17c0981c1353277dd2b27084c4`
- `build-cuda/bin/libllama.so.1.2.0`: `27dda68d79a13f910dc4cf53e066a79ee0bb8dd727919c00889f27f0a0f86308`
- CPU `build/bin/libllama.so.1.2.0` unchanged: `55b1dd4200fb855d08332026fc2f595c5f86dc52593e91890ee35f63c7a8bfd4`

## 4. G2 — Native GPU lifecycle

### 4.1 Passing forgeCORE CUDA suites (pinned revision `10ed781`, fresh `build-cuda`)

Run from the read-only Cargo checkout with `FORGE_LLAMA_DIR=/var/tmp/ramforge-native-n50-cpu16`, `FORGE_LLAMA_BUILD_DIR=build-cuda`, `CARGO_TARGET_DIR=/var/tmp/gpu-validation-forgecore-target`, `--offline --locked`, `--ignored --test-threads=1`, committed tiny fixtures. forgeCORE `Cargo.toml`/`Cargo.lock`/manifest hashes unchanged before/after.

| Suite | Result | Coverage |
|---|---|---|
| `gpu_foundation_cuda` | **7 passed / 0 failed** | CUDA device discovery/initialization/capabilities; pinned async + pageable transfers; external registration/views/release rules; leases/bindings/busy/deferred drop; streams/events/fences/cross-stream ordering; cancellation/OOM churn/shutdown with pending work; same-stream reuse/unordered conflict/fence handoff. |
| `cuda_async_real` | **3 passed / 0 failed** | R13 CUDA dense async event ordering/lifecycle; model/context completion fence; expert and paged-KV async variants. |
| `cuda_deferred_release_real` | **2 passed / 0 failed** | R14 deferred-release completion dense lifecycle/ABA; paged standalone and model-level behavior. |
| `cuda_paged_kv_ownership_real` | **6 passed / 0 failed** | R14 native paged-KV D2D copy/stream ordering; fork/COW transactions/ownership; populated model-level fork; mutation-integrity guards; fork/copy/COW; byte-transaction destination rollback. |
| `cuda_expert_transfer_real` | **2 passed / 1 failed (intermittent)** | H2D lifecycle/accounting/ordering/validation passed; deferred-release pending drop/history passed; `expert_transfer_multiple_jobs_retain_distinct_resources_and_complete` intermittently failed at line 493 (expected `Err(GpuError::Busy(_))` for duplicate pending endpoints, observed `Ok`). See §4.2. |

No leftover GPU processes or VRAM after the suites (`nvidia-smi` 49 MiB used / 3742 MiB free, then 46 MiB / 3745 MiB after desktop fluctuations).

### 4.2 forgeCORE-owned intermittent failure (separate handoff)

- **Test:** `crates/forge-core/tests/cuda_expert_transfer_real.rs::expert_transfer_multiple_jobs_retain_distinct_resources_and_complete`.
- **Observed:** original suite 2 passed / 1 failed; isolated rerun 1 failed at the same line; isolated rerun 2 passed (2 failures in 3 runs).
- **Ownership boundary:** forgeCORE GPU runtime/expert-transfer job retention and conflict validation (`crates/forge-core/src/gpu/expert_transfer.rs`; `submit_expert_transfer` / endpoint `release_eligible` check). RAMforge was only a consumer running the existing test. No forgeCORE or native code was modified or bypassed.
- **Handoff:** forgeCORE issue https://github.com/NeonMC23/forgeCORE/issues/34; minimal reproduction and logs referenced there and stored externally (`verification/forgecore-handoff-expert-transfer.md`, `g2-cuda_expert_transfer_real.log`, `g2-expert-fail-rerun1.log`, `g2-expert-fail-rerun2.log`). The required G2 lifecycle checks pass independently; the flaky supplementary expert-transfer test is not presented as a pass.

## 5. G3 — RAMforge GPU integration

Environment for runtime: `FORGE_LLAMA_DIR=/var/tmp/ramforge-native-n50-cpu16`, `FORGE_LLAMA_BUILD_DIR=build-cuda`, `LD_LIBRARY_PATH` including CUDA toolkit libs and `build-cuda/bin`; RAMforge binary `target/debug/ramforge` SHA-256 `5c6b920a6009a39a2442cce0e8b9aa8e2dbf48d740c4ad9c43754b005aa8c32e`; dense fixture pythia-70m Q8_0, context 128, threads 2, `--no-repack --no-prefetch`, `--device cuda --gpu-layers 8`.

### 5.1 JSON-lines protocol (`tools/validate_g3_g4.py`, logs `g3-jsonl.log`, `g3-policy-jsonl.log`, serve stderr logs)

- **Standard GPU serve path — 34/34 assertions passed:** initial loaded service ready; `execution_mode=gpu`, `requested_gpu_layers=8`, `effective_gpu_layers=7`, `gpu_transformer_layers=6`, `output_device_type=gpu`, `device_id=forgecore/gpu/0/cuda0`, per-layer labels `['gpu' × 6]`; memory observability schema 3 with CPU + CUDA0 devices, CUDA buffers, model bytes > 0, `kv_cache` observation; bounded deterministic generation `prompt_tokens=[1..6]`, `max_generated_tokens=4`, temperature 0 → `done`, `successful=true`, token IDs `[5,6,6,6]`, text `'$%%%'`, continuation decoded 3; scheduler active long job cancelled → terminal `cancelled`, scheduler idle; unload report errors `[]`, state `terminated`, model/session/tokenizer absent, effective GPU layers cleared. Sequential pre/post `nvidia-smi`: **46 MiB / 3745 MiB → 46 MiB / 3745 MiB**.
- **`--gpu-expert-residency` admission-policy path — 23/23 assertions passed** with explicit `--batch 1 --ubatch 1` (the default batch/ubatch 128 was rejected fail-closed at startup with a typed admission error, as required by the GPU/MoE contract): `gpu_execution.admission.outcome=admitted`; projected total device bytes **386,280,448 B** against observed free **3,846,701,056 B** (remaining **3,460,420,608 B**); post-load/context native GPU buffers model `47,583,232 B` + context `3,145,728 B` + compute `203,264 B` = `50,932,224 B` within admitted operational allowance `117,844,992 B`; GPU generation `done` with 3 tokens; residency diagnostic `within=true`; unload clean; `nvidia-smi` **49 MiB / 3742 MiB → 49 MiB / 3742 MiB**.
- **Memory observations (no performance extrapolation):** loaded snapshot device total `3,974,103,040 B`, device used `207,093,760 B` including driver/other-process usage (desktop baseline ~49 MiB), CUDA0 buffer model `47,583,232 B`, context `3,145,728 B`, compute `26,017,792 B`; post-generation device used `217,579,520 B`; policy post-generation snapshot `192,413,696 B` used (`nvidia-smi` returned to baseline after unload). Device totals include allocator/driver/other-process state and are point-in-time snapshots, not reservations or performance claims.

### 5.2 Existing RAMforge GPU integration tests (`--ignored --nocapture`, log `g3-existing-gpu-tests.log`)

| Test | Result |
|---|---|
| `inference_service_real::service_runs_on_cuda_with_native_placement` | **1 passed / 0 failed** (`requested=8 effective=7 gpu_transformer=6`; actual CUDA generation, memory observability GPU device/buffers/KV, unload cleared placement). |
| `inference_service_real::service_cancellation_works_on_cuda` | **1 passed / 0 failed** (cooperative cancellation on CUDA returns `Cancelled`, unload clean). |
| `inference_service_real::repeated_gpu_load_unload_does_not_grow_buffers_unboundedly` | **1 passed / 0 failed**; 3 cycles; unload free `3,846,701,056 B` each cycle; recorded drift 15,859,712 B for cycle 1 relative to previous baseline and **0 B** for cycle 2. |
| `cuda_paged_kv_real::cuda_paged_kv_tiny_qwen2moe_fixture_lifecycle` | **1 passed / 0 failed** (`tiny-qwen2moe CUDA paged KV fixture lifecycle OK`; native attention paged counters reads/writes > 0, copied bytes 0, cleanup complete, budget after 0, runtime owned/registered/inflight 0). |

## 6. G4 — N6.0 GPU compatibility

### 6.1 Supported GPU contiguous-KV checkpoint path (`g4-gpu-jsonl.log`): 41/41 assertions passed

Using `ramforge serve ... --device cuda --gpu-layers 8 --prefix-reuse` with pythia-70m Q8_0 and `session_policy.checkpoint_cache`:

- Session opens ready on GPU (`effective_gpu_layers=7`, `gpu_transformer_layers=6`, `device_id=forgecore/gpu/0/cuda0`, CUDA buffers, KV observation).
- Initial 6-token prompt generated 4 greedy tokens; resident token tracking = prompt + 3 continuation tokens = **9 tokens** (final undecoded token excluded); checkpoint id 1, **110,876 bytes**, cache entries 1, budget used = bytes, accounting coherent.
- Fresh direct GPU `full_kv_reset` baselines for branch A (`checkpoint + [101,102]`) and branch B (`checkpoint + [301,302]`) completed.
- `session_reset_context` then `session_checkpoint_restore` succeeded: restored 9 tokens / 110,876 bytes, lease active count 0, peak leases ≥1, `restores_succeeded=1`.
- Branch A and branch B each completed with **`prefix_reused_tokens=9`** and token IDs/text **equal to their fresh GPU full-reset baselines**. Second restore in ready state succeeded; list accounting coherent; release freed cache/budget; `session_complete` `cleanup_ok=true`, checkpoint cleanup `success=true`, `shutdown_complete=true`, budget after 0, unload report errors `[]`, status terminated with GPU placement cleared; `nvidia-smi` **49 MiB / 3742 MiB → 49 MiB / 3742 MiB**.
- No new/speculative CUDA checkpoint implementation was added; this exercises the existing contiguous-KV native sequence state path on GPU-backed KV.

### 6.2 Provider-owned CUDA paged-KV checkpoint rejection (real GPU, `final-g4-paged-checkpoint-test.log`): 1 passed / 0 failed

New ignored regression test `execution_session::tests::gpu_provider_paged_kv_checkpoints_fail_closed_without_corruption` (commit `8f0449b`, test-only) on actual CUDA paged-KV with tiny-llama:

- Loads GPU plan (`device=auto`, `gpu_layers=8`, context 64), attaches `CudaPagedKvConfig { block_tokens: 2, F16, 256 MiB budget, 64 MiB headroom, device cuda:0 }`, opens a provider paged-KV sequence (prefill 6 tokens, decode to 7 committed tokens, finite logits), then wraps the live service in `ExecutionSession` with checkpoint cache + prefix-reuse policy.
- `create_checkpoint`, `list_checkpoints`, `restore_checkpoint(1)`, `release_checkpoint(1)` all fail closed with `SessionCheckpointErrorCode::Unsupported` and detail containing `provider-owned CUDA paged-KV`; no report success, no checkpoint id/tokens/bytes, no context reset, state remains `ready`/healthy.
- Checkpoint cache untouched: entries 0, resident bytes 0, charged bytes 0, active leases 0, pending exports 0, stores/restores attempted 0, explicit releases 0, shutdowns 0; `verify_accounting.ok=true`, issues `[]`, budget used 0, available = total, allocations 0.
- Provider paged-KV state untouched: sequence 0 still present with identical committed tokens (7) and block IDs; `budget.used_bytes`, `committed_bytes`, and `rejection_count` identical before/after; operational state still `Ready`; service state still `Ready`.
- Supported provider path remains usable after rejection: decode to 8 tokens succeeds with finite logits; `finish_sequence` releases ≥1 block; explicit `cuda_paged_kv_cleanup` reports complete, no errors, accounting ok, blocks 0, sequences 0, budget used 0; `unload` clean (`state=terminated`, errors `[]`, model/session/tokenizer absent); checkpoint cleanup success true with 0 entries/bytes and budget 0; service status reports last paged-KV cleanup complete `true`.

Protocol note: the JSON-lines server does not expose attaching provider-owned paged-KV; the test exercises the same public `ExecutionSession` operations that the server handlers wrap (`SessionCheckpointErrorCode::Unsupported` maps to `checkpoint_unsupported`). Supported GPU paged-KV execution independently passed in §5.2 `cuda_paged_kv_tiny_qwen2moe_fixture_lifecycle` (1/1) and within the regression test before/after checkpoint rejection.

### 6.3 Unsupported/limitation paths observed (not claimed as pass)

- pythia-70m (`gptneox`) CUDA paged-KV readiness reports `model_configuration_capability=unsupported`, reason missing KV-head metadata; pythia was not used for the paged-KV path.
- `tiny-qwen2moe` status/layout is supported, and the direct fixture lifecycle test passes, but the high-level CLI inference gate reports `qwen2moe` not registered in RAMforge's capability registry; CLI `kv cuda-paged-bench` on `tiny-qwen2moe` therefore rejected before execution (fail-closed capability gate), not treated as a GPU paged-KV service pass.
- Exploratory CLI `kv cuda-paged-bench` on synthetic `tiny-llama` aborted with `Rust cannot catch foreign exceptions` during its flash-attention baseline (tiny fixture head_dim=4; command not part of the validated serve/service path); not claimed as pass, no core RAMforge GPU defect established from it. `ramforge serve` GPU generation on the same tiny-llama fixture works.
- Hardware fault injection, compute-sanitizer/Nsight, multi-GPU, GPU checkpoint COW/fork, NemoChonk 95B, DeepSeek, large-model loads, and performance/benchmark campaigns were not executed (out of scope / deferred).

## 7. Defects, fixes and ownership

- **RAMforge:** no production/runtime defect found in the authorized scope; no production code change. Added one test-only GPU regression at commit `8f0449b` (`test(runtime): cover GPU paged-KV checkpoint fail-closed lifecycle`).
- **forgeCORE:** one intermittent expert-transfer test failure found and handed off as forgeCORE issue **#34**; no forgeCORE source, Cargo files, manifest or native patch modified.
- **Validation harness issues fixed only in external scripts:** initial `serve` probe assumed load was required (serve loads eagerly); status layer labels are `"gpu"`; raw `generate_bounded` response uses `succeeded/bounded`, not session `record`; these were harness/evidence-shape corrections, not RAMforge changes.
- **Canonical native tree:** untouched. Separated validation tree only built fresh `build-cuda`.

## 8. Final validation on final source state

- `cargo check --workspace --all-targets --offline --locked`: **EXIT 0** (only pre-existing warnings).
- `cargo clippy --workspace --all-targets --offline --locked`: **EXIT 0, 0 errors**, 190 pre-existing warning lines.
- `cargo test -p ramforge-runtime --lib execution_session::tests --offline --locked`: **4 passed / 0 failed / 1 ignored** (the new CUDA paged-KV regression test is ignored by default).
- `env -u FORGE_TEST_MODEL bash scripts/test.sh --workspace --offline --locked`: **EXIT 0; 1,424 passed / 0 failed / 162 ignored across 48 suites** (ignored count +1 for the new GPU test).
- `rustfmt --edition 2021 --config skip_children=true --check crates/ramforge-runtime/src/execution_session.rs`: **EXIT 0**; `git diff --check`: **EXIT 0**.
- `cargo test ... execution_session::tests::gpu_provider_paged_kv_checkpoints_fail_closed_without_corruption -- --ignored --nocapture` under CUDA env on exact final source: **1 passed / 0 failed**.
- `bash scripts/verify-native-r124.sh --root /var/tmp/ramforge-native-n50-cpu16 --expected-sha256 f5d3...`: **EXIT 0**.
- Final working tree clean after publication; no leftover `ramforge` processes; GPU idle (46 MiB / 3745 MiB; only `kwin_wayland` compute/display process externally).

## 9. Publication, evidence and Hub

- Starting HEAD: `9bf5de8fe59ac37933911e09bc6e7f6809104355`.
- Test commit: `8f0449b` (`test(runtime): cover GPU paged-KV checkpoint fail-closed lifecycle`).
- Report/evidence commit and final public HEAD recorded externally in `/home/neon/Documents/CODE LOCAL/forge/gpu-validation-evidence/verification/publication.txt`, `final-post-publish-integrity.txt`, and tracked `evidence/g1-g4-summary.txt` (commit hash itself cannot be embedded in its own commit).
- External full logs/tools/fixtures: `/home/neon/Documents/CODE LOCAL/forge/gpu-validation-evidence/` (`tools/gpu_client.py`, `gpu_probe.py`, `validate_g3_g4.py`; `verification/g1-*`, `g2-*`, `g3-*`, `g4-*`, `final-*`; `fixtures/`).
- Tracker: RAMforge issue **#63**; Project #6 item added and set **Done** after publication. forgeCORE handoff: issue **#34** (open, separate task). Prior N6.0 CPU issue #62 remains closed/done.
- **GPU scope delivered:** bounded RTX 3050 GPU validation for G1–G4 and supported GPU contiguous checkpoint path plus fail-closed provider paged-KV rejection. **Remaining deferred:** NemoChonk 95B/DeepSeek/large-model GPU campaigns, extended performance/soak/benchmark work, hardware fault injection and multi-GPU; no general production or performance claim.
