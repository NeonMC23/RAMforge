# Validation summary — REAL-MOE-CUDA-VALIDATION-2026-12-19

**Validation date:** `2026-12-19T12:23Z–12:50Z` (UTC), refreshed for final campaign code.  
**Code revision validated:** working tree on public baseline `3008d85ec8f402fb31f143b96883f3f4bfd00da7` plus this campaign's validated-dtype/partial-offload adapter changes, metadata/real-MoE tests, cancellation-race fix and evidence/docs (campaign commits recorded in final report/Hub).  
**Dependency pin:** forgeCORE `55166f98327187c45be245c7b734e90555ab2192` (unchanged).  
**Native toolchain:** existing verified `native-cuda-demand-55166f9` (13-patch / 29-file series; native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`).  
**Hardware:** RTX 3050 Laptop GPU 4096 MiB VRAM through `CUDA_VISIBLE_DEVICES=0`; host local storage. No downloads/copies/conversions/relocations.  
**Manual validation:** **NOT TESTED**.

## 1. Environment control

- Standard workspace commands explicitly unset `FORGE_TINY_QWEN2MOE`, `FORGE_TEST_MODEL`, `FORGE_REAL_MOE_DEEPSEEK_GGUF`, `FORGE_REAL_MOE_QWEN177_GGUF` and `FORGE_REAL_MOE_GPU_LAYERS` so focused overrides could not leak into workspace tests.
- Focused tests used only their explicit local model/fixture environment variables with `--test-threads=1`.
- Native toolchain variables pointed at the existing verified 13-patch/29-file build; no forgeCORE/native files or pin were modified.

## 2. Workspace checks and tests

| Command | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | exit 0 |
| `cargo clippy --workspace --all-targets --locked` | exit 0; only existing workspace warnings; no new campaign-file warnings |
| `cargo test --workspace --locked --lib --tests` (standard env; parallel) | **passed**: exit 0, **1265 passed / 0 failed / 137 ignored** across 42 top-level summaries |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` (standard env; serial) | **passed**: exit 0, **1265 passed / 0 failed / 137 ignored** across 42 top-level summaries |

**Cancellation-race correction during validation:** the pre-existing parallel workspace run exposed `runtime_intel::streaming::tests::overlap_mid_run_cancellation_does_not_deadlock` failing intermittently with `overlap pipeline read 0 of 8388608 requested bytes`. The reader thread could observe the cancel flag and close the channel before sending an item after the consumer's pre-receive check, leaving `cancelled=false`. A minimal non-expert fix in `runtime_intel/streaming.rs` re-checks the cancel token when the receive channel closes and reports the requested cancellation. The targeted test passes, and the final parallel and serial workspace runs both pass cleanly. This did not change expert/CUDA behavior or API.

## 3. Real non-fixture MoE CUDA execution (headline evidence)

Command shape:

```sh
FORGE_REAL_MOE_DEEPSEEK_GGUF=<existing local DeepSeek Q4_K_M GGUF> \
FORGE_REAL_MOE_GPU_LAYERS=4 \
cargo test -p ramforge-runtime --test real_moe_cuda_execution --locked \
  -- --ignored --nocapture --test-threads=1
```

Result: **1 passed / 0 failed** (final recorded run 10.77 s; JSON `elapsed_ms=10676`). Full sanitized evidence: [`real_moe_deepseek_cuda_execution.json`](real_moe_deepseek_cuda_execution.json); narrative: [`../EXECUTION_EVIDENCE.md`](../EXECUTION_EVIDENCE.md).

- **Real model:** existing local `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` (`deepseek2`, 27 layers, 64 experts, 6 used, MLA), `gpu_layers=4`: GPU transformer layers 24–26 + output; CPU transformer layers 0–23.
- **Baseline parity:** normal partial-GPU baseline vs callback-scoped external dynamic binding max abs logit diff **0.0 prompt / 0.0 next**, argmax match; partial-binding parity **0.0**; recovery parity **0.0**.
- **Full binding demand/consumption:** 52 callback windows (46 CPU-layer fallback windows + 6 GPU external windows); 141 callback resources registered/uploaded; 141 native external consumptions; `native_copied_bytes_total=0`; all resources `external_device`, immutable, direct-pointer verified, `consume_count>0`, copied bytes 0.
- **Upload/cache metrics:** upload bytes `296,468,480`; host staging bytes `296,468,480`; upload stream wait total `201,615,208` ns; experts requested 47; cache hits 8, misses 39; cache bytes requested `296,468,480`; cache bytes loaded/physical read `246,005,760`; upload validation failures 0.
- **Fallback arithmetic (per-tensor verified, 78 tracked tensors / 4992 experts):** full binding GPU-layer fallback **0/0**, CPU-layer fallback **414 consumptions / 779,649,024 bytes**; partial binding (`max_experts_per_tensor=1`) external consumption **+9**, GPU-layer fallback **+78 / 164,003,840 bytes**, CPU-layer fallback **+801 / 1,503,608,832 bytes**; full recovery external **+87**, GPU-layer fallback **+0/0**, CPU-layer fallback **+801**.
- **Corruption sensitivity:** zeroed quantized external uploads on GPU layer 24 produced finite logits changed by **0.8230342864990234** max abs prompt diff, 87 external consumptions, copied bytes 0.
- **Budgets/cleanup:** device reserved/committed/released `296,468,480/296,468,480/296,468,480`, peak `75,694,080`, outstanding 0; host staging reserved/released `296,468,480/296,468,480`, peak `3,063,808`, outstanding 0; host budget peak `316,178,432` (`313,114,624` before close -> 0 after close); device budget before/after close 0; native live/bound/copied 0/0/0, destroyed 141; runtime owned/registered/in-flight/leases/bindings 0; high-water runtime owned `77,316,096` / registered `75,694,080`.
- **Failure/rollback:** injected post-bind failure, stale binding generation and 1-byte device-budget rejection all aborted/rolled back with zero native/device/host-staging residue; post-failure recovery parity `0.0` with 87 external consumptions. Final cumulative: demand requests 204, demand failures 2 (injected/stale), completed releases 202, release failures 0, CPU fallback windows 184, external consumptions 411, copied bytes 0.
- **Raw timings (not performance claim):** baseline prompt 3392 ms / next 527 ms; callback prompt 1531 ms / next 624 ms (baseline ran first on warming storage/cache; no speedup conclusion).

## 4. Metadata-only and Qwen177 admission audit

```sh
FORGE_REAL_MOE_DEEPSEEK_GGUF=<existing local DeepSeek GGUF> \
FORGE_REAL_MOE_QWEN177_GGUF=<existing local Qwen177 first shard GGUF> \
cargo test -p ramforge-runtime --test real_moe_compatibility_audit --locked \
  -- --ignored --nocapture --test-threads=1
```

Result: **1 passed / 0 failed** (`real_moe_metadata_compatibility_admission`). Full output: [`real_moe_metadata_admission_audit.json`](real_moe_metadata_admission_audit.json).

- DeepSeek metadata admitted for strict validated dtype policy (`F32`, `Q4_K`, `Q5_0`, `Q8_0`) with exact ggml row-size/byte-length checks; catalog payload bytes read 0; budgets/runtime residue 0. The audit test does not execute a model (real execution is the separate test above).
- Qwen3.8-177B metadata parsed (1224 tensors, 78→48 routed layers, 48,444,211,200 routed bytes, 0 payload bytes read) and rejected `Unsupported`: `routed tensor 'blk.0.ffn_down_exps.weight' has unsupported GGML dtype IQ4_NL`; budgets/runtime residue 0; **not loaded or executed**.

## 5. Focused regressions

### 5.1 R11.8 CPU dynamic-expert regression (real DeepSeek + tiny fixture)

```sh
FORGE_TINY_QWEN2MOE=<existing tiny-qwen2moe fixture> \
FORGE_TEST_MODEL=<existing local DeepSeek GGUF> \
cargo test -p ramforge-runtime --test dynamic_expert_real --locked \
  -- --ignored --nocapture --test-threads=1
```

Result: **3 passed / 0 failed**.

- Real CPU DeepSeek-Coder-V2-Lite Q4_K_M: exact baseline logit parity, 52 demand windows, 1872 native consumptions, native copied bytes 0, external bytes reserved/released 3,610,607,616, corrupt external-buffer logit diff `10.232242`, post-bind failure leaves budget `284,409,856 -> 0` after close. **CPU, not CUDA.**
- CPU `tiny-qwen2moe`: exact parity, 4 windows, 48 native consumptions, copied 0, corrupt diff `0.000018157065`, budget 0 after close.
- `InferenceService` tiny integration: 10 demand requests, 60 native consumptions, copied 0, budget 0 after close.

### 5.2 R12.3 quiescent-boundary CUDA external-expert regression (F32 fixture)

```sh
FORGE_TINY_QWEN2MOE=<existing tiny-qwen2moe fixture> \
cargo test -p ramforge-runtime --test cuda_external_experts_real --locked \
  -- --ignored --nocapture --test-threads=1
```

Result: **2 passed / 0 failed** on RTX 3050 F32 `tiny-qwen2moe` fixture (quiescent-boundary only; not the real-model scope).

### 5.3 Callback-scoped CUDA dynamic-expert regression (F32 fixture)

```sh
FORGE_TINY_QWEN2MOE=<existing tiny-qwen2moe fixture> \
cargo test -p ramforge-runtime --test cuda_dynamic_expert_real --locked \
  -- --ignored --nocapture --test-threads=1
```

Result: **2 passed / 0 failed** on RTX 3050 F32 `tiny-qwen2moe` fixture.

- Direct: 12 windows, 96 resources, 78 native consumptions, copied bytes 0, GPU parity 0.0/0.0, CPU parity 9.6075e-6/6.2045e-6, corrupt diff 0.0063600056, fallback full 0/0 and partial 9/4608, device peak 4608, host staging peak 512, budgets/runtime residue 0.
- Service integration: token `[8]`, 10 windows, 60 resources, 60 consumptions, copied 0, fallback 0/0, budgets 0 after close.

## 6. Native manifest verification

- `native_patches.py verify-applied`: exit 0 — all **29** patched files match manifest hashes.
- `native_patches.py verify-series`: exit 0 — **13 patches** apply cleanly to `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` and reproduce **29** changed files.
- No forgeCORE/native changes, downloads or pin change occurred.

## 7. Evidence classification

| Evidence | Scope | Result |
|---|---|---|
| Real non-fixture MoE CUDA callback execution | DeepSeek-Coder-V2-Lite Q4_K_M partial offload on RTX 3050 | **Passed** 1/1; parity/corruption/fallback/budgets/cleanup verified |
| Real non-fixture MoE metadata-only admission audit | DeepSeek accepted; Qwen177 rejected | **Passed** 1/1; 0 payload bytes, 0 residue; no model execution in test |
| Real non-fixture CPU dynamic experts | DeepSeek Q4_K_M (R11.8) | **Passed** within 3/3 focused test |
| Real fixture CUDA quiescent-boundary experts | F32 `tiny-qwen2moe` (R12.3) | **Passed** 2/2 |
| Real fixture CUDA callback demand/fallback | F32 `tiny-qwen2moe` | **Passed** 2/2 |
| Workspace tests | Standard env, all crates | **Passed** 1265/0/137 parallel and serial after cancellation-race fix |
| Manual validation | User-performed | **NOT TESTED** |

Non-claims: no full-model DeepSeek GPU offload, no F16/BF16/other quantized routed dtype, no `qwen4exp`/IQ2/IQ4 execution, no 177B execution, no async SSD→RAM→VRAM overlap, no in-flight cancellation hardware test, no hardware fault injection/device-loss, no performance improvement claim, manual validation NOT TESTED.
