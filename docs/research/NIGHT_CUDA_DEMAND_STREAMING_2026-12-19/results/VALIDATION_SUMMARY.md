# NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 — final validation summary

**RAMforge final code + evidence revision:** `5c29ff4` plus final docs commit
(see final campaign report/Hub for exact final HEAD); starting baseline
`40f3a29422df865ac798a7335f78c32735f336fa`.  
**Final dependency pin:** forgeCORE
`55166f98327187c45be245c7b734e90555ab2192` (public `main`, published during
campaign; additive callback-scoped CUDA demand + fallback contract, native
patch 0013, 13-patch / 29-file series; upstream llama.cpp pin unchanged
`v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`).  
**Native toolchain:** `native-cuda-demand-55166f9` (local build directory, not committed)
(built from public revision `55166f9`; `native_patches.py verify-applied`:
all 29 patched files match manifest hashes; `verify-series`: 13 patches apply
cleanly and reproduce 29 changed files).  
**Toolchain/GPU:** Rust/Cargo `1.100.1`, `CUDA_HOME` cached toolchain,
RTX 3050 Laptop GPU driver `620.85.02`, `CUDA_VISIBLE_DEVICES=0`.  
**Models/fixtures:** existing local files via environment variables only:
`FORGE_TINY_QWEN2MOE=<tiny-qwen2moe.gguf>` and
`FORGE_TEST_MODEL=<DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf>`; no downloads;
no local paths committed.  
**Manual validation:** **NOT TESTED**.

## Commands and results

| Command | Result |
|---|---|
| `python3 <forgecore-public-checkout>/scripts/native_patches.py verify-applied <native-source-dir>` | exit 0; all 29 patched files match manifest hashes |
| `python3 <forgecore-public-checkout>/scripts/native_patches.py verify-series <native-source-dir>` | exit 0; 13 patches apply cleanly to `v0.5.0` and reproduce 29 changed files |
| `cargo check --workspace --all-targets --locked` | exit 0 (pre-existing warnings only) |
| `cargo clippy --workspace --all-targets --locked` | exit 0 (pre-existing workspace warnings only; no new campaign-file warnings) |
| `cargo test --workspace --locked --lib --tests` (standard env without model overrides) | exit 0; **1263 passed / 0 failed / 135 ignored** across 40 top-level result lines |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` (same env hygiene) | exit 0; **1263 passed / 0 failed / 135 ignored** across 40 top-level result lines |
| `cargo test -p ramforge-runtime --test cuda_dynamic_expert_real --locked -- --ignored --nocapture --test-threads=1` | exit 0; **2 passed / 0 failed** (real RTX 3050 direct bridge + `InferenceService` integration) |
| `cargo test -p ramforge-runtime --test dynamic_expert_real --locked -- --ignored --nocapture --test-threads=1` | exit 0; **3 passed / 0 failed** (R11.8 CPU regression on adopted pin: tiny fixture, DeepSeek Q4_K_M, service) |
| `cargo test -p ramforge-runtime --test cuda_external_experts_real --locked -- --ignored --nocapture --test-threads=1` | exit 0; **2 passed / 0 failed** (R12.3 quiescent-boundary regression + admission/budget hardening) |

Focused tests set `FORGE_TINY_QWEN2MOE`/`FORGE_TEST_MODEL` explicitly; standard
workspace runs intentionally unset them because existing `gguf_fixture` tests
interpret `FORGE_TEST_MODEL` as a tiny llama fixture.

## Real GPU execution — callback-scoped CUDA demand (RTX 3050, F32 `tiny-qwen2moe`)

Evidence: [`cuda_dynamic_tiny_qwen2moe.json`](cuda_dynamic_tiny_qwen2moe.json),
[`cuda_dynamic_service_tiny_qwen2moe.json`](cuda_dynamic_service_tiny_qwen2moe.json).

- **12 callback demand/release windows**, **96 callback resources** registered
  and uploaded/bound, upload bytes `49152`, host staging bytes `49152`,
  targeted stream-wait total `~6.6 ms` (single run, not performance evidence).
- **78 cumulative native external expert consumptions**; `native_copied_bytes_total=0`;
  all bound resources in completed windows showed `consume_count > 0`,
  `copied_bytes=0`, placement `external_device`, direct-pointer verified and
  released.
- **Parity:** GPU prompt/next logit diffs `0.0 / 0.0`; CPU prompt/next diffs
  `9.6075e-6 / 6.2045e-6`.
- **Controlled expert change:** corrupting callback-uploaded layer-0 F32 slices
  changed prompt logits by `0.0063600056`.
- **Fallback counters:** full binding `0` consumptions / `0` bytes, `tracked_tensors=6`,
  `total_experts=24`; partial binding (`max_experts_per_tensor=1`) produced
  **9 fallback consumptions / 4608 bytes**, per-tensor bytes matched
  `consumptions * slice_bytes`, external consumption `6` on bound experts, and
  release-callback fallback observations matched final state; a subsequent
  full-binding decode added external consumptions while fallback consumption/
  bytes stayed unchanged (`full_binding_fallback_* = 0` initially).
- **Failure/rollback:** injected post-bind failure aborted decode with clean
  native/budget rollback; stale binding generation rejected (`stale_binding_rejections=1`);
  one-byte device budget rejected before allocation/upload/register; all
  scenarios returned native live/bound/copy residue `0`, device outstanding `0`,
  host staging outstanding `0`, pending releases `0`.
- **Budget accounting/cleanup:** device bytes reserved/released `49152/49152`,
  peak `4608`, used `0` before and after close; host staging reserved/released
  `49152/49152`, peak `512`, outstanding `0`; host cache used `8396288` before
  bridge close and `0` after; runtime owned/registered bytes and in-flight
  operations `0`.
- **Service integration:** load/session/generate token `[8]`, 10 callback
  windows, 60 callback resources, 60 native consumptions, `copied_bytes=0`,
  fallback `0/0`, host/device budgets `0` after close, native live/bound `0`.

## Real CPU execution — R11.8 callback streaming regression (new pin)

Evidence: [`dynamic_tiny_qwen2moe.json`](dynamic_tiny_qwen2moe.json),
[`dynamic_deepseek_coder_v2_lite_cpu.json`](dynamic_deepseek_coder_v2_lite_cpu.json),
[`dynamic_service_tiny_qwen2moe.json`](dynamic_service_tiny_qwen2moe.json).

- `tiny-qwen2moe`: logits diff `0.0` both tokens, 4 windows, 48 native
  consumptions, `copied_bytes=0`, 54 external resources, bytes `27648`
  reserved/released/outstanding `0`, corrupt layer diff `1.8157e-5`, post-bind
  failure clean, budget `16784896 -> 0` after close.
- `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M`: logits diff `0.0` both tokens,
  52 windows, 1872 native consumptions, `copied_bytes=0`, 1890 external
  resources, bytes `3610607616` reserved/released/outstanding `0`, corrupt
  layer diff `10.232242`, post-bind failure clean, budget `284409856 -> 0`.
- `InferenceService` integration: token `[8]`, 10 windows, 60 native
  consumptions, `copied_bytes=0`, budget `0` after close.

## Real GPU execution — R12.3 quiescent-boundary regression (new pin)

Evidence: [`cuda_external_experts_tiny_qwen2moe.json`](cuda_external_experts_tiny_qwen2moe.json),
[`cuda_budget_rejection_validation.json`](cuda_budget_rejection_validation.json).

- 6 routed tensors/24 external resources; GPU parity `0.0`, CPU parity
  `9.6075e-6`; 30 native consumptions after overwrite; `copied_bytes=0`;
  overwrite logit diff `0.04974506`; replacement `[0,1]`; release budget
  `12288 -> 10240`; cleanup budget `0`, native `live=0 bound=0 destroyed=24`.
- Admission/budget hardening: 6 validation rejects pre-mutation; one live slice
  preserved across rejected second admission; cleanup budget `0`/native `0`;
  duplicate release/unbind and idempotent cleanup pass.

## Evidence category split

| Category | Result |
|---|---|
| Real GPU execution | RTX 3050 F32 `tiny-qwen2moe`: callback-scoped CUDA demand 2/2 focused tests (direct + service), plus quiescent R12.3 regression 2/2 |
| Real CPU execution | R11.8 callback streaming 3/3 focused tests on new pin |
| Unit/integration tests | workspace 1263 passed / 0 failed / 135 ignored parallel and serial; check/clippy exit 0 |
| Metadata/API-only checks | Public forgeCORE `55166f9` API/docs/native patch/test/evidence inspection; native patch verify-applied/series 13 patches/29 files |
| Unsupported dtype/hardware cases | non-F32 CUDA metadata rejected at bridge construction before budget/device work; no F16/BF16/quantized CUDA execution claimed; F32 RTX 3050 fixture only |
| Not-run / blocked | non-fixture real-model F32 CUDA callback run, F16/BF16/quantized CUDA callback, asynchronous SSD→RAM→VRAM overlap, in-flight decode cancellation hardware test, dense/shared-expert fallback counting, hardware fault-injection/device-loss, 177B, Studio, performance claim |

## Remaining limitations

- Hardware-validated scope is F32 `tiny-qwen2moe` on RTX 3050 only; no
  non-fixture F32 model callback run and no F16/BF16/quantized CUDA callback run.
- Upload is synchronous targeted H2D inside the callback; no asynchronous
  SSD→RAM→VRAM overlap or latency-hiding claim.
- Adapter hardware tests cover injected post-bind failure, stale-generation
  rejection and device-budget rejection; forgeCORE contract hardware tests
  cover panic/cancellation/sole-context safety. Adapter-specific cancellation
  hardware triggering is not separately tested.
- No performance claim; manual validation **NOT TESTED**.
