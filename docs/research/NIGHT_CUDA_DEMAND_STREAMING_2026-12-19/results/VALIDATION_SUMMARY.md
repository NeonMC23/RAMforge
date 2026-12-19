# NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 — validation summary

**RAMforge code revision validated:** `bfe496cd2876b4c86d44441056c536d931e430a1`
(`fix(experts): harden external CUDA expert admission and rollback tests`,
on top of baseline `40f3a29422df865ac798a7335f78c32735f336fa`); documentation
commit(s) are additive after this code revision.  
**Dependency pin:** forgeCORE R14
`52dd15a949915c27042aa3f603487ee4bf8dffba` (`native-r1211`), unchanged;
public forgeCORE `98dfd56e73ace4dd47bbe22f1877c5af538b28ca` observed and not
adopted.  
**Toolchain:** Rust/Cargo `1.100.1`; `FORGE_LLAMA_DIR` pinned native
`native-r1211` with `build-cuda`; local CUDA toolchain; RTX 3050 Laptop GPU
driver `620.85.02`, `CUDA_VISIBLE_DEVICES=0`.  
**Models/fixtures:** existing local files referenced only through environment
variables: `FORGE_TINY_QWEN2MOE=<local tiny-qwen2moe F32 fixture>` and
`FORGE_TEST_MODEL=<local DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf>`; no
downloads, no local paths committed.  
**Manual validation:** **NOT TESTED**.

## 1. Commands and results

| Command | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | exit 0 (pre-existing manifest/unused-mut warnings only) |
| `cargo clippy --workspace --all-targets --locked` | exit 0; pre-existing workspace warnings only; no new warnings in changed campaign files |
| `cargo test --workspace --locked --lib --tests` (model-test override env unset) | exit 0; **1263 passed, 0 failed, 133 ignored** across 39 top-level result lines |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` (same env hygiene) | exit 0; **1263 passed, 0 failed, 133 ignored** across 39 top-level result lines |
| `cargo test -p ramforge-runtime --test dynamic_expert_real --locked -- --ignored --nocapture --test-threads=1` | exit 0; **3 passed, 0 failed** (R11.8 CPU regression) |
| `cargo test -p ramforge-runtime --test cuda_external_experts_real --locked -- --ignored --nocapture --test-threads=1` | exit 0; **2 passed, 0 failed** (RTX 3050 quiescent-boundary regression + admission/budget hardening) |

The workspace test run intentionally unsets focused `FORGE_TEST_MODEL` /
`FORGE_TINY_QWEN2MOE` overrides because existing `gguf_fixture` tests also read
`FORGE_TEST_MODEL` with a distinct tiny llama expectation; focused tests set
the model paths explicitly.

## 2. Real GPU execution (RTX 3050) — quiescent-boundary only

Evidence files:
[`cuda_external_experts_tiny_qwen2moe.json`](cuda_external_experts_tiny_qwen2moe.json),
[`cuda_budget_rejection_validation.json`](cuda_budget_rejection_validation.json).

### 2.1 `tiny-qwen2moe` F32 external-expert consumption regression

- 6 routed tensors, 24 external device resources registered; all bound before
  decode at explicit quiescent boundaries (not callback-scoped).
- GPU baseline parity max logit diff `0.0`; CPU baseline parity `9.6075e-6`;
  token argmax `18` for GPU baseline, CPU baseline and streamed external run.
- 15 consumed resources / **30 native consumptions** after in-place overwrite;
  `native_copied_bytes=0`; overwrite logit diff `0.04974506`.
- Bounded replacement to experts `[0,1]`; stale-generation bind rejected with
  previous bindings unchanged; bound resource release rejected; duplicate
  release returns `NotFound`; duplicate unbind returns `InvalidState` without
  changing budget.
- Explicit release of 4 second-tensor resources finalized budget
  `12288 -> 10240` bytes; cleanup complete with budget `0`, native
  `live=0 bound=0 consumed=30 copied=0 destroyed=24`; idempotent second cleanup
  complete with budget `0`.

### 2.2 Admission/budget hardening on real RTX 3050

- Device budget capacity set to exactly one slice (`512` bytes).
- Six invalid admission requests rejected before any budget/device/native
  mutation (wrong layer prefix, mismatched tensor name/suffix, non-F32 dtype,
  zero shape dimension, out-of-range expert, wrong byte length); budget
  allocation/reservation/rejection counts remained `0`, native resources `0`.
- First valid slice admitted and committed: budget used `512`, reservation
  count `1`, allocation count `1`, native live resources `1`.
- Second valid slice rejected by `DeviceMemoryBudget` with
  `InsufficientCapacity` before allocation/upload/registration: budget used
  stayed `512`, reservation count `1`, rejection count `1`, manager
  `budget_rejections=1`, `resources_registered_total=1`, `resources_live=1`,
  native live resources stayed `1`.
- Cleanup released the live slice: `cleanup_complete=true`, budget used `0`,
  release count `1`, final native live/bound `0`; budget accounting verified
  `ok`.

**Limitation:** this is quiescent-boundary external group binding and
pre-decode consumption; it is **not** callback-scoped CUDA demand-time
upload/binding and does not prove CUDA fallback counters or active-decode
demand causality.

## 3. Real CPU execution — R11.8 callback-scoped regression

Evidence files:
[`dynamic_tiny_qwen2moe.json`](dynamic_tiny_qwen2moe.json),
[`dynamic_deepseek_coder_v2_lite_cpu.json`](dynamic_deepseek_coder_v2_lite_cpu.json),
[`dynamic_service_tiny_qwen2moe.json`](dynamic_service_tiny_qwen2moe.json).

- `tiny-qwen2moe`: baseline vs dynamic logits diff `0.0` both tokens; 4
  windows; 48 native consumptions; `native_copied_bytes_total=0`; 54 external
  resources registered/unbound/unregistered; bytes `27648`
  reserved/released/outstanding `0`; corrupt first-layer logit diff
  `1.8157e-5`; injected post-bind failure `demand_failures=1`, outstanding `0`;
  bridge close cancelled windows `0`; budget `16784896 -> 0`.
- `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M`: baseline vs dynamic logits diff
  `0.0` both tokens; 52 windows; 1872 native consumptions;
  `native_copied_bytes_total=0`; 1890 external resources; bytes
  `3610607616` reserved/released/outstanding `0`; corrupt first-layer logit
  diff `10.232242`; injected post-bind failure clean; bridge close cancelled
  windows `0`; budget `284409856 -> 0`.
- `InferenceService` tiny fixture load/session/generate: token `[8]`, 10 demand
  windows, 60 native consumptions, `native_copied_bytes_total=0`, bounded
  evidence active/registered/bound `0` with no live resources, budget `0`
  after close.
- The CPU reorder change (`usize` conversion before external host reservation)
  preserves all observed outputs/accounting.

## 4. Evidence category split

| Category | Result |
|---|---|
| Real GPU execution | RTX 3050 `tiny-qwen2moe` F32 quiescent-boundary binding/consumption + budget/validation hardening passed (2/2 focused tests) |
| Real CPU execution | R11.8 callback-scoped CPU host expert streaming passed on tiny fixture and DeepSeek Q4_K_M (3/3 focused tests) |
| Unit/integration tests | workspace lib/tests 1263 passed / 0 failed / 133 ignored in parallel and serial |
| Metadata/API-only checks | Public forgeCORE compare `52dd15a...98dfd56` and source/test audit completed; no public callback-scoped CUDA demand API, no fallback counter (documented in `CONTRACT_AUDIT_MATRIX.md`) |
| Unsupported dtype/hardware cases | F16/non-F32 CUDA expert admission rejected before budget/device work; no quantized/F16/BF16 CUDA execution claimed; only F32 RTX 3050 hardware evidence observed |
| Not-run / blocked | Callback-scoped CUDA demand-time upload/binding during active decode, callback-scoped CUDA cancellation/failure rollback, native model-storage fallback counters, async SSD→RAM→VRAM overlap, quantized CUDA experts, mutable expert resources, in-flight CUDA cancellation, hardware fault injection/device-loss recovery, 177B inference, Studio work, performance measurement |

## 5. Remaining blockers / untested

- No verified public forgeCORE revision provides callback-scoped CUDA
  demand-time expert upload/binding during active decode; proposed issue #2 is
  Backlog and not implemented.
- No native fallback/coverage counters in forgeCORE contract version 1.
- Public `98dfd56` release-counter sync fix `e6ab431` is not in the pinned
  `52dd15a`; no pin change was made.
- Manual validation remains **NOT TESTED**.
