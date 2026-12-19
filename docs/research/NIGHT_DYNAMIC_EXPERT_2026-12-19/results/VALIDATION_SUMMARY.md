# NIGHT-DYNAMIC-EXPERT-2026-12-19 — validation summary

**Code revision validated:** `7d13422` (campaign baseline `7c65486`; feature
commits `e49568f`, `f3ad26e`; service test `e27db95`; diagnostics cleanup
`7d13422`). Documentation/evidence commit is additive.  
**Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1`; pinned
forgeCORE `52dd15a949915c27042aa3f603487ee4bf8dffba`; native tree
`native-r1211` with `build-cuda`; CUDA library path from the cached local
toolchain. Real-model tests used existing local files referenced only through
environment variables:
`FORGE_TINY_QWEN2MOE=<local tiny-qwen2moe fixture>` and
`FORGE_TEST_MODEL=<local DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf>` (no
model download, no local paths committed).  
**GPU:** NVIDIA GeForce RTX 3050 Laptop GPU, driver `620.85.02`, reported
memory total `4096 MiB` (CUDA_VISIBLE_DEVICES=0).  
**Manual validation:** NOT TESTED.

## Commands and results (native environment exported as above)

| Command | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | exit 0 (`Finished dev profile`); pre-existing manifest/unused-mut warnings only |
| `cargo clippy --workspace --all-targets --locked` | exit 0; pre-existing workspace warnings remain; no warnings in new campaign files (`dynamic_expert.rs`, `cuda_external_experts.rs`) after the derive cleanup |
| `cargo test --workspace --locked --lib --tests` | exit 0; **1263 passed, 0 failed, 132 ignored** across 39 top-level test-binary result lines |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | exit 0; **1263 passed, 0 failed, 132 ignored** across 39 top-level test-binary result lines |
| `cargo test -p ramforge-runtime --lib --locked` | exit 0; 963 passed, 0 failed, 2 ignored |
| `cargo test -p ramforge-runtime --test dynamic_expert_real --locked -- --ignored --nocapture --test-threads=1` | exit 0; **3 passed, 0 failed** (tiny fixture + DeepSeek CPU + service integration) |
| `cargo test -p ramforge-runtime --test cuda_external_experts_real --locked -- --ignored --nocapture --test-threads=1` | exit 0; **1 passed, 0 failed** (RTX 3050 tiny-qwen2moe F32 quiescent-boundary run) |

## Focused real-test results

### Priority A — R11.8 callback-scoped CPU external streaming

- **tiny-qwen2moe** (`results/dynamic_tiny_qwen2moe.json`): baseline token
  argmax `28`/`18`; dynamic argmax `28`/`18`; max logit diff `0.0`/`0.0`;
  4 windows (2 layers/token); native consumptions `48`;
  `native_copied_bytes_total=0`; 54 resources registered/unbound/unregistered;
  external bytes `27648` reserved/released, outstanding `0`, peak `3072`;
  corrupt first-layer external buffer logit diff `1.8157e-5`; post-bind failure
  `demand_failures=1`, outstanding `0`, native active/registered/bound `0`;
  close cancelled windows `0`; budget before close used `16784896`
  (experts `7680`, staging `16777216`), after close used `0`.
- **DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M CPU**
  (`results/dynamic_deepseek_coder_v2_lite_cpu.json`): architecture
  `deepseek2 16B Q4_K - Medium`, 64 experts/6 used, 27 layers; baseline vs
  dynamic argmax `185`/`185`, max logit diff `0.0`/`0.0`; 52 windows
  (26 MoE layers × 2 tokens); native consumptions `1872`;
  `native_copied_bytes_total=0`; 1890 external resources;
  external bytes `3610607616` reserved/released, outstanding `0`, peak
  `37847040`; cache misses `624`, bytes loaded `3572760576`; corrupt
  first-layer logit diff `10.232242`; post-bind failure `demand_failures=1`,
  outstanding `0`, native active/registered/bound `0`; close cancelled windows
  `0`; budget before close used `284409856` (experts `267632640`, staging
  `16777216`), peak `322256896`, after close used `0`.
- **InferenceService integration tiny fixture**
  (`results/dynamic_service_tiny_qwen2moe.json`): `InferenceService`
  load/session/generate through `with_dynamic_expert_boundary`; token id `[8]`;
  demand requests `10`; native consumptions `60`;
  `native_copied_bytes_total=0`; external bytes reserved `30720`; bounded
  evidence context state active/registered/bound `0`, no active resources;
  budget used `0` after close.

### Priority B — R12.3 CUDA external experts (quiescent-boundary only)

- **RTX 3050 tiny-qwen2moe F32**
  (`results/cuda_external_experts_tiny_qwen2moe.json`): 6 routed tensors,
  24 resources registered; budget used `12288` bytes; duplicate/wrong-dtype/
  bound-release/stale-generation requests rejected; baseline GPU argmax `18`,
  CPU argmax `18`, streamed argmax `18`; GPU parity max logit diff `0.0`, CPU
  parity `9.6075e-6`; 15 consumed resources, total native consumptions `30`
  after in-place overwrite; `native_copied_bytes=0`; overwrite max logit diff
  `0.04974506`; 24 overwrite operations/`12288` bytes; bounded replacement to
  experts `[0,1]`; explicit release of 4 resources finalized budget
  `12288 → 10240` (`resources_after_release=20`, `release_finalized=4`);
  cleanup complete with budget `0`, native
  `live=0 bound=0 consumed=30 copied=0 destroyed=24`. This is
  quiescent-boundary group binding, not callback-scoped CUDA demand loading.

## Limitations / untested boundaries

- Callback-scoped CUDA demand-time upload/binding during active decode remains
  missing in pinned public forgeCORE contract (handoff issue #10 / proposed
  forgeCORE issue #2); not implemented in RAMforge.
- Async SSD→RAM→VRAM overlap, quantized/F16/BF16 CUDA external-expert support
  and hardware parity, native model-storage fallback counters, mutable expert
  resources, in-flight CUDA expert cancellation, hardware fault
  injection/device-loss recovery, 177B inference and Studio work remain
  deferred/unimplemented; no performance claim is made.
- No model downloads; no forgeCORE/RAMforge-Studio/root-Forge source edits; no
  dependency pin change; manual validation NOT TESTED.
