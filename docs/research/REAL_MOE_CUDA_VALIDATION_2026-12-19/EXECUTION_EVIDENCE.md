# Real-model CUDA execution evidence — DeepSeek-Coder-V2-Lite Q4_K_M

**Classification:** real non-fixture model execution on RTX 3050 (partial GPU offload with CPU model-storage fallback on earlier layers) — not a tiny-fixture result.  
**Manual validation:** **NOT TESTED**.

## 1. Procedure

Ignored test: `crates/ramforge-runtime/tests/real_moe_cuda_execution.rs`  
Required env: `FORGE_REAL_MOE_DEEPSEEK_GGUF=<existing local DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf>`; optional `FORGE_REAL_MOE_GPU_LAYERS` (default `4`). Verified CUDA-enabled native toolchain (`native-cuda-demand-55166f9`, 13 patches / 29 files) and RTX 3050; no downloads/copies/conversions/relocations.

```sh
FORGE_REAL_MOE_DEEPSEEK_GGUF=<existing local DeepSeek Q4_K_M GGUF> \
FORGE_REAL_MOE_GPU_LAYERS=4 \
cargo test -p ramforge-runtime --test real_moe_cuda_execution --locked \
  -- --ignored --nocapture --test-threads=1
```

Result: **1 passed / 0 failed** (elapsed 10.8 s in the final recorded run; JSON `elapsed_ms=10676`). The test:

1. Loads the existing model with `gpu_layers=4` (`effective_gpu_layers=4`, 3 GPU transformer layers = layers 24–26, 24 CPU transformer layers = layers 0–23, output GPU) and decodes a normal partial-GPU baseline (`[1,2]` prompt + `[3]` next token; no callback handler).
2. Constructs `CudaDynamicExpertBridge` with a 256 MiB host expert cache/64 MiB staging config, 1 GiB `SharedMemoryBudget`, 512 MiB `DeviceMemoryBudget`, and installs it on a fresh context. The handler derives GPU/CPU layer placement from the loaded model; CPU layers are skipped from CUDA binding and GPU layers receive callback-scoped upload/bind.
3. Decodes the same prompt/next tokens and compares logits/argmax with the normal baseline.
4. Runs controlled corrupt-upload, partial-binding/fallback, recovery, injected post-bind failure, stale-binding-generation, post-failure recovery and tiny-device-budget rejection phases, checking nested native/budget residue after each.

## 2. Measured evidence (RTX 3050, `gpu_layers=4`)

### Baseline parity and full external binding

- Dynamic external binding vs normal partial-GPU baseline max abs logit diff: **0.0** prompt, **0.0** next token; argmax matches (`prompt`/`next`).
- **52** callback demand windows in full-binding prompt+next decode = 26 MoE layers × 2 decodes: **46 CPU-layer fallback windows** skipped without CUDA binding, **6 GPU-layer external windows** (layers 24–26 × 2). `demand_successes=52`, `demand_failures=0`.
- **141** callback resources registered/uploaded/bound/native-consumed; **141** uploads; **296,468,480** upload bytes (`296,468,480` host-staging bytes charged/released). Native external consumption **141**, `native_copied_bytes_total=0`; every resource report had `placement=external_device`, `immutable=true`, `direct_pointer_binding_verified=true`, `consume_count>0`, `copied_bytes=0`, `released=true`. Binding operations 18 (6 windows × 3 tensors); unbind operations 141.
- Window summary: layer 24 prompt window 36 resources/36 external consumptions/75,694,080 upload bytes; layer 25 prompt window 33/33/69,386,240; layer 26 prompt window 18/18/37,847,040; next-token layer 24/25/26 each 18/18/37,847,040.
- Cache/demand metrics: experts requested 47; cache hits 8, misses 39; cache bytes requested 296,468,480; cache bytes loaded/physical bytes read 246,005,760; upload validation failures 0; upload stream wait total 201,615,208 ns (measured targeted wait total).
- Fallback counters after full binding: `tracked_tensors=78`, `total_routed_tensors=78`, `total_experts=4992`, per-tensor `fallback_bytes == fallback_consumptions × slice_bytes` verified for all 78 tensors; `fallback_consumptions=414`, `fallback_bytes=779,649,024`; **GPU layers 24–26 fallback = 0/0**, **CPU layers fallback = 414 consumptions / 779,649,024 bytes**.
- Raw decode timings (not performance claim): baseline prompt 3392 ms / next 527 ms; callback prompt 1531 ms / next 624 ms. Baseline ran first on cold/warming page cache; no speedup conclusion is possible from this sequence.

### Controlled external-data change (corruption sensitivity)

- Cleared windows; enabled quantized corruption on GPU layer 24 (zeroed quantized uploaded blocks; finite logits); decoded prompt on a fresh context: **3 GPU windows**, **87** external consumptions, `native_copied_bytes_total=0`, finite logits, max abs prompt logit diff from baseline **0.8230342864990234**. Corruption disabled; residue checks zero.

### Partial binding and fallback distinction

With `max_experts_per_tensor=1` on a fresh context:

- Prompt parity vs baseline **0.0** (native model-storage fallback for unbound selected experts still computes the same output).
- External consumption increased by **9** (3 GPU windows × 3 tensors × 1 bound expert); GPU windows 3; each bound 1 expert per tensor.
- GPU-layer fallback increased by **78 consumptions / 164,003,840 bytes**; CPU-layer fallback increased by **801 consumptions / 1,503,608,832 bytes**; cumulative fallback 2094 consumptions / 3,950,870,528 bytes; per-tensor arithmetic verified.
- Restoring full binding and decoding again: parity **0.0**, external consumption increased by **87**, **GPU-layer fallback delta 0/0**, CPU-layer fallback increased by 801 / 1,503,608,832 bytes. This distinguishes native external consumption from native model-storage fallback on both GPU and CPU layers.

### Budgets, failure/rollback and cleanup

- Full-binding bridge counters: device bytes reserved/committed/released **296,468,480/296,468,480/296,468,480**, device peak **75,694,080**, outstanding 0; host staging reserved/released **296,468,480/296,468,480**, peak **3,063,808**, outstanding 0; pending releases 0.
- Injected post-bind failure at GPU layer 24 aborted decode (`demand_failures` +1), rolled back native/budget state; stale binding generation rejected (`stale_binding_rejections` +1), rolled back; each phase left native live/bound/copied `0/0/0`, native resources empty, streaming active/registered/bound/copy counts zero, bridge active/pending/outstanding zero and device budget used zero.
- Post-failure recovery decoded again with parity **0.0**, 3 GPU windows and **87** external consumptions, then verified zero residue.
- Tiny-device-budget bridge (1 byte device budget): rejection before any callback resource registration/upload (`device_budget_rejections=1`, `callback_resources_registered=0`, `device_bytes_outstanding=0`), native residue zero; host budget used 67,108,864 before close due cache load then 0 after bridge close; device budget 0 after close.
- Final close: host budget used **313,114,624 -> 0** (peak **316,178,432**; all categories zero after close); device budget used **0 -> 0**, reservation/committed counts 0; native live/bound/copied 0/0/0, destroyed resources **141**; runtime `current_owned_bytes=0`, `current_registered_bytes=0`, `inflight_operations=0`, `active_leases=0`, `active_bindings=0`; runtime high-water owned 77,316,096 bytes / registered 75,694,080 bytes (raw allocator high water, not a current leak).
- Final cumulative counters: demand requests 204, failures 2 (injected post-bind + stale binding; both aborted/rolled back), completed releases 202, release failures 0, CPU fallback windows 184, external consumptions 411, copied bytes 0.

## 3. Interpretation and limitations

- This is real local DeepSeek-Coder-V2-Lite execution on CUDA with callback-scoped external quantized routed experts, native direct consumption and real fallback counters; no tiny fixture substitution.
- It uses **partial GPU offload**: only GPU-resident layers 24–26 use external CUDA expert slices; CPU layers 0–23 execute from native model storage and are counted by native fallback counters once the model's fallback tables initialize (the first decode's CPU layers before layers 24–26 register are not yet tracked, which is why full-binding fallback 414 corresponds to the second decode's 23 CPU MoE layers × 6 used experts × 3 tensors).
- Supported routed dtypes in this adapter are strictly `F32`, `Q4_K`, `Q5_0`, `Q8_0`; F16/BF16/other quantized dtypes are not claimed. Qwen3.8-177B was not loaded/executed.
- No async overlap, in-flight cancellation hardware test, hardware fault injection/device-loss, shared/dense fallback accounting, performance improvement or 177B/Studio claim. Manual validation **NOT TESTED**.
- Sanitized raw JSON: [`results/real_moe_deepseek_cuda_execution.json`](results/real_moe_deepseek_cuda_execution.json).
