# Real local MoE compatibility matrix and selected target

**Decision date:** `2026-12-19`  
**Candidates:** existing local non-fixture model artifacts only; no downloads/copies/conversions/relocations; 177B target must not be forced to run.  
**Reference implementation:** RAMforge baseline `3008d85ec8f402fb31f143b96883f3f4bfd00da7` plus this campaign's minimal adapter changes; forgeCORE pin `55166f98327187c45be245c7b734e90555ab2192` unchanged; hardware RTX 3050 Laptop GPU (4096 MiB VRAM) + 15 GiB host RAM.

## 1. Compatibility matrix

| Requirement | DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M | Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M | Outcome |
|---|---|---|---|
| Local availability | Present; 1 file, 10,364,416,768 bytes (9.653 GiB) | Present; 2 shards, 80,086,292,992 bytes (74.586 GiB) | Existing artifacts only |
| Architecture | `deepseek2`; MLA (`kv_lora_rank=512`, key 192, value 128, heads 16/16, RoPE YaRN factor 40, context 163840); 1 leading dense layer | `qwen4exp`; heads 24 / KV 2, key/value 256, QSA indexer (4 heads, key 128), PLE embedding 160, context 262144 | DeepSeek supported by pinned forgeCORE/native CPU and partial GPU execution; `qwen4exp` not in RAMforge validated capability registry |
| MoE structure | 27 layers, 64 experts, 6 used, 2 shared experts, FF 1408; routed layers 1–26 | 48 layers, 512 experts, 10 used, FF 640, shared FF 640 | Both metadata-classify as MoE |
| Routed tensors | 78: 26 `ffn_down_exps` + 26 `ffn_gate_exps` + 26 `ffn_up_exps`; 9,527,361,536 routed bytes | 144: 48 each `ffn_down_exps`/`ffn_gate_exps`/`ffn_up_exps`; 48,444,211,200 routed bytes | Both parse in `GgufDataSource`/`ExpertCatalog` with 0 payload bytes read |
| Routed dtypes/shapes (file-order dims) | 52 `Q4_K` `[2048,1408,64]`; 14 `Q5_0` `[1408,2048,64]`; 12 `Q8_0` `[1408,2048,64]`; zero F32 | 96 `IQ2_S` `[2560,640,512]`; 48 `IQ4_NL` `[640,2560,512]`; zero F32 | DeepSeek dtypes are in the validated callback set; Qwen dtypes rejected before budget/device work |
| Exact per-expert byte geometry | F32 2048×1408×4; Q4_K 1,622,016 B; Q5_0 1,982,464 B; Q8_0 3,063,808 B | Not reached: `IQ4_NL`/`IQ2_S` unsupported in callback `DType`/matrix validator | RAMforge computes ggml row size from public `DType::{block_len,type_size}` and validates GGUF tensor byte length |
| Model execution support | Pinned forgeCORE CPU and partial CUDA execution validated; prior R11.8 real CPU streaming baseline | `forgecore_execution_supported=false`; `qwen4exp` not in RAMforge capability registry | Qwen not executable through validated paths; metadata-only |
| Memory/hardware feasibility | 9.653 GiB file / 9.527 GB routed tensors; full GPU offload cannot fit 4 GiB VRAM; bounded partial offload with last 3 MoE layers on GPU works on RTX 3050 | ~74.6 GiB file, ~30.3 GiB estimated active weights; exceeds 4 GiB VRAM and practical 15 GiB host budget; explicitly forbidden target | DeepSeek feasible with partial placement; Qwen infeasible |
| Callback admission/execution | **Accepted** for validated routed dtypes; real test executed 52 callback windows (46 CPU fallback + 6 GPU external), 141 resources, 141 native consumptions, copied bytes 0 | **Rejected** `Unsupported`: `routed tensor 'blk.0.ffn_down_exps.weight' has unsupported GGML dtype IQ4_NL` | DeepSeek selected and validated; Qwen rejected metadata-only |
| Selection | **Selected** | **Rejected; not loaded/executed** | Only DeepSeek satisfies real local MoE + supported execution + validated native callback dtype/layout + bounded hardware feasibility |

## 2. Why DeepSeek was selected and what changed

- It is the only local non-fixture MoE with a supported runtime path and actual CPU baseline evidence.
- forgeCORE's independent contract audit in forgeCORE issue #4 (T+30/T+75 audit comment on 2026-12-19) confirmed the public `GpuExpertBufferDescriptor`/native matrix path already accepts the DeepSeek dtype classes (`Q4_K`, `Q5_0`, `Q8_0`) and shapes with block-row validation; synthetic probes on both sides verified MLA/routed callback shape behavior and dtype mix. No forgeCORE API or native patch change was required.
- RAMforge's F32-only policy guard and all-GPU handler were the RAMforge-side blockers:
  1. `build_tensor_metadata` now admits only the strict validated dtype set `{F32, Q4_K, Q5_0, Q8_0}`. It computes per-expert slice bytes with exact ggml geometry (`block_len`, `type_size`, `is_quantized`) and requires `descriptor.byte_length == slice_bytes * n_expert`. Unknown/unvalidated dtypes remain rejected before any budget/device work; quantized data is never reinterpreted as F32. Added unit tests pin the strict policy and DeepSeek slice sizes.
  2. `install_on_session` queries loaded model layer placement via `layer_is_cpu`; the handler uploads/binds only GPU-resident MoE layers (layers 24–26 with `gpu_layers=4`) and returns valid callback windows without cache/device work for CPU layers (layers 1–23), which execute from native model storage and are counted as fallback. Existing all-GPU F32 tiny-fixture behavior and R11.8/R12.3 paths are preserved.
  3. Quantized corruption testing zeroes uploaded quantized blocks (keeps scales/quants finite) while preserving the existing F32 `0.5f32` upload mutation.

## 3. Qwen177 rejection (metadata-only)

- `ramforge inspect` parsed the merged 2-shard metadata (1224 tensors, exit 0), and `ExpertCatalog` succeeded (48 routed layers, 24,576 expert slots, 48,444,211,200 routed bytes, 0 payload bytes read).
- Callback admission rejected the first routed tensor `blk.0.ffn_down_exps.weight` (`IQ4_NL`) as `Unsupported`; its other routed dtype `IQ2_S` is also unsupported. Host/device budgets and runtime owned/registered/in-flight counters remained zero.
- `qwen4exp` is not in RAMforge's validated execution capability registry and the 177B artifact (~74.6 GiB, ~30.3 GiB active estimate) is far beyond the RTX 3050 and host memory. It was never loaded or executed; forcing the 177B target is prohibited.

## 4. Remaining limits and missing conditions for broader coverage

1. **Validated dtype scope is intentionally narrow:** `F32` (tiny fixture + unit policy) and `Q4_K`, `Q5_0`, `Q8_0` (real DeepSeek hardware execution). F16/BF16, other quant types, and `IQ2_S`/`IQ4_NL` are rejected/not claimed; adding them requires public forgeCORE contract/native layout/scale support plus separate RAMforge validation and hardware evidence.
2. **Partial placement policy:** the real test validated `gpu_layers=4` only (3 GPU transformer/MoE layers + output; 24 CPU transformer layers). Full DeepSeek GPU offload cannot fit 4 GiB VRAM; different partial placements, larger contexts/batches, other hardware and more models remain untested.
3. **Async/overlap/cancellation/faults:** no async SSD→RAM→VRAM overlap, in-flight kernel cancellation hardware test, device-loss/hardware fault injection, dense/shared-expert fallback coverage or performance improvement claim.
4. **Qwen177/other architectures:** `qwen4exp` and uncatalogued dtypes require future capability/contract validation; Qwen177 remains infeasible and do-not-run under this scope.
5. **Manual validation:** **NOT TESTED**.
