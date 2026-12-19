# Metadata-only admission audit and Qwen177 blocker

**Classification:** metadata-only audit — **not** model execution. Real DeepSeek hardware execution is documented separately in [`EXECUTION_EVIDENCE.md`](EXECUTION_EVIDENCE.md).  
**Manual validation:** **NOT TESTED**.

## 1. Procedure

Ignored test: `crates/ramforge-runtime/tests/real_moe_compatibility_audit.rs`  
Required env variables (existing local paths only; no absolute paths committed):

- `FORGE_REAL_MOE_DEEPSEEK_GGUF` → existing `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf`
- `FORGE_REAL_MOE_QWEN177_GGUF` → existing first shard of `Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M`

```sh
FORGE_REAL_MOE_DEEPSEEK_GGUF=<existing DeepSeek GGUF> \
FORGE_REAL_MOE_QWEN177_GGUF=<existing Qwen177 first shard GGUF> \
cargo test -p ramforge-runtime --test real_moe_compatibility_audit --locked \
  -- --ignored --nocapture --test-threads=1
```

The test opens metadata/descriptors with `GgufDataSource`, builds `ExpertCatalog`, enables payload profiling, computes routed tensor statistics and then calls the actual `CudaDynamicExpertBridge::new_with_budgets` constructor. It never creates a session, opens a context, decodes tokens or executes payloads. Observed metadata elapsed times in the JSON are not performance evidence.

## 2. Observed results

| Artifact | Architecture / routed descriptors | Catalog facts | Bridge admission result |
|---|---|---|---|
| `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` | `deepseek2`; 78 routed tensors across 26 layers: 52 `Q4_K` `[2048,1408,64]`, 14 `Q5_0` `[1408,2048,64]`, 12 `Q8_0` `[1408,2048,64]`; zero F32 | 26 routed layers, 1664 expert slots, 9,527,361,536 routed bytes, **0 payload bytes read** | **Admitted** for strict validated dtype set (`F32`, `Q4_K`, `Q5_0`, `Q8_0`) with exact ggml row-size/length checks; metadata bridge constructed/closed; host/device budgets 0, runtime owned/registered/in-flight 0/0/0 |
| `Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M` | `qwen4exp`; 144 routed tensors across 48 layers: 96 `IQ2_S` `[2560,640,512]`, 48 `IQ4_NL` `[640,2560,512]`; zero F32 | 48 routed layers, 24,576 expert slots, 48,444,211,200 routed bytes, **0 payload bytes read** | **Rejected `Unsupported`**: `routed tensor 'blk.0.ffn_down_exps.weight' has unsupported GGML dtype IQ4_NL`; host/device budgets 0; runtime owned/registered/in-flight 0/0/0 |

Full sanitized output: [`results/real_moe_metadata_admission_audit.json`](results/real_moe_metadata_admission_audit.json).

## 3. Qwen177 blocker

- Its routed dtypes `IQ4_NL` and `IQ2_S` are not mapped by the validated callback `DType`/matrix set; RAMforge rejects them before any budget/device work and never reinterprets them as F32.
- `qwen4exp` is not in RAMforge's validated execution capability registry (`forgecore_execution_supported=false`), and legacy unsupported tensor formats were reported as `IQ4_NL`, `IQ3_S`, `IQ2_S`.
- The artifact is 80,086,292,992 bytes (74.586 GiB) across two shards with an estimated active weight footprint of 32,577,233,920 bytes (~30.34 GiB), far exceeding the RTX 3050 4 GiB VRAM and practical 15 GiB host environment. The campaign explicitly prohibits forcing the 177B target; it was metadata-only and never loaded or executed.
- Supporting Qwen177 or larger MoE models remains future work requiring a separately coordinated public forgeCORE contract/native dtype/layout implementation, RAMforge admission mapping and hardware/memory strategy. No such support is claimed here.
