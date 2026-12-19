# Local model inventory — existing artifacts only

Inventory performed `2026-12-19` against the existing local model store using `ramforge inspect --json` (metadata and tensor descriptors only; no downloads, copies, conversions, relocations or payload execution). All 14 unique model directories parsed with exit code 0. Existing duplicate copies outside the store and synthetic test fixtures were not counted as new model artifacts and were not modified.

**Total unique model directories:** 14  
**MoE families:** 2 (`DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M`, `Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M`)  
**MoE families with F32 routed experts:** 0 (DeepSeek uses hardware-validated `Q4_K`/`Q5_0`/`Q8_0`; Qwen177 uses rejected `IQ2_S`/`IQ4_NL`)  
**Non-MoE families:** 12 (dense/audio/vision/TTS/non-text)

| # | Model artifact label | Architecture | Files / size (GiB) | Structure | Quantization / tensor types | RAMforge inspect / capability | MoE evaluation |
|---:|---|---|---|---|---|---|---|
| 1 | `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` | `deepseek2` | 1 / 9.653 | MoE: 27 layers (1 leading dense), 64 experts, 6 used, 2 shared, MLA (`kv_lora_rank=512`, key 192, value 128), 377 tensors | mostly Q4_K_M: F32 108, Q4_K 229, Q5_0 14, Q6_K 13, Q8_0 13; **routed experts non-F32** | rc 0; `forgecore_execution_supported=true`; metadata catalog 26 routed layers, 1664 expert slots, 9,527,361,536 routed bytes | **Selected target; validated real-model partial-offload CUDA callback execution passed on RTX 3050** |
| 2 | `Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M` | `qwen4exp` | 2 shards / 74.586 | MoE: 48 layers, 512 experts, 10 used, shared FF 640, head 24 / KV 2, QSA indexer (`indexer.head_count=4`, key 128), PLE embedding 160, context 262144, 1224 tensors | mostly IQ2_M: F32 388, BF16 24, F16 1, IQ2_S 362, IQ3_S 13, IQ4_NL 97, Q4_K 48, Q5_K 1, Q6_K 193, Q8_0 97; **routed experts non-F32** | rc 0 metadata/descriptors; `forgecore_execution_supported=false` (`qwen4exp` not in RAMforge capability registry); legacy unsupported formats `IQ4_NL`, `IQ3_S`, `IQ2_S`; catalog 48 routed layers, 24,576 expert slots, 48,444,211,200 routed bytes | **Rejected metadata-only; not loaded/executed (unsupported dtypes/arch + infeasible memory; do-not-force 177B target)** |
| 3 | `Idol-Q8_0-0.9B` | `idol` | 1 / 0.901 | Dense/non-text (image-to-3D); 1690 tensors | F32 1076, Q8_0 422, F16 125, I64 67 | rc 0; `forgecore_execution_supported=false` | Excluded: no experts, unsupported architecture/domain |
| 4 | `LFM3-1.7B-Q8_0` | `lfm3` | 1 / 1.719 | Dense 24 layers; 287 tensors | F32 133, Q8_0 154 | rc 0; `forgecore_execution_supported=false` (not in registry) | Excluded: no experts |
| 5 | `gpt-neox-20b.i1-Q4_K_M` | `gptneox` | 1 / 12.233 | Dense 44 layers; 532 tensors | F32 354, Q4_K 111, Q5_K 44, Q6_K 23 | rc 0; `forgecore_execution_supported=true` | Excluded: dense, no routed experts |
| 6 | `phonon-40m-en` | none/TTS | 2 quants / 0.126 | Non-MoE TTS; no decoder block count | Q4_K and Q8_0 variants | rc 0; `forgecore_execution_supported=false` | Excluded: no experts, TTS |
| 7 | `phonon-40m-fr` | none/TTS | 2 quants / 0.126 | Non-MoE TTS; no decoder block count | Q4_K and Q8_0 variants | rc 0; `forgecore_execution_supported=false` | Excluded: no experts, TTS |
| 8 | `phonon-40m-multilingual` | none/TTS | 2 quants / 0.126 | Non-MoE TTS; no decoder block count | Q4_K and Q8_0 variants | rc 0; `forgecore_execution_supported=false` | Excluded: no experts, TTS |
| 9 | `qwen2.5-1.5b-instruct-q4_0` | `qwen2` | 1 / 0.993 | Dense 28 layers; 339 tensors | mostly Q4_0: F32 141, Q4_0 197, Q6_K 1 | rc 0; `forgecore_execution_supported=true` | Excluded: dense |
| 10 | `qwen2.5-7b-instruct-q4_k_m` | `qwen2` | 2 shards / 4.361 | Dense 28 layers; 339 tensors | mostly Q4_K_M: F32 141, Q4_K 169, Q6_K 29 | rc 0; `forgecore_execution_supported=true` | Excluded: dense |
| 11 | `qwen2.5-coder-32b-instruct-q4_k_m` | `qwen2` | 1 / 18.488 | Dense 64 layers; 771 tensors | mostly Q4_K_M: F32 321, Q4_K 385, Q6_K 65 | rc 0; `forgecore_execution_supported=true` | Excluded: dense (and likely capacity-bound on 4 GiB) |
| 12 | `SmolLM2-135M-Instruct-Q4_K_M` | `llama` | 1 / 0.098 | Dense 30 layers; 272 tensors | mixed: F32 61, Q4_K 16, Q5_0 166, Q6_K 14, Q8_0 15 | rc 0; `forgecore_execution_supported=true` | Excluded: dense |
| 13 | `whisper-large-v3-Q4_K_M` | `whisper` | 1 / 0.929 | Audio encoder/decoder; 1261 tensors | F32 748, Q4_K 416, Q6_K 1, Q8_0 96 | rc 0; `forgecore_execution_supported=false` | Excluded: no experts, audio |
| 14 | `whisper-large-v3-Q8_0` | `whisper` | 1 / 1.554 | Audio encoder/decoder; 1261 tensors | F32 748, Q8_0 513 | rc 0; `forgecore_execution_supported=false` | Excluded: no experts, audio |

## Notes

- **Estimate, not execution evidence:** model sizes, layer/expert counts, type counts and memory figures are GGUF metadata/descriptor arithmetic. Architecture metadata alone never establishes execution compatibility.
- **MoE candidates:** only rows 1 and 2 have `*_exps.weight` routed-expert tensors. Row 1 has 78 routed tensors across layers 1–26; row 2 has 144 routed tensors across layers 0–47. Neither has any F32 routed tensor.
- **Synthetic fixtures excluded:** `tiny-qwen2moe` (32 KiB, `qwen2moe`, 2 layers, 4 experts, 2 used, 6 F32 routed tensors) is a synthetic test fixture used for prior R11.8/R12.3/callback CUDA tests. It is not a real model candidate. Other local vocabulary/test fixtures are likewise not model candidates.
- **Existing duplicates:** duplicate copies of some artifacts already existed in other local directories; they were identified by name/size and not double-counted, moved, copied or modified. Public documentation records no private absolute paths.
- Machine-readable sanitized data: [`results/local_model_inventory.json`](results/local_model_inventory.json).
