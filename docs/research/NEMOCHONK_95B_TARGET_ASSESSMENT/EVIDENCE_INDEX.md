# N0 NemoChonk target characterization — evidence index

**Campaign:** `N0-NEMOCHONK-TARGET-CHARACTERIZATION`  
**Baseline:** RAMforge `main` `1305190395c230cf9a2afc51ffff2f4dee28d184` (docs-only N0 changes follow)  
**Pin:** forgeCORE `55166f98327187c45be245c7b734e90555ab2192` unchanged; pinned native tree verified at upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 files  
**Manual validation:** **NOT TESTED**  
**Model access:** read-only metadata/header inspection only; no full-model load or inference attempt; absolute local model path intentionally omitted from public documentation.

Machine-readable sanitized evidence: [`evidence/derived_metadata.json`](evidence/derived_metadata.json).

## 1. Tool execution evidence (metadata-only)

A pre-existing `target/debug/ramforge` CLI (`ramforge 0.1.0`; 236,820,136 bytes; built before this docs-only campaign) was run with `LD_LIBRARY_PATH` pointing to the pre-existing verified pinned native build (`native-cuda-demand-55166f9`, 13-patch / 29-file series). No rebuild, pin change, native change or source edit was performed. The default sibling native build was not used because it predates required callback-contract symbols; an initial invocation with it failed at loader symbol resolution before any model command ran.

| Evidence ID | Command (public placeholders only) | Result | Key observed facts |
|---|---|---|---|
| E-CLI-01 | `ramforge --version` | rc 0 | `ramforge 0.1.0` |
| E-CLI-02 | `ramforge inspect <LOCAL_MODEL_DIR> --json --max-tensors 2000` | rc 0; ~1.2 s; 23 MB JSON | 1,048 tensors, `tensors_truncated=false`; 2 shards; architecture `nemochonk`; 67 metadata keys; 40 layers; embedding 3,072; context 1,048,576; vocab 262,144; experts 512 / used 10; `execution_supported=false`, `forgecore_execution_supported=false`; unsupported tensor formats `["MXFP4"]`; file total 53,382,844,864; reported tensor bytes 56,182,139,452. |
| E-CLI-03 | `ramforge moe inspect <LOCAL_MODEL_DIR> --json` | rc 0; ~0.6 s | 28 MoE layers; 512 experts / 10 used; `total_routed_bytes=50,734,301,184`; `total_shared_bytes=748,683,264`; `per_expert_max_bytes=3,538,944`; `active_fraction_bps=195`; `capacity_slots=256`; `executable=false`; blocker: native page API operates on whole tensor indices and routing is observable only after top-k. |
| E-CLI-04 | `ramforge moe catalog <LOCAL_MODEL_DIR> --json` | rc 1; ~0.4 s | `Error: expert metadata unavailable: expert:3:0: tensor 'blk.3.ffn_down_exps.weight' outermost dimension 1 disagrees with expert_count 512`. |
| E-CLI-05 | `ramforge kv inspect <LOCAL_MODEL_DIR> --json` | rc 0; ~0.3 s | Architecture `nemochonk`, layers 40, query_heads 16, kv_heads 16, head_dim_k/v 256, context_max 1,048,576, `attention_kind=mha`, `mla_like=false`, `sliding_window=null`, `unknowns=[]`; f16 `bytes_per_token=655,360`, total at 256 = 167,772,160; q8_0 total at 256 = 89,128,960; f32 total at 256 = 335,544,320. |
| E-CLI-06 | `ramforge memory estimate <LOCAL_MODEL_DIR> --context 256 --gpu-layers 0 --json` | rc 0 | `weights_bytes=56,182,139,452`; `kv_cache_bytes=125,829,120`; `compute_bytes=268,443,648`; `runtime_overhead_bytes=536,870,912`; `repack_overhead_bytes=28,091,069,726`; `host_required_bytes=85,204,352,858`; `vram_required_bytes=0`; `per_layer_weight_bytes=1,404,553,486`; `confidence_bps=7500`. |
| E-CLI-07 | `ramforge plan <LOCAL_MODEL_DIR> --ram 8G --context 256 --json` | rc 0 | `execution_preflight.available=false`; `fits_in_ram=false`; `file_backed_needed=44,792,910,272`; KV capacity estimate 125,829,120; assumption text says `head dimension 192`. |
| E-CLI-08 | `ramforge plan <LOCAL_MODEL_DIR> --ram 16G --context 2048 --json` | rc 0 | `execution_preflight.available=false`; `fits_in_ram=false`; `file_backed_needed=36,202,975,680`; KV capacity estimate 1,006,632,960. |
| E-CLI-09 | `ramforge plan <LOCAL_MODEL_DIR> --ram 8G --context 256 --kv-type-k q8_0 --kv-type-v q8_0 --json` | rc 0 | `execution_preflight.available=false`; `fits_in_ram=false`; `file_backed_needed=44,792,910,272`; KV capacity estimate 66,846,720. |
| E-CLI-10 | `ramforge plan <LOCAL_MODEL_DIR> --ram 64G --context 4096 --kv-type-k q8_0 --kv-type-v q8_0 --json` | rc 0 | `execution_preflight.available=false`; `fits_in_ram=true` (metadata arithmetic only); `file_backed_needed=0`; KV capacity estimate 1,069,547,520. |
| E-CLI-11 | `ramforge support` | rc 0 | Legacy execution architectures `[llama, qwen2]`; validated forgeCORE/libllama architectures `[llama, qwen2, gptneox, deepseek2]`; legacy quantization list excludes MXFP4; no `nemochonk` registry entry; generic inspection/planning disclaimer present. |

`inspect`/`moe inspect`/`kv inspect`/`memory estimate`/`plan` are metadata-only paths. No `run`, `memory inspect`, inference decode, download, copy, conversion or relocation was executed.

## 2. Artifact and raw-header evidence

| Evidence ID | Source | Key facts |
|---|---|---|
| E-FILE-01 | Read-only `file` header preview of both shard paths | Both GGUF v3; shard 1: 952 tensors, 67 metadata entries, architecture `nemochonk`, name `NemoChonk-Nano-95B-A7B-Preview`; shard 2: 96 tensors, 3 metadata entries. |
| E-FILE-02 | `inspect` shard metadata (E-CLI-02) | Shard 0: 49,524,185,280 bytes, 952 tensors, data start 19,264,416; shard 1: 3,858,659,584 bytes, 96 tensors, data start 7,808; total 53,382,844,864 bytes; `split.count=2`, `split.no=0`, `split.tensors.count=1048`. |
| E-META-01 | GGUF metadata parsed by `inspect` | `general.architecture=nemochonk`; base model `Mistralai` / `NemoChonk Nano 95B A7B Preview`; quantized by `Unsloth`; license `mistral-5-ecosystem-open-weight-license`; `general.file_type=38`; `general.languages` 49 entries; `general.size_label=95B-A7B`; profile `quantization=mostly-mxfp4_moe`, `parameters=95,192,439,439`. |
| E-META-02 | `nemochonk.*` keys | 40 layers; context 1,048,576; embedding 3,072; vocab 262,144; attention head_count 16; key/value length 256; per-layer `head_count_kv` array with eight `1` entries at layers 3, 7, 12, 17, 22, 27, 32, 36; layer norm eps `9.999999974752427e-07`; RMS eps `9.999999747378752e-06`; RoPE base 10000.0; expert_count 512 / used 10 / shared 1; gating func 2; weights norm true / scale `3.1600000858306885`; router bias space `score`; MoE latent 768; hyper-connection count 3; indexer head_count 4 / key_length 128 / top_k 2048; SSM conv 4 / groups 24 / inner 1536 / state 128 / time-step rank 24; dense FFN length 12,288 at layers 0, 1, 38, 39; expert FFN length 4,096 at 28 MoE layers. |
| E-META-03 | Tokenizer metadata keys | `tokenizer.ggml.model=gpt2`; `pre=tekken-num3`; tokens/token_type/scores each 262,144; merges 532,391; bos 1 / eos 2 / unknown 0 / padding 11; add_bos true / add_eos false; chat template length 10,060 characters. |
| E-TENSOR-01 | `inspect` tensor list | 1,048 tensor descriptors: F32 598 tensors / 187,001,404 bytes; Q8_0 394 / 5,260,836,864; MXFP4 56 / 50,734,301,184 reported (47,915,728,896 corrected). Representative routed tensors: `blk.3.ffn_down_exps.weight` `[4096, 768, 512, 1]` MXFP4, `blk.3.ffn_up_exps.weight` `[768, 4096, 512, 1]` MXFP4; shared experts Q8_0 `[4096, 3072, 1, 1]` and `[3072, 4096, 1, 1]`; router `ffn_gate_inp.weight` F32 `[3072, 512, 1, 1]`; latent `[3072, 768, 1, 1]` and `[768, 3072, 1, 1]` Q8_0; embeddings/output Q8_0 `[3072, 262144, 1, 1]`; indexer `attn_q_b` `[3072, 512, 1, 1]`, `attn_k` `[3072, 128, 1, 1]`, `proj` `[3072, 4, 1, 1]`; SSM tensors `ssm_a` `[24, 1, 1, 1]` F32, `ssm_alpha` `[3072, 24, 1, 1]` Q8_0, `ssm_conv1d` `[4, 16896, 1, 1]` F32. |
| E-TENSOR-02 | Layer/tensor-family grouping (derived from E-CLI-02) | Dense-FFN+SSM layers 0,1,38,39 (21 tensors, 139.24 MiB corrected); no-FFN+SSM layers 2,6,11,16,21,26,31,35 (15 tensors, 62.73 MiB); MoE+indexer layers 3,7,12,17,22,27,32,36 (30 tensors, 1,697.48 MiB, no SSM tensors, kv=1); other MoE+SSM layers 4,5,8,9,10,13,14,15,18,19,20,23,24,25,28,29,30,33,34,37 (30 tensors, 1,731.04 MiB, kv=0). Total 40 layers. |
| E-DERIVED-01 | Derived arithmetic in `evidence/derived_metadata.json` | Corrected payload 53,363,567,164 bytes; corrected routed 47,915,728,896; shared 748,683,264; other 4,699,155,004; corrected active estimate 6,383,692,348; on-disk data-section capacity 53,363,572,640; header/padding/gap total 19,277,700; MXFP4 overcount 2,818,572,288; false overlaps 56 (52 in shard 0, 4 in shard 1). |

## 3. Source-level findings (read-only)

All paths below are relative to the RAMforge repository unless marked native (`$FORGE_LLAMA_DIR`).

| Evidence ID | Source location | Finding |
|---|---|---|
| E-SRC-01 | `crates/ramforge-core/src/types.rs:389` | `Self::MXFP4 => Some((32, 18)), // approx` — wrong block byte size (actual native block is 17 bytes). |
| E-SRC-02 | `crates/ramforge-core/src/resource.rs:1058`; surrounding accounting | MXFP4 is treated as an estimated-quantization byte measure; byte arithmetic uses `type_info()` result. |
| E-SRC-03 | Native `$FORGE_LLAMA_DIR/src/ggml/src/ggml-common.h:214-219` | `QK_MXFP4=32`; `block_mxfp4` is `uint8_t` scale + `qs[16]`; `static_assert(sizeof(block_mxfp4) == sizeof(uint8_t) + QK_MXFP4/2)` → 17 bytes. |
| E-SRC-04 | Native `$FORGE_LLAMA_DIR/src/ggml/include/ggml.h:429, 465-498` | `GGML_TYPE_MXFP4=39` exists; `ggml_ftype` enum runs only through index 28 (`MOSTLY_Q2_0`), so artifact `general.file_type=38` is outside that enum. |
| E-SRC-05 | Native `$FORGE_LLAMA_DIR/src/src/llama-arch.cpp` dispatch table; full pinned source scan | Pinned native tree has zero `nemochonk` references; architecture names include `nemotron`, `nemotron_h`, `nemotron_h_moe` but not `nemochonk`. |
| E-SRC-06 | `crates/ramforge-runtime/src/weight_streaming.rs:298-320` (catalog check) | Expert slicing checks `descriptor.dimensions.last()` against `expert_count`; routed tensors have `[..., 512, 1]`, triggering `outermost dimension 1 disagrees with expert_count 512`. Also divides tensor byte length by expert_count, which is invalid while MXFP4 size is wrong and native layout is unconfirmed. |
| E-SRC-07 | `crates/ramforge-core/src/model.rs:81-146` | `ModelInfo` reads `head_count_kv` via scalar `get_u64`; per-layer array is not parsed as scalar, producing `head_count_kv=null`. |
| E-SRC-08 | `crates/ramforge-runtime/src/kv_intel/architecture.rs:61-112`; `ramforge-cli` `kv inspect` path around lines 16180-16186 | `kv inspect` passes explicit `key_length`/`value_length` (256) into KV architecture, yielding head_dim 256; but `kv_heads = model.head_count_kv.or(model.head_count)` falls back to 16 across all layers, marking `attention_kind=mha` and ignoring the per-layer array/hybrid state. |
| E-SRC-09 | `crates/ramforge-runtime/src/model_requirements.rs:170-205` (and related memory estimate path) | `plan`/`memory estimate` derive head_dim = embedding_length / head_count = 3072/16 = 192 and KV heads fallback = head_count = 16; explicit key/value metadata and per-layer arrays are not used; assumption string reports `head dimension 192`. |
| E-SRC-10 | `crates/ramforge-runtime/src/support.rs` (`ARCHITECTURES`, `QUANTIZATIONS`, `ensure_execution_supported`) | Capability registry has no `nemochonk` entry; legacy execution is `[llama, qwen2]`; validated forgeCORE list is `[llama, qwen2, gptneox, deepseek2]`; legacy quantization support list excludes MXFP4; unknown architecture falls through to inspect/plan not-yet execution. |
| E-SRC-11 | Native `$FORGE_LLAMA_DIR/src/src/llama-hparams.h:16-21` | `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID = 2`, matching `nemochonk.expert_gating_func=2` (metadata fact; not an execution validation). |
| E-SRC-12 | `docs/FORGECORE_INTEGRATION.md` (§3 expert boundary, §7 current limits) | Validated callback/external CUDA expert dtypes are `F32`, `Q4_K`, `Q5_0`, `Q8_0`; F16/BF16/other quantized routed dtypes, IQ types, MXFP4 and full-model/large out-of-core paths remain unvalidated/out of scope. |
| E-SRC-13 | `docs/research/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/PROVIDER_COMPATIBILITY_DECISION.md`; `IMPLEMENTATION_PHASE_PLAN.md`; `docs/research/CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19/UNRESOLVED_ISSUES_REGISTER.md` | Async design is documentation-only; provider baseline `635cc40`/14-patch fix set not adopted; implementation/pipeline/overlap remain NO-GO; Stage 0/adoption prerequisites remain for any async/pipeline reliance. N0 does not alter this readiness. |

## 4. Native verification evidence

- Command (with placeholder root): `scripts/verify-native-r124.sh --root <PINNED_NATIVE_TREE>` → exit 0.
- Observed output:
  - `native-pin: 7fe450e19305b828c199d602c23a8337aaa1f03b`
  - `patch-series: 29 changed files; 13-patch series, patch 0013 checksum 41972642ff67fb7d8eaf77dcfb8c01b740277e35cf34ffc8cb043004bba6e00b`
  - `cpu-libraries: present`
  - `cuda-artifact: .../libggml-cuda.so.0.25.1 sha256=3e7319f0c166835d5d303b1d031ef199c14d1f58ced470caf27b7f1517c74071`
  - `cuda-procs: verified 7 required symbols`
  - `verify-native-r124: pinned 13-patch native artifact and patch state verified`
- Source revision read from the verified native tree: `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Native source scan for exact string `nemochonk`: 0 files.
- RAMforge forgeCORE dependency pin remained `55166f98327187c45be245c7b734e90555ab2192`; working tree was clean before N0 docs; no code/API/ABI/native/pin changes were made.

## 5. Hardware observation evidence

- `lscpu` / `nproc`: 11th Gen Intel Core i5-11400H @ 2.70 GHz; 12 logical CPUs; 6 cores/socket.
- `free -b`: total 16,525,172,736; used 9,179,492,352; available 7,345,680,384; swap/zram total 16,524,505,088; used 11,484,266,496.
- `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader`: `NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, 3744 MiB, 620.85.02`.
- Target filesystem free space observed: ~1.6 TiB available.
- These are point-in-time observations, not benchmarks; no inference or memory-admission test was executed.

## 6. Derived-arithmetic notes

- Corrected MXFP4 bytes per tensor = `num_elements / 32 * 17` (elements divisible by 32 for all 56 MXFP4 tensors; each has `1,610,612,736` elements → 855,638,016 bytes; reported with 18 bytes/block = 905,969,664 bytes).
- Corrected total tensor bytes = sum of exact F32/Q8_0 lengths + corrected MXFP4 lengths = 53,363,567,164 bytes.
- Corrected active-weight estimate = `other (4,699,155,004) + shared (748,683,264) + corrected_routed (47,915,728,896) × 10/512` = 6,383,692,348 bytes. This remains metadata arithmetic, not residency/native allocation.
- KV extrapolations use the observed tool bytes/token (e.g., 655,360 f16 bytes/token) × context tokens; they are not native allocations and are provisional because of the KV metadata mismatch documented above.

## 7. Non-evidence and validation status

- **Not executed:** full-model load/context creation, inference/decode, tensor payload read for execution, tokenizer execution, memory snapshot (`memory inspect`), CUDA/CPU execution, model download/copy/conversion, performance measurement, manual hardware validation.
- **Manual validation:** **NOT TESTED**.
- **No binary/native rebuild:** only pre-existing verified pinned native artifacts and existing CLI binary were used.
- **Public hygiene:** no local absolute model path, secret or private filesystem path is included in this report, the derived JSON, roadmap or Hub updates.
