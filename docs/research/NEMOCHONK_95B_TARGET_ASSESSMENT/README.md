# N0 — NemoChonk 95B-A7B target characterization

**Campaign:** `N0-NEMOCHONK-TARGET-CHARACTERIZATION` (RAMforge repository only)  
**Status:** complete for the metadata-only research/characterization scope; **no inference or implementation performed**  
**Baseline:** RAMforge `main` `1305190395c230cf9a2afc51ffff2f4dee28d184` (clean at campaign start); N0 report added by a docs-only follow-up commit  
**Dependency pin:** forgeCORE `55166f98327187c45be245c7b734e90555ab2192` unchanged; pinned native tree verified at upstream llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 changed files  
**Artifact (public name):** `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (two GGUF shards; absolute local filesystem path intentionally omitted from public documentation and Hub)  
**Manual validation:** **NOT TESTED**  
**Scope non-claims:** no model context was loaded, no decode/inference was run, no tensor payload was repurposed for inference, no model file was modified, no code/API/ABI/test/pin/native change was made, and no performance or hardware-validation claim is made.

## 1. Executive assessment

**N0 characterization is complete. NemoChonk-Nano-95B-A7B is identified as RAMforge's primary upcoming MoE target, with the 177B target retained as a subsequent objective. NemoChonk is not executable by the current RAMforge runtime or pinned forgeCORE/libllama substrate; a first real-inference attempt is not yet authorized or feasible without separate provider/native work and RAMforge metadata-accounting fixes.**

Key findings, all grounded in metadata/source evidence:

1. **Architecture is `nemochonk`, not a name-assumed dense/llama model.** The artifact declares `general.architecture=nemochonk` and a hybrid topology: 40 layers with dense-FFN, SSM, attention, hyper-connection, indexer and MoE tensor families; 28 MoE layers with 512 routed experts and top-10 routing (`expert_used_count=10`, `expert_shared_count=1`).
2. **The actual quantization differs from the directory label.** Routed experts are **MXFP4** (56 tensors; 56 = 28 MoE layers × 2 expert matrices), not Q4_K. The complete tensor mix is 598 F32, 394 Q8_0 and 56 MXFP4 tensors. Directory-name inference is explicitly rejected; all findings come from GGUF metadata and tensor descriptors.
3. **RAMforge inspection/planning works only at the generic metadata level, with material accounting defects for this artifact.**
   - `inspect` reads both shards and all 1,048 tensor descriptors without loading payload data (`inspect` rc 0; `tensors_truncated=false`).
   - RAMforge's `GgmlType::MXFP4` size table uses **18 bytes per 32-element block** (`crates/ramforge-core/src/types.rs:389`), while the pinned native `block_mxfp4` is **17 bytes** (1 scale byte + 16 data bytes; `ggml-common.h:214-219`). This overcounts the 56 MXFP4 tensors by **2,818,572,288 bytes** (reported 50,734,301,184 vs corrected 47,915,728,896), makes the reported tensor total (56,182,139,452) exceed the entire 53,382,844,864-byte artifact, and creates 56 false byte-range overlaps.
   - `moe catalog` fails before loading anything: `tensor 'blk.3.ffn_down_exps.weight' outermost dimension 1 disagrees with expert_count 512`. The expert axis is actually the third tensor dimension (`ne[2]`; tensors are `[4096, 768, 512, 1]` / `[768, 4096, 512, 1]`), while `weight_streaming.rs` checks the last dimension.
   - KV planning is inconsistent and not valid for this hybrid metadata: `kv inspect` uses the declared `key_length=value_length=256` and reports 16 KV heads across all 40 layers, while `plan`/`memory estimate` derive head dimension 192 (`3072/16`) and therefore understate RAMforge's own `kv inspect` f16 KV estimate by 25%. Both ignore the per-layer `attention.head_count_kv` array (eight `1` entries at layers 3, 7, 12, 17, 22, 27, 32, 36; zero elsewhere) and omit SSM/indexer state.
4. **Execution is explicitly unsupported everywhere in the current tree.**
   - `ramforge inspect` reports `execution_supported=false` and `forgecore_execution_supported=false`; `unsupported_tensor_formats=["MXFP4"]`; `support` lists only `llama`/`qwen2` for legacy execution and only `llama`/`qwen2`/`gptneox`/`deepseek2` as validated forgeCORE/libllama architectures. `nemochonk` is absent from the capability registry.
   - `plan` returns `execution_preflight.available=false` for every tested budget/context: `unsupported execution architecture 'nemochonk': inspection=true planning=true legacy-execution=not-yet forgecore-execution=not-yet`.
   - The pinned native tree verified for this pin contains **zero** `nemochonk` references; its architecture dispatch table does not implement the model. Existing validated dynamic CUDA expert dtypes are `F32`, `Q4_K`, `Q5_0`, `Q8_0`; MXFP4 routed experts are outside that validated set.
   - `moe inspect` reports `executable=false` and records the native contract blocker: the pinned native page API operates on whole tensor indices and routing is observable only after top-k, so expert-granular prefetch/eviction cannot be issued safely.
5. **Memory is a hard constraint, not a metadata detail.** The artifact is 53,382,844,864 bytes (49.72 GiB) versus 15.39 GiB total host RAM (6.84 GiB available at observation) and 4 GiB GPU VRAM. Corrected metadata-arithmetic active weights are 6,383,692,348 bytes (5.95 GiB), already ~86.9% of measured available host memory before KV, compute, runtime or repack overhead. Under RAMforge's current scalar-MHA KV accounting, full declared context (1,048,576 tokens) at f16 would require 687,194,767,360 bytes (640 GiB) per sequence; this is an analytical estimate and the KV metadata semantics themselves require native confirmation.

**Recommended progression (all new milestones are PROPOSED / NOT STARTED):**

- **Immediate next milestone — N1:** RAMforge-owned metadata-fidelity and admission-honesty hardening (MXFP4 byte size/accounting, expert-axis/layout handling and explicit capability errors, per-layer KV/head-dim accounting or explicit unknown/unsupported reporting, synthetic metadata tests). No inference.
- **Separate provider/native gate — N2:** native/forgeCORE support for the `nemochonk` architecture (hybrid SSM/attention/indexer/hyper-connection, MoE latent/shared/routed experts, MXFP4 routed layout and compute, tokenizer, KV/SSM/indexer state) plus matching provider pin/native manifest review and authorization. Required before any RAMforge execution.
- **Recommended first real-inference milestone — N3:** a bounded, metadata-gated NemoChonk real-inference smoke on the local artifact only after N1 + N2 complete and after measured memory admission (tiny context, small prompt, finite-logit/determinism/cleanup evidence; no overlap, no throughput claim, no forced run if admission fails). It is blocked today.

## 2. Scope, method and evidence classes

- **Repository boundary:** only `NeonMC23/RAMforge` was edited. No forgeCORE, RAMforge Studio, root Forge, llama.cpp/ggml, pin, native patch, API/ABI, runtime, test or model change was made. The artifact directory was treated as read-only.
- **Method:** read-only GGUF metadata/tensor-descriptor inspection with the existing `ramforge 0.1.0` binary (built before this docs-only campaign), using the pre-existing verified pinned native loader path for CLI startup. `file` header preview and read-only local hardware queries supplied supplementary context. Native source/support/dispatch checks were read-only against the verified pinned native tree. No inference or `memory inspect` model-load command was run.
- **Evidence classes used below:**
  - **Metadata fact:** directly present in GGUF metadata/tensor descriptors (`general.*`, `nemochonk.*`, tokenizer keys, tensor types/dimensions/offsets).
  - **RAMforge tool output:** observed JSON/text from `inspect`, `moe inspect`, `moe catalog`, `kv inspect`, `memory estimate`, `plan`, `support`.
  - **Derived arithmetic:** explicitly labelled calculations from metadata and the native 17-byte MXFP4 block layout (for example corrected byte totals, active-weight correction, KV extrapolation).
  - **Source finding:** read-only code inspection of RAMforge/pinned native at the stated baseline.
  - **Unvalidated/unknown:** not measured or not implemented; must not be treated as a capability or performance claim.

## 3. Artifact inventory

### 3.1 Files and split structure

The local artifact directory contains two GGUF v3 shard files:

| Shard | Public filename | File size (bytes) | File size (GiB) | Tensors | Metadata entries | Data start offset |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` | 49,524,185,280 | 46.12 | 952 | 67 | 19,264,416 |
| 1 | `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf` | 3,858,659,584 | 3.59 | 96 | 3 | 7,808 |
| **Total** | — | **53,382,844,864** | **49.72** | **1,048** | — | — |

- GGUF v3; `general.architecture=nemochonk`; `general.name=NemoChonk-Nano-95B-A7B-Preview`; `general.basename=NemoChonk-Nano`; base model attribution `Mistralai` / `NemoChonk Nano 95B A7B Preview`; `general.quantized_by=Unsloth`; `general.license.name=mistral-5-ecosystem-open-weight-license`; `general.languages` has 49 entries; `general.file_type=38` (outside the pinned native `ggml_ftype` enum range 0–28); `general.size_label=95B-A7B`.
- `split.count=2`, `split.no=0` (shard 1 metadata), `split.tensors.count=1048`; RAMforge reports `sharded=true`, `shard_count=2`, `total_tensors=1048`, `tensors_truncated=false`.
- **Split consistency (derived):** reported tensor bytes sum to 56,182,139,452, but correcting MXFP4 to 17 bytes/block gives 53,363,567,164 bytes. On-disk data-section capacity is 53,363,572,640 bytes (`(file1 - data_start1) + (file2 - data_start2)`), leaving 5,476 bytes for alignment/gaps, plus 19,272,224 bytes of headers/metadata/padding (`file total - data-section capacity`) = 19,277,700 bytes total non-payload overhead. Corrected payload therefore fits the two shards; reported payload does not (and overlaps adjacent tensors 56 times).

### 3.2 Tensor type inventory

| GGML type | Tensors | Reported bytes | Corrected bytes | Notes |
|---|---:|---:|---:|---|
| F32 | 598 | 187,001,404 | 187,001,404 | Exact for type size; includes norms, biases, router, hyper-connection and small projections |
| Q8_0 | 394 | 5,260,836,864 | 5,260,836,864 | Embeddings/output, attention projections, shared experts, latent/dense FFN, SSM projections |
| MXFP4 | 56 | 50,734,301,184 | 47,915,728,896 | All routed-expert tensors; RAMforge overcounts by 18/17 |
| **Total** | **1,048** | **56,182,139,452** | **53,363,567,164** | RAMforge top-level `total_tensor_bytes`/`profile.tensor_payload_bytes` use reported values |

**Quantization discrepancy:** the artifact directory name includes `UD-Q4_K_XL`, but tensor metadata reports no Q4_K tensors; the actual mix is F32/Q8_0/MXFP4 (`profile.quantization="mostly-mxfp4_moe"`). Any future documentation or code must not infer quantization from the directory name or file label.

### 3.3 Tokenizer metadata (inspection only)

| Key/group | Observed metadata |
|---|---|
| `tokenizer.ggml.model` | `gpt2` |
| `tokenizer.ggml.pre` | `tekken-num3` |
| `tokenizer.ggml.tokens` / `token_type` / `scores` | 262,144 each |
| `tokenizer.ggml.merges` | 532,391 entries |
| Special tokens | `bos_token_id=1`, `eos_token_id=2`, `unknown_token_id=0`, `padding_token_id=11`; `add_bos_token=true`, `add_eos_token=false` |
| Chat template | 10,060-character string (`tokenizer.chat_template`) |
| Recall/chat metadata | Template describes `mistral_common` tokenizer v15 compatibility |

No tokenizer execution/round-trip was performed. Native tokenizer support and chat-template behavior for this model are **NOT TESTED**.

## 4. Architecture and MoE topology

### 4.1 Core metadata

| Parameter | Value | Evidence |
|---|---|---|
| Architecture | `nemochonk` | `general.architecture` |
| Layers / context / embedding / vocab | 40 / 1,048,576 / 3,072 / 262,144 | `nemochonk.block_count`, `.context_length`, `.embedding_length`, `.vocab_size` |
| Attention heads / K length / V length | 16 / 256 / 256 | `nemochonk.attention.head_count`, `.key_length`, `.value_length` |
| Per-layer `head_count_kv` | 40-element array; `1` at layers 3, 7, 12, 17, 22, 27, 32, 36; `0` elsewhere | `nemochonk.attention.head_count_kv` |
| Layer norm / RMS epsilon | `9.999999974752427e-07` / `9.999999747378752e-06` | `nemochonk.attention.layer_norm_epsilon`, `.layer_norm_rms_epsilon` |
| RoPE base | 10,000.0 | `nemochonk.rope.freq_base` |
| Expert count / used / shared | 512 / 10 / 1 | `nemochonk.expert_count`, `.expert_used_count`, `.expert_shared_count` |
| Expert gating function / bias space | `2` (pinned native enum value `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`) / `score` | `nemochonk.expert_gating_func`, `.router_bias_space` |
| Expert normalization / scale | `true` / `3.1600000858306885` | `nemochonk.expert_weights_norm`, `.expert_weights_scale` |
| MoE latent size | 768 | `nemochonk.moe_latent_size` |
| Hyper-connection count | 3 | `nemochonk.hyper_connection.count` |
| Indexer | head_count 4, key_length 128, top_k 2048 | `nemochonk.attention.indexer.*` |
| SSM | conv_kernel 4, group_count 24, inner_size 1536, state_size 128, time_step_rank 24 | `nemochonk.ssm.*` |
| Dense FFN length | 12,288 at layers 0, 1, 38, 39; 0 elsewhere | `nemochonk.feed_forward_length` |
| MoE expert FFN length | 4,096 at 28 MoE layers; 0 elsewhere | `nemochonk.expert_feed_forward_length` |

### 4.2 Layer/topology pattern from tensor inventory

The metadata arrays and names show a heterogeneous, hybrid architecture. Grouping by observed tensor families (not by assumed external model semantics):

| Layer group | Layer indices | Tensors / layer | Corrected bytes / layer | FFN kind | SSM tensors | Indexer tensors | `head_count_kv` |
|---|---|---|---:|---|---|---|---:|
| Dense-FFN + SSM + attention | 0, 1, 38, 39 | 21 | 139.24 MiB | dense (`ffn_up/down`) | yes | no | 0 |
| No-FFN + SSM + attention | 2, 6, 11, 16, 21, 26, 31, 35 | 15 | 62.73 MiB | none | yes | no | 0 |
| MoE + indexer + attention (no SSM tensors) | 3, 7, 12, 17, 22, 27, 32, 36 | 30 | 1,697.48 MiB | MoE (512 routed, top-10; 1 shared) | no | yes (7 tensors) | 1 |
| MoE + SSM + attention | 4, 5, 8, 9, 10, 13, 14, 15, 18, 19, 20, 23, 24, 25, 28, 29, 30, 33, 34, 37 | 30 | 1,731.04 MiB | MoE (512 routed, top-10; 1 shared) | yes | no | 0 |

All 40 layers contain attention `q/k/v/output/norm` weights. Indexer layers differ in tensor signature: they contain seven `indexer.*` tensors (`attn_k`, `attn_q_b`, `proj`, K/Q norm weights and biases) and lack the `ssm_*` and `attn_gate.weight` tensors present in the other layers. Hyper-connection tensor families appear across layers (`hc_attn_*`, `hc_ffn_*`; MoE layers additionally have `hc_moe_read`; global `hc_head_read.weight` exists). The exact mathematical role of these tensors must come from the provider/native architecture implementation; RAMforge does not infer execution semantics from names alone.

### 4.3 MoE topology and layout

- **MoE layers:** 28 of 40 (indices listed above). Each has 512 routed experts with top-10 selection; shared expert count is 1.
- **Routed expert tensors:** 2 per MoE layer × 28 = **56 MXFP4 tensors** (`blk.<L>.ffn_down_exps.weight` with dimensions `[4096, 768, 512, 1]` and `blk.<L>.ffn_up_exps.weight` with dimensions `[768, 4096, 512, 1]`). Corrected per-tensor data size = 855,638,016 bytes; per MoE layer = 1,711,276,032 bytes; corrected per-expert (metadata arithmetic) = **3,342,336 bytes**; total routed experts = **47,915,728,896 bytes (44.625 GiB)**.
- **Shared expert tensors:** 2 Q8_0 tensors per MoE layer (`ffn_down_shexp.weight` `[4096, 3072, 1, 1]`, `ffn_up_shexp.weight` `[3072, 4096, 1, 1]`); 26,738,688 bytes per layer; 56 tensors total; **748,683,264 bytes (0.697 GiB)**.
- **Router/auxiliary tensors:** `ffn_gate_inp.weight` F32 `[3072, 512, 1, 1]` (6,291,456 bytes per layer); `exp_probs_b.bias` F32 `[512, 1, 1, 1]` (2,048 bytes per layer); plus `ffn_pre_exp_norm`, `ffn_routed_norm`, `ffn_norm`.
- **MoE latent projections:** `ffn_latent_down.weight` Q8_0 `[3072, 768, 1, 1]` and `ffn_latent_up.weight` Q8_0 `[768, 3072, 1, 1]` (2,506,752 bytes each per layer), consistent with `moe_latent_size=768`.
- **Non-routed/non-shared tensor bytes (corrected):** 4,699,155,004 bytes (4.376 GiB), including token embeddings/output (Q8_0 `[3072, 262144, 1, 1]`, 855,638,016 bytes each), dense FFN layers, attention, SSM, indexer, hyper-connection and latent weights.
- **Active-weight arithmetic:** RAMforge reports `estimated_active_weight_bytes=6,438,742,588`; correcting MXFP4 gives **6,383,692,348 bytes (5.945 GiB)** (`other + shared + routed × 10/512`). This is a metadata-derived upper-level arithmetic estimate only; it excludes KV/state, compute/runtime/repack overhead and does not prove active-expert residency or routing locality. RAMforge's own profile note states routed-expert fraction is not a complete active-parameter ratio and active-expert residency is not guaranteed.
- **Expert layout defect:** the routed-expert dimension layout has the expert axis at dimension index 2 (`ne[2]=512`) with a trailing `1` in `ne[3]`. `ramforge moe catalog` fails at the first MoE layer because `weight_streaming.rs` checks `dimensions.last()` against `expert_count` (`1 != 512`). `moe inspect` avoids that check and reports 28 MoE layers, `total_routed_bytes=50,734,301,184` (inflated by the MXFP4 size bug), `total_shared_bytes=748,683,264`, `per_expert_max_bytes=3,538,944` (inflated; corrected 3,342,336), `active_fraction_bps=195`, `capacity_slots=256`, `working_set_bytes=null`, `hot_experts=[]`, `observations=0`, `executable=false`. Even if the dimension check were relaxed, per-expert byte slicing and native layout compatibility remain unproven; they must not be claimed from metadata arithmetic alone.

## 5. Hardware and memory constraints

### 5.1 Observed local hardware (not a benchmark)

| Resource | Observation | Implication |
|---|---|---|
| CPU | 11th Gen Intel Core i5-11400H @ 2.70 GHz, 6 cores / 12 logical CPUs | Available for host staging/CPU paths; no inference test run |
| Host RAM | 16,525,172,736 bytes total (15.39 GiB); 9,179,492,352 used (8.55 GiB); **7,345,680,384 available (6.84 GiB)** at observation | Dynamic availability; artifact is 3.23× total RAM and 7.27× measured available RAM |
| Swap | zram 15.4 GiB total, 10.7 GiB used at observation | Swap pressure already high; not a substitute for resident memory |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4,096 MiB VRAM total, 3,744 MiB free at observation; driver 620.85.02 | Artifact is 12.43× total VRAM; full-model GPU residency is impossible |
| Target storage | ~1.6 TiB free on the target filesystem | Full files are present/readable; storage capacity is not the blocker |

Hardware observations are point-in-time and were not obtained via a controlled benchmark. No inference was attempted.

### 5.2 Memory accounting (metadata-derived, not native allocation)

- **Full artifact:** 53,382,844,864 bytes = 49.72 GiB. Corrected tensor payload: 53,363,567,164 bytes = 49.70 GiB. Corrected active-weight arithmetic: 6,383,692,348 bytes = 5.945 GiB (86.9% of measured available host RAM before any KV/compute/runtime/repack). Even if only active weights were resident, this host has no demonstrated headroom for the model plus context state; no native allocation or residency proof exists.
- **RAMforge `memory estimate` at context 256, `gpu_layers=0` (reported values, metadata-only):**

  | Field | Bytes | Notes |
  |---|---:|---|
  | `weights_bytes` | 56,182,139,452 | Inflated by MXFP4 18/17 bug; true payload lower (corrected 53,363,567,164) |
  | `kv_cache_bytes` | 125,829,120 | Uses scalar 16 KV heads and derived head_dim 192; inconsistent with `kv inspect` explicit head_dim 256 |
  | `compute_bytes` | 268,443,648 | Estimated, not measured |
  | `runtime_overhead_bytes` | 536,870,912 | Estimated |
  | `repack_overhead_bytes` | 28,091,069,726 | CPU repack estimated at half of host weights; legacy path assumption |
  | `host_required_bytes` | 85,204,352,858 | Analytical estimate; exceeds host RAM; architecture unsupported |
  | `vram_required_bytes` | 0 | `gpu_layers=0` |
  | `per_layer_weight_bytes` | 1,404,553,486 | Analytical |
  | `confidence_bps` | 7500 | 75% confidence; assumptions listed in tool output |

  These figures are not native allocations and the architecture cannot reach execution. Correcting MXFP4 alone does not make the CPU-repack estimate fit; a future real-inference path must not rely on this legacy CPU repack assumption.

- **RAMforge `plan` (metadata-only, all `execution_preflight.available=false`):**

  | RAM budget | Context | KV type | `fits_in_ram` | `file_backed_needed` (bytes) | KV capacity estimate (bytes) |
  |---:|---:|---|---:|---:|---:|
  | 8G | 256 | f16 | false | 44,792,910,272 | 125,829,120 |
  | 16G | 2048 | f16 | false | 36,202,975,680 | 1,006,632,960 |
  | 8G | 256 | q8_0 | false | 44,792,910,272 | 66,846,720 |
  | 64G | 4096 | q8_0 | true | 0 | 1,069,547,520 |

  `fits_in_ram=true` at a synthetic 64G budget is only a metadata-level residency arithmetic result; `execution_preflight` remains unavailable because `nemochonk` is unsupported. The `plan` KV assumptions explicitly say `head dimension 192`, while `kv inspect` uses explicit `key_length=value_length=256`.

- **KV estimate discrepancy (derived from tool outputs):**
  - `kv inspect` architecture: `layers=40`, `query_heads=16`, `kv_heads=16`, `head_dim_k=256`, `head_dim_v=256`, `context_max=1,048,576`, `attention_kind=mha`, `mla_like=false`, `sliding_window=null`, `unknowns=[]`. At context 256 and f16 it reports `bytes_per_token=655,360`, `total_bytes=167,772,160` (160 MiB); q8_0 total `89,128,960`; f32 total `335,544,320`.
  - Extrapolating `kv inspect` f16 bytes/token to the declared maximum context gives 687,194,767,360 bytes (640 GiB) per sequence (analytical; not a native allocation).
  - `plan` f16 at context 256 is 125,829,120 bytes (120 MiB) = 491,520 bytes/token, 25% below `kv inspect`'s 655,360 bytes/token because it derives head_dim 192 from embedding/head_count instead of using explicit key/value length 256.
  - Both paths ignore the per-layer `attention.head_count_kv` array (scalar parser returns `head_count_kv=null`; both fall back to query heads = 16 across all 40 layers) and neither accounts for SSM state (`state_size=128`, `inner_size=1536`, groups=24), indexer state (`head_count=4`, `key_length=128`, `top_k=2048`) or hybrid layer heterogeneity. Therefore all current KV numbers are **provisional analytical estimates requiring provider/native metadata confirmation**, not evidence of a supported KV configuration.

## 6. RAMforge capability matrix

| Capability | Observed result for NemoChonk artifact | Status | Evidence / boundary |
|---|---|---|---|
| Generic GGUF metadata inspection | Parses both shards, 1,048 tensor descriptors, 67 metadata keys; no truncation; 1.2 s observed | **Supported (metadata-only)** | `ramforge inspect --json --max-tensors 2000` rc 0; `tensors_truncated=false` |
| MXFP4 byte accounting in inspection/planning | Uses 18 bytes/32-element block instead of native 17; reported 56.18 GB > file 53.38 GB; 56 false overlaps | **Defective for MXFP4** | `types.rs:389` `(32, 18) // approx`; native `ggml-common.h:214-219` block 17; corrected totals in §3.2 |
| Split-shard discovery | Both GGUF shards merged; 952 + 96 = 1,048 tensors; shard metadata consistent | **Supported (metadata-only)** | `inspect` shard table; `split.count=2`; corrected payload fits data sections |
| MoE structural summary (`moe inspect`) | Identifies 28 MoE layers, 512 experts, top-10, active fraction 195 bps, shared bytes 748,683,264; routed/per-expert byte values inflated by MXFP4 bug | **Partial / metadata arithmetic** | `moe inspect --json` rc 0; `executable=false`; blocker records native whole-tensor page API |
| Expert catalog / per-expert slicing (`moe catalog`) | Fails: outermost dimension 1 != expert_count 512 on `blk.3.ffn_down_exps.weight`; expert axis is third dimension; per-expert stride not validated natively | **Blocked / unsupported layout** | `moe catalog` rc 1; `weight_streaming.rs` checks `dimensions.last()` |
| KV architecture inspection (`kv inspect`) | Parses explicit key/value length 256; reports homogeneous MHA, 16 KV heads, 40 layers, no sliding window; ignores per-layer `head_count_kv` array and SSM/indexer state; estimates are not native allocations | **Partial / provisional** | `kv inspect --json` rc 0; `head_count_kv=null` in `inspect` profile; scalar fallback in `kv_intel/architecture.rs` |
| KV/context planning (`plan`, `memory estimate`) | Metadata planning works; KV uses derived head_dim 192 and fallback KV heads, disagreeing with `kv inspect`; weights inflated by MXFP4; `execution_preflight.available=false` | **Partial / defective for architecture** | `plan` rc 0 with `execution_preflight.available=false`; `model_requirements.rs` derives head_dim = embedding/head_count |
| Capability registry / support surface | `inspect`/`plan` generic yes; legacy execution `not-yet`, forgeCORE execution `not-yet`; architecture not listed; legacy quantization list excludes MXFP4; tokenizer not listed for this artifact | **Inspect/plan only; execution unsupported** | `ramforge support`; `inspect` fields `execution_supported=false`, `forgecore_execution_supported=false`, `unsupported_tensor_formats=["MXFP4"]` |
| RAMforge legacy executor | Only `llama`/`qwen2` dense architectures; no support for `nemochonk`, SSM/indexer/hyper-connection/MoE-latent/shared-expert semantics or MXFP4 routed tensors | **Not supported** | `support.rs` capability table; `support` output; no legacy run attempted |
| forgeCORE/libllama backend | Pinned native tree has zero `nemochonk` references and no matching architecture dispatch; model flag `false`; validated provider execution architectures are `llama`, `qwen2`, `gptneox`, `deepseek2` | **Not supported / blocked on provider+pin** | Pinned native source scan; verified native pin `7fe450e` + 13/29 patches; `support` output |
| Dynamic CUDA/CPU expert callbacks | Existing validated callback path covers F32 tiny fixture and real DeepSeek Q4_K_M partial offload with routed dtypes `F32`, `Q4_K`, `Q5_0`, `Q8_0`; no MXFP4 or `nemochonk` execution; expert page API whole-tensor blocker | **Not supported for this target** | `docs/FORGECORE_INTEGRATION.md`; `moe inspect` blocker; `REAL-MOE-CUDA-VALIDATION-2026-12-19` report |
| Tokenizer / chat template execution | Metadata present (GPT-2/tekken-num3, 262,144 tokens, 532,391 merges, 10,060-char template); no execution/tokenizer validation performed | **Untested / not executable** | Metadata only; `NOT TESTED` |
| MoE routing/residency evidence | No routing observations; `observations=0`, `hot_experts=[]`, `working_set_bytes=null`; capacity_slots=256 is advisory arithmetic | **Not available** | `moe inspect`; no model load/inference |
| Async SSD→RAM→VRAM pipeline | Design/documentation only; Stage 0/provider adoption and implementation remain prerequisites/NO-GO; no NemoChonk execution relevance until N2/N3 gates | **Not implemented / not authorized** | Async design docs (`PROVIDER_COMPATIBILITY_DECISION.md`, `IMPLEMENTATION_PHASE_PLAN.md`, unresolved register); unchanged readiness |

## 7. Unsupported and unvalidated requirements

| ID | Requirement / gap | Classification | Why it blocks real inference / needed resolution |
|---|---|---|---|
| NG-01 | Native/forgeCORE `nemochonk` model loader, graph and kernels (hybrid SSM/attention/indexer/hyper-connection, MoE latent/shared/routed, dense layers) | **Provider/native blocker — unsupported** | Pinned native dispatch has no `nemochonk`; RAMforge legacy executor is only dense llama/qwen2. Without native implementation, no RAMforge execution path can run the model. Requires separate provider/native work, native rebuild/manifest verification and pin-adoption decision. |
| NG-02 | MXFP4 routed-expert layout/slicing and compute support | **Unsupported/blocked** | RAMforge byte table wrong (18 vs 17) and `moe catalog` axis check fails; legacy quant list excludes MXFP4; dynamic CUDA expert validated dtypes exclude MXFP4. Requires correct 17-byte accounting, validated expert-axis slicing layout from provider/native, and native CPU/GPU MXFP4 execution evidence. |
| NG-03 | Expert-granular residency/prefetch/eviction and out-of-core strategy | **Blocked provider contract / unvalidated** | `moe inspect` executable=false: pinned native page API works on whole tensor indices and routing is observed only after top-k; 53.4 GB artifact and 47.9 GB routed experts exceed host/GPU memory. A first smoke may depend on native model loading/mmap memory behavior; any expert-streaming or async overlap path needs separately authorized provider contracts and hardware evidence. |
| NG-04 | KV/state accounting for hybrid architecture (per-layer KV-head array, explicit 256 K/V dims, SSM state, indexer) | **Unsupported/incorrect estimates** | Current RAMforge tools disagree (192 vs 256 head dim), ignore per-layer array and SSM/indexer state; KV at max context is huge under current estimate; native KV/state layout and memory proof required. |
| NG-05 | Tokenizer/native chat-template validation | **Untested** | Metadata is present, but no tokenizer load/encode/decode or chat-template validation was executed; must be validated by provider/native and RAMforge as part of first-inference gates. |
| NG-06 | Measured memory admission on local host/GPU | **Untested / infeasible under current estimates** | Artifact 49.72 GiB vs 15.39 GiB RAM / 4 GiB VRAM; active estimate 5.95 GiB before runtime/context; no native allocation/memory snapshot. N3 must obtain measured admission or return a typed capacity rejection; no forced load. |
| NG-07 | First real inference, correctness, quality, performance and manual validation | **Not attempted / NOT TESTED** | No model load/decode; no logits/quality/performance/overlap claims. N3 (after N1/N2) is the proposed bounded first real-inference milestone; later performance/async work requires separate milestones and evidence. |

## 8. Implementation dependency graph

```text
N0  NemoChonk target characterization (this report)                    [COMPLETE — metadata/research only]
 |
 |  RAMforge-only next step (PROPOSED, NOT STARTED)
 +--> N1  RAMforge metadata fidelity & admission hardening
 |        - fix MXFP4 block/type accounting (32,17) + tests
 |        - generalize expert-axis/catalog layout handling or explicit error
 |        - parse per-layer KV array + explicit K/V dims consistently;
 |          mark hybrid KV/SSM/indexer accounting unknown/unsupported
 |        - add nemochonk inspect/plan capability entry with execution=not-yet
 |        - synthetic metadata regression tests; no model load
 |
 |  Separately authorized provider/native gate (PROPOSED, NOT STARTED; NOT RAMforge-only)
 +--> N2  forgeCORE/native NemoChonk execution substrate
 |        - native loader/graph/kernels for hybrid SSM/attention/indexer/
 |          hyper-connection + MoE latent/shared/routed layers
 |        - MXFP4 expert layout/compute + tokenizer + KV/SSM/indexer state
 |        - provider public contract + matching verified native manifest;
 |          separate RAMforge pin-adoption/native-rebuild decision
 |        - provider expert-granular access/slicing evidence if needed for
 |          out-of-core/expert streaming; no async pipeline implied
 |
 |  First real-inference milestone (PROPOSED, NOT STARTED; BLOCKED by N1+N2)
 +--> N3  Bounded NemoChonk real-inference smoke
          - metadata preflight must pass; bounded tiny context/prompt
          - measured memory admission; finite logits/determinism/tokenizer/cleanup
          - typed capacity rejection if measured admission fails (no forced run)
          - no overlap, throughput, quality or manual-validation claim
 |
 +--> N4  Larger-scale out-of-core/expert residency and async pipeline (PROPOSED/NO-GO)
 |        - requires N3, expert-granular native contract, memory/pipeline design
 |        - existing async Stage 0/provider adoption/contract gates apply before
 |          any SSD→RAM→VRAM overlap implementation
 |
 +--> N5  177B target retained as subsequent objective (R10-C-08; NOT EXECUTED)
          - qwen4exp/IQ2_S/IQ4_NL metadata-only rejection; must not be forced
```

**Dependency notes:**

- N1 is independent of provider work and can be a bounded RAMforge-only follow-up; it must not claim execution support.
- N2 is owned by forgeCORE/native and requires separate authorization/coordination; RAMforge must not add direct llama.cpp/ggml FFI or bypass forgeCORE. Any new provider revision/native patch series requires a verified manifest and a separately authorized RAMforge adoption decision; existing async design records (`PROVIDER_COMPATIBILITY_DECISION.md`, `IMPLEMENTATION_PHASE_PLAN.md`, `UNRESOLVED_ISSUES_REGISTER.md`) remain applicable where async/pipeline work relies on provider changes.
- N3 is the **recommended first real-inference milestone** but is not authorized by N0. If standard native loading cannot fit measured memory limits, N3 must stop with a capacity rejection; streaming/expert-granular out-of-core work (N4) must not be falsely marked implemented.
- The previous 177B target (`Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M`, 80,086,292,992 bytes, `qwen4exp`, 512 experts/10 routed, IQ2_S/IQ4_NL) remains a subsequent objective; N0 does not remove or replace that roadmap entry.

## 9. Recommended next milestone and first real-inference milestone

### 9.1 Immediate recommended next milestone — N1 (PROPOSED, NOT STARTED)

**Name:** `N1-NEMOCHONK-METADATA-ADMISSION-HARDENING` (RAMforge-only; no inference).

**Goal:** make RAMforge's metadata/accounting outputs truthful and internally consistent for the NemoChonk artifact before any execution milestone depends on them.

**Minimum scope:**

1. Correct `GgmlType::MXFP4` block/type size to 17 bytes per 32-element block and adjust exact/estimated classification and tests; ensure tensor totals never exceed the artifact's data-section capacity for valid GGUF descriptors.
2. Resolve expert tensor layout handling: identify the expert axis from validated GGUF layout rules or return an explicit structured unsupported-layout error; do not assume `dimensions.last()` is the expert count. Add synthetic multi-dimensional expert fixture tests.
3. Align KV planning/estimation: use explicit `attention.key_length`/`value_length` where present, parse or reject non-scalar/per-layer `head_count_kv` arrays honestly, and report hybrid/SSM/indexer state as unknown/unsupported rather than silent scalar MHA. Ensure `plan`, `memory estimate`, and `kv inspect` do not disagree for the same metadata.
4. Add `nemochonk` to capability documentation/registry as inspect/plan only with `execution=not-yet` and MXFP4 unsupported until execution evidence exists; keep `support`/`plan` preflight fail-closed.
5. Add metadata-only regression tests using synthetic GGUF fixtures (no large model needed) and update roadmap/docs. Do **not** change pins, native files, forgeCORE, or claim execution.

**Acceptance criteria (proposed):**

- For the local metadata-only artifact (or equivalent synthetic descriptors), reported/corrected payload byte accounting is internally consistent with on-disk data-section capacity and produces zero false tensor overlaps.
- `moe catalog` either produces validated per-expert metadata or fails with an explicit unsupported-layout diagnostic naming the expert axis; never silently treats a wrong axis as expert_count.
- `kv inspect`, `plan`, and `memory estimate` agree on explicit K/V dimensions and clearly report unsupported hybrid/per-layer KV unknowns.
- `inspect`/`plan` remain metadata-only; `execution_preflight` remains unavailable for `nemochonk`; no model payload load or inference is performed.
- Workspace checks/native pin unchanged; docs/roadmap/evidence updated.

### 9.2 Recommended first real-inference milestone — N3 (PROPOSED, NOT STARTED, BLOCKED)

**Name:** `N3-NEMOCHONK-FIRST-BOUNDED-INFERENCE` (RAMforge integration; requires N1 + N2 and separate authorization).

**Preconditions (all mandatory):**

- N1 accepted; N2 provider/native architecture and MXFP4/tokenizer/KV support delivered, verified and adopted into RAMforge through an authorized pin/native-manifest decision.
- A documented memory-admission plan for a tiny context on the available host/GPU (measured native allocations, KV/state, compute/runtime and staging; no assumption that full 53.4 GB fits).
- No async pipeline/overlap requirement; if memory admission cannot be met without expert-granular out-of-core movement, stop and route the work to N4 rather than forcing execution.

**Proposed scope and acceptance:**

- Run metadata preflight, then load a bounded tiny context and execute a minimal deterministic prompt/decode on the local NemoChonk artifact (read-only, no artifact changes).
- Record exact model fingerprint, metadata binding, tokenizer round-trip, finite logits/argmax, repeat-run determinism within tolerance, peak host/device memory, and zero-residue cleanup.
- If measured memory or provider capability admission fails, record a typed capacity/unsupported rejection with the exact missing prerequisite; do not claim inference.
- Explicit non-claims at N3: no full-context run, no throughput/performance comparison, no SSD→RAM→VRAM overlap, no training/quantization, no 177B run, no manual hardware validation claim unless executed and separately recorded.

## 10. Evidence index

See [`EVIDENCE_INDEX.md`](EVIDENCE_INDEX.md) for the command/source inventory, exact observed outputs and validation notes. Machine-readable sanitized facts are in [`evidence/derived_metadata.json`](evidence/derived_metadata.json). No absolute local model filesystem path is stored in these public documents.

**Quick references:**

- Baseline commit: `1305190395c230cf9a2afc51ffff2f4dee28d184`; RAMforge forgeCORE pin `55166f98327187c45be245c7b734e90555ab2192`; pinned native upstream `7fe450e19305b828c199d602c23a8337aaa1f03b`, 13 patches / 29 files (verify script rc 0).
- Artifact: two GGUF v3 shards, 1,048 tensors total, 53,382,844,864 bytes (49.72 GiB); corrected payload 53,363,567,164 bytes (49.70 GiB).
- `inspect` profile: `nemochonk`, 40 layers, 512 experts / top-10 / shared-1, 3072 embedding, 1,048,576 context, 262,144 vocab; `execution_supported=false`, `forgecore_execution_supported=false`, `unsupported_tensor_formats=["MXFP4"]`.
- `moe inspect`: 28 MoE layers; `total_routed_bytes=50,734,301,184` reported (corrected 47,915,728,896); `total_shared_bytes=748,683,264`; `executable=false`.
- `moe catalog`: rc 1, `blk.3.ffn_down_exps.weight` outermost dimension 1 vs expert_count 512.
- `kv inspect`: explicit head_dim 256; f16 655,360 bytes/token; `plan` assumes head_dim 192 (125,829,120 vs 167,772,160 bytes at context 256 f16).
- `plan`: `execution_preflight.available=false` for all tested runs; 8G/16G `fits_in_ram=false`; 64G synthetic budget `fits_in_ram=true` but still unsupported.
- Native verification: `verify-native-r124.sh` passed pinned 13-patch/29-file artifact; pinned native source contains 0 `nemochonk` references and defines `GGML_TYPE_MXFP4=39` with 17-byte `block_mxfp4`.

## 11. Roadmap, Hub and mission status

- Roadmap updated: NemoChonk identified as primary upcoming MoE target; 177B retained as subsequent; N1/N2/N3 proposed and not started; N0 research complete only.
- Documentation index updated with this report.
- Hub tracking issue [#17](https://github.com/NeonMC23/RAMforge/issues/17) / Project #6 item `PVTI_lAHOBCifs84BwXpczhTNOhE` records findings and the proposed N1/N2/N3 chain without marking implementation started or completed.
- **Readiness verdict:** N0 characterization complete; **first real inference NOT READY / NOT AUTHORIZED**; all implementation milestones remain proposed/not started; manual validation remains **NOT TESTED**.
