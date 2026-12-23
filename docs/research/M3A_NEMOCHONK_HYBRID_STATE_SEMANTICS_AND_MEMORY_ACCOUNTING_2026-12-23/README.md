# M3-A — NemoChonk hybrid state semantics and memory accounting (2026-12-23)

**Mission:** Establish authoritative, evidence-backed semantics and conservative resource bounds for NemoChonk attention/KV, SSM/recurrent and indexer state on the adopted N2.3 production baseline, and determine whether RAMforge bounded CPU admission facts can be represented safely without loading NemoChonk, creating native context state, or executing the tokenizer/inference.

**Result:** **Yes — bounded CPU admission state facts can now be represented safely as source-derived estimates.** The adopted `b13531` native source defines a deterministic hybrid memory layout for the target metadata: 8 attention layers, 32 recurrent SSM layers, and an 8-layer K-only indexer side cache. RAMforge now validates that exact metadata layout, accounts for all three state components (including native 256-token padding, 32-byte ggml CPU tensor padding and quantized-KV rotation buffers), and exposes the breakdown through requirements/admission while preserving fail-closed behavior for every other or unsupported layout. On the actual target artifact, a read-only metadata probe reports **59,441,152 bytes** total state at requested context 64 (effective 256 cells, F16): attention KV **2,097,152 B**, indexer cache **524,288 B**, recurrent/SSM state **56,819,712 B**, with **no unknown requirements** and `certainty: estimated`.

**Scope boundary:** This is a **source-derived, metadata-only accounting result**, not a target runtime measurement. **No NemoChonk model load, tensor mapping, native context creation, tokenizer execution, decode/inference, GPU execution, M2-A retry, M4 tokenizer validation or N3 work occurred.** The artifact was read-only and unchanged.

**Status:** **M3-A complete for source semantics/accounting and RAMforge representation.** **M2 remains Blocked** pending a separately authorized M2-A retry to load the target and validate the predicted state bytes/effective config/cleanup against native `Context::memory_breakdown`; **M3 shared outcome is complete for authoritative source-derived state facts accepted by RAMforge policy** (runtime confirmation remains part of M2 target evidence); **M4 remains Blocked/independent**; **N3 remains NO-GO / not authorized**. **Tracking:** RAMforge issue #32 / Project item `PVTI_lAHOBCifs84BwXpczhURUbw`; existing M3 item `PVTI_lAHOBCifs84BwXpczhT5-Yk` and parent phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` updated; no duplicate campaign/provider issue created.

**Production baseline:** RAMforge `main` `40de1507421259e4e53efbaec8c7d7360ae21559` before this change; adopted N2.3 forgeCORE `8fe14e3df04bad9f980c8dba09a14942056d211e`; native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; N2.3 manifest `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c` (14 patches / 30 files). No pin/native/provider change.

---

## 1. Answer to the central question and direct questions

**Can authoritative NemoChonk hybrid state facts be derived and represented safely in RAMforge bounded CPU admission without loading the target?**

**Yes, for the validated metadata shape of the adopted target and provider path, as explicit source-derived estimates.** The native source is decisive on the earlier unknowns:

1. **What do the 32 zero `nemochonk.attention.head_count_kv` entries mean?** They are **recurrent SSM layers**, not missing/invalid metadata and not zero-sized attention. In `src/models/nemochonk.cpp:59-60`, the adopted native loader sets `hparams.is_recr_impl[i] = (hparams.n_head_kv(i) == 0)`. Non-recurrent layers are validated to have `n_head_kv(i) == 1` and `n_head(i) == scalar n_head` (`nemochonk.cpp:64-65`). The target has positive entries at layers `[3, 7, 12, 17, 22, 27, 32, 36]` (8 attention layers) and 32 recurrent layers.
2. **What state exists and who owns it?** The default trunk context uses `llama_memory_hybrid_idx` (`llama-model.cpp:3586-3698`; `llama-arch.cpp:1512-1547` includes `LLM_ARCH_NEMOCHONK`; `nemochonk.cpp:188-209` sets attention/recurrent/indexer filters). It contains:
   - an **attention KV cache** (`llama_kv_cache`) for the 8 attention layers only;
   - a **recurrent/SSM cache** (`llama_memory_recurrent`) for the 32 recurrent layers only;
   - a **K-only indexer side cache** (`llama_kv_cache` with synthetic `hparams_idx`) for the same 8 attention layers.
3. **Is it pre-load derivable or only measurable after context creation?** The **layout and byte formulas are pre-load derivable** from GGUF metadata plus the adopted native source and the bounded provider context path. Actual native context allocation (`Context::memory_breakdown` context bytes, effective config) remains **unmeasured** because creating a context is prohibited in M3-A; M2-A retry must validate the prediction.
4. **Can RAMforge safely represent these facts?** **Yes with strict gating and explicit provenance:** RAMforge accepts the hybrid layout only when the metadata satisfies every native invariant that determines allocation; unsupported variants (NextN/MTP layers, sliding window, non-0/1 per-layer KV values, missing/mismatched SSM parameters, extra indexer cache parameters) remain `RequiredResourcesUnknown`. No target byte constant is hardcoded in generic admission logic; all byte values come from metadata and source-defined formulas.
5. **Was the target loaded or measured natively?** **No.** Only metadata-only CLI probes were run (`machine`, `kv inspect`). No `serve`, tokenizer, model/context creation, inference, CUDA or cleanup lifecycle was entered.
6. **Does this unblock N3?** **No.** M2 target load/residency/effective config/cleanup and M4 tokenizer validation remain open, and N3 requires separate authorization.

---

## 2. Adopted native source trace — exact NemoChonk hybrid semantics

All references are to the adopted production native tree (`517de4be6...`/`b13531` + N2.3 manifest).

### 2.1 Architecture and metadata recognition

- `LLM_ARCH_NEMOCHONK` maps to `"nemochonk"` (`llama-arch.cpp:169`) and is classified as hybrid by `llm_arch_is_hybrid` (`llama-arch.cpp:1512-1547`).
- Model dispatch constructs `llama_model_nemochonk` (`llama-model.cpp`, `models/models.h:1773-1789`).
- `llama_model_nemochonk::load_arch_hparams` (`models/nemochonk.cpp:5-82`) reads and validates:
  - indexer: `head_count`, `key_length`, `top_k`;
  - SSM: `conv_kernel`, `inner_size`, `state_size`, `time_step_rank`, `group_count` (optional `decay_min`);
  - fixed architecture constants: `ssm_householder_count = 3`, `relu_clamp = 16.0`;
  - native acceptance constraints include `ssm_d_state == 128`, `ssm_d_conv == 4`, `ssm_dt_rank == ssm_n_group`, `1 <= ssm_n_group <= 256`, `ssm_d_inner == 64 * ssm_n_group`, `dsv4_hc_mult == 3`, `n_expert_shared == 1`, sigmoid gating, `indexer_top_k > 0`, `indexer_head_size > 0`, `indexer_n_head > 0`, equal attention K/V head dimensions;
  - per-layer ownership: `is_recr_impl[i] = (n_head_kv(i) == 0)`; non-recurrent layers require `n_head_kv(i) == 1` and same query head count.
- The target metadata satisfies this shape: `block_count=40`, no `nextn_predict_layers` key (zero MTP blocks), no `sliding_window` key, no `attention.indexer.kpool` key, scalar `head_count=16`, explicit `key_length=value_length=256`, 8 positive `head_count_kv=1` layers and 32 zero layers, `ssm.{conv_kernel=4, group_count=24, inner_size=1536, state_size=128, time_step_rank=24}`, `indexer.{head_count=4, key_length=128, top_k=2048}`.

### 2.2 Memory-class selection and layer ownership

- `llama_model::create_memory` (`llama-model.cpp:3627-3698`) selects:
  - non-hybrid? no; `swa_type` is `LLAMA_SWA_TYPE_NONE` (NemoChonk never sets SWA type/pattern; target has no sliding-window metadata);
  - `layers.use_idx` is true (`nemochonk.cpp:205-206`);
  - therefore `llama_memory_hybrid_idx` is constructed with:
    - `attn_type_k/type_v` from context options;
    - `attn_kv_size = cparams.n_ctx_seq` (padded per-sequence context cells);
    - `recurrent_type_r/type_s = GGML_TYPE_F32` forced (`llama-model.cpp:3666-3667,3688-3689`);
    - `recurrent_kv_size = max(1, cparams.n_seq_max)` (`llama-model.cpp:3668,3690`);
    - `filter_attn`, `filter_recr`, `filter_idx` from `get_memory_layers`.
- `llama_model::get_memory_layers_trunk` (`llama-model.cpp:3759-3766`) restricts to `il < hparams.n_layer()` (trunk only; excludes an MTP draft block if present), with `attn = !is_recr(il)` and `recr = is_recr(il)`.
- `llama_model_nemochonk::get_memory_layers` (`models/nemochonk.cpp:188-209`) sets `idx = il < n_layer && !is_recr(il)` when `indexer_head_size > 0`. For the target: **8 attention KV layers = 8 indexer layers = `[3,7,12,17,22,27,32,36]`; 32 recurrent layers = all other layers.**
- Default context type is trunk (`LLAMA_CONTEXT_TYPE_DEFAULT`); the MTP draft context branch in `get_memory_layers` is not part of target metadata or bounded CPU admission.

### 2.3 Attention KV cache (`mem_attn`)

- `llama_memory_hybrid` constructs `mem_attn` as `llama_kv_cache` with model hparams and the attention filter (`llama-memory-hybrid.cpp:35-54`).
- `llama_kv_cache` (`llama-kv-cache.cpp:70-258`) iterates `il < n_layer_all`, skips layers without KV or filtered out, and allocates per selected layer:
  - K tensor `[n_embd_k_gqa, kv_size, n_stream]`, dtype `type_k`;
  - V tensor `[n_embd_v_gqa, kv_size, n_stream]`, dtype `type_v`.
- For the target attention layers:
  - `n_head_kv = 1` (MQA), `n_embd_head_k = n_embd_head_v = 256`, so `n_embd_k_gqa = n_embd_v_gqa = 256`.
  - `n_stream = kv_unified ? 1 : n_seq_max` (`llama-kv-cache.cpp:91`).
  - `kv_size = cparams.n_ctx_seq`; native context resolution (`llama-context.cpp:455-471`) pads requested `n_ctx` to a multiple of 256, then for split KV computes `n_ctx_seq = pad(n_ctx / n_seq_max, 256)` (rounding `n_ctx` to `n_ctx_seq * n_seq_max`); for unified KV `n_ctx_seq = n_ctx` padded, `n_stream = 1`. Total allocated cells across streams equal RAMforge's `allocated_context_tokens` for both modes.
  - `v_trans = !cparams.flash_attn` affects layout/transposition, not byte count here because `n_embd_v_gqa_max = 256` (zero-KV layers have dimension 0, attention layers 256).
  - No per-layer KV for recurrent layers: `head_count_kv == 0` layers are filtered out of `mem_attn`.

### 2.4 Indexer side cache (`mem_idx`)

- `llama_memory_hybrid_idx` (`llama-memory-hybrid-idx.cpp:19-72`) constructs `hparams_idx` from model hparams and:
  - sets all `n_head_kv_arr` entries to 1;
  - sets `n_embd_head_k_full = indexer_head_size * (indexer_kpool > 0 ? indexer_kpool_row : 1)`. Target has no `indexer.kpool` metadata and `nemochonk.cpp` does not load it, so native `hparams.indexer_kpool` stays default 0 and `n_embd_head_k_full = 128`;
  - sets `n_embd_head_k_mla_impl = n_embd_head_v_mla_impl = indexer_head_size` (128), making the generic KV cache treat it as MLA and allocate **K only, no V**;
  - sets `rope_type = NONE`;
  - creates `llama_kv_cache` with same `kv_size = cparams.n_ctx_seq`, `n_stream = kv_unified ? 1 : n_seq_max`, `type_k` shared with attention K cache (indexer cache uses `type_k`, not a separate dtype), and `filter_idx` selecting the same 8 attention layers.
- Each indexer layer caches **one key head of dimension 128** per token cell; `indexer_n_head=4` affects query graph projection, not cache head count.

### 2.5 Recurrent/SSM cache (`mem_recr`)

- `llama_memory_hybrid` constructs `mem_recr` as `llama_memory_recurrent` with the recurrent filter (`llama-memory-hybrid.cpp:55-68`).
- `llama_memory_recurrent` (`llama-memory-recurrent.cpp:20-182`) allocates on the selected 32 layers:
  - `cache_r_l%d`: dtype F32, width `n_embd_r()`, rows `mem_size * (1 + n_rs_seq)` (non-replay path);
  - `cache_s_l%d`: dtype F32, width `n_embd_s()`, same rows;
  - optional PLE history `p_l` only if `ple_conv_state() > 0` (NemoChonk has no PLE metadata);
  - optional replay tensors `spk_l/spv_l/spgb_l` only if `rs_replay` (requires `n_rs_seq > 0`).
- `llama_hparams` formulas (`llama-hparams.cpp:212-286`):
  - for NemoChonk `ssm_householder_count = 3`, `q = ssm_n_group * ssm_d_state = 24 * 128 = 3,072`:
    - `n_embd_r = (ssm_d_conv - 1) * (q + r * (q + ssm_d_inner)) = 3 * (3,072 + 3 * (3,072 + 1,536)) = 50,688` elements per layer per cell (F32 -> 202,752 B);
    - `n_embd_s = ssm_d_state * ssm_d_state * ssm_n_group = 128 * 128 * 24 = 393,216` elements per layer per cell (F32 -> 1,572,864 B).
  - total per recurrent layer (F32 conv + state) = **1,775,616 B**; 32 layers = **56,819,712 B** at one sequence cell.
- `llama_memory_recurrent` takes `type_r/type_s = GGML_TYPE_F32` regardless of requested KV dtypes; recurrent state is **constant per sequence cell**, not proportional to context tokens. `mem_size = max(1, n_seq_max)`; rows = `mem_size * (1 + n_rs_seq)`. The adopted provider context path leaves `n_rs_seq` at native default `0`; `llama-context.cpp:202-213` only enables delta-net replay if `n_rs_seq > 0` (provider does not set it). Therefore rows = `max(1, n_seq_max)` and `rs_replay = false`.

### 2.6 Allocation alignment and other cache buffers

- ggml CPU tensor allocation aligns each tensor to `TENSOR_ALIGNMENT = 32` (`ggml/src/ggml-impl.h:44`; CPU buffer alignment in `ggml-backend.cpp:3186-3187`) and pads each tensor's allocation size to that alignment in `ggml_backend_buft_alloc_buffer_n_plan` (`ggml-backend.cpp:58-89,163-171`). RAMforge models this per-tensor 32-byte alignment; for the target shapes all state tensor sizes are already multiples of 32.
- For quantized K/V dtypes, `llama_kv_cache` allocates extra F32 Hadamard rotation tensors in `init_rotation` (`llama-kv-cache.cpp:401-523`):
  - attention K: when `type_k` is quantized and head_dim divisible by 64, width `n_rot_k` starts at 64 and doubles while it divides head_dim (256 -> 256), one F32 `n_rot_k x n_rot_k` tensor per attention layer;
  - attention V: when `type_v` is quantized and head_dim divisible by 64, one F32 `64 x 64` tensor per attention layer;
  - indexer K: same quantized-K rule using indexer head_dim 128 -> one F32 `128 x 128` tensor per indexer layer; no indexer V tensor exists.
  - F16/BF16/F32 allocate none. `attn_rot_hadamard` host matrices and ggml context metadata are host-heap bookkeeping outside `memory_breakdown`; they are covered by admission's compute/runtime-overhead/safety-headroom allowances and are not counted in the state breakdown.
- `llama_memory_hybrid_idx::memory_breakdown` (`llama-memory-hybrid-idx.cpp:247-257`) sums `mem_attn`, `mem_recr` and `mem_idx` backend buffers; `llama_kv_cache` includes rotation buffers (`llama-kv-cache.cpp:901-921`); `llama_context::memory_breakdown` (`llama-context.cpp:5921-5950`) groups model (file-backed mapping), memory context bytes and compute buffers by buffer type. This confirms the three state components above are the complete **memory-object state buffers** for the default NemoChonk trunk context.
- MoE cache is not an additional state buffer in the bounded CPU path: `llama_moe_cache::required` is true only for CPU-memory weights in non-host buffers (`llama-moe-cache.cpp:390-412,2900-2908`), which is not the CPU-only host/file-backed path; native would throw rather than silently allocate if required and unconfigured.
- Paged KV is unsupported for NemoChonk in native `create_memory` (paged mode explicitly limited to llama/qwen2/qwen2moe); bounded plan uses non-paged contiguous state.

---

## 3. Memory model and accounting formulas

### 3.1 Classification of facts

| Class | Facts | Source / status |
|---|---|---|
| **Exact metadata facts (read-only)** | 40 layers; per-layer `head_count_kv` 8×1 + 32×0; query heads 16; K/V head dim 256; indexer head_count 4, key_length 128, top_k 2048; SSM conv 4, group 24, inner 1536, state 128, dt 24; no nextn/sliding-window/kpool metadata; 2 shards, 53,382,844,864 bytes; 1,048 tensors; 56 MXFP4 tensors | Actual artifact metadata probe (M2-A + M3-A read-only probes) |
| **Source-derived authoritative layout semantics** | zero `head_count_kv` => recurrent SSM layer; positive = 1-KV-head attention layer; attention KV only on 8 layers; recurrent SSM only on 32 layers; indexer K-only cache on same 8 attention layers; recurrent cache forced F32; provider `n_rs_seq=0`; trunk/default context only | Adopted native `b13531` source trace (§2) |
| **Source-derived allocation formulas / estimates** | attention K/V bytes, indexer K bytes, SSM conv+state bytes, 32-byte tensor alignment, quantized rotation buffers; formulas parameterized by context cells, sequence count, K/V dtypes | Implemented in RAMforge; `certainty: estimated` (metadata/source-derived, not native measured) |
| **Runtime measurements (not performed)** | actual native context `memory_breakdown` context/compute bytes, effective `n_ctx/n_ctx_seq/n_seq_max`, tensor mapping/residency, cleanup | Requires M2-A retry under separate authorization |
| **Explicitly excluded / unknown** | model file-backed weights (already tracked separately as file-backed, not anonymous); compute/graph buffers (existing generic estimate); host heap metadata/vectors/thread stacks (covered by runtime-overhead/headroom allowance); tokenizer execution; MTP draft context; `n_rs_seq>0` replay/snapshot tensors; unsupported metadata variants | Preserved as assumptions/limits; unsupported variants reject `RequiredResourcesUnknown` |

### 3.2 Formulas (validated NemoChonk layout)

Let:
- `A = 8` attention layers, `R = 32` recurrent layers, `I = 8` indexer layers (all derived from `head_count_kv` positives/zeros);
- `D_k = D_v = 256`, `D_idx = 128` (indexer head dim);
- `cells = allocated_context_tokens` after native 256-token padding and sequence partitioning (`PerSequence`: `n_seq_max` streams each with `n_ctx_seq` padded cells; `Unified`: one stream with padded full context). RAMforge's existing `allocated_context_tokens_checked` matches native `llama-context.cpp:455-471`;
- `rows = max(1, n_seq_max) * (1 + n_rs_seq)` with provider `n_rs_seq = 0` => `max(1, n_seq_max)`;
- `align32(x) = ceil(x / 32) * 32`.

Then:
- **Attention KV** (attention layers only; MQA, 1 KV head):
  - K main per layer = `row_bytes(type_k, D_k) * cells`; K rotation (if quantized K and `D_k % 64 == 0`) = `align32(4 * n_rot_k(D_k)^2)`;
  - V main per layer = `row_bytes(type_v, D_v) * cells`; V rotation (if quantized V and `D_v % 64 == 0`) = `align32(4 * 64^2)`;
  - `attention_kv_bytes = A * (align32(K_main) + K_rot + align32(V_main) + V_rot)`.
- **Indexer cache** (K-only, dtype = `type_k`, 1 key head per layer, `D_idx`):
  - `indexer_cache_bytes = I * (align32(row_bytes(type_k, D_idx) * cells) + K_rot_idx)` where `K_rot_idx` follows the same quantized-K rule with `D_idx`.
- **Recurrent/SSM state** (32 layers, F32 conv + state, per sequence rows):
  - `conv_tensor = align32(n_embd_r * rows * 4)`, `state_tensor = align32(n_embd_s * rows * 4)`;
  - `recurrent_state_bytes = R * (conv_tensor + state_tensor)`;
  - for target metadata `n_embd_r = 50,688`, `n_embd_s = 393,216` -> `1,775,616 B` per layer per row; 32 layers -> `56,819,712 B` at one sequence row.
- **Total state estimate** = `attention_kv_bytes + indexer_cache_bytes + recurrent_state_bytes`.

`KvEstimate` keeps `k_bytes`/`v_bytes` as attention K/V components (including rotation buffers), adds `indexer_cache_bytes` and `recurrent_state_bytes`, and reports their sum as `total_bytes` for hybrid layouts. Non-hybrid architectures keep the previous 0 values/behavior.

### 3.3 Target values (actual target metadata; read-only computation)

| Requested context | Effective cells (seq 1) | Attention KV (F16) | Indexer cache (F16) | Recurrent/SSM (F32) | Total state |
|---:|---:|---:|---:|---:|---:|
| 64 | 256 | 2,097,152 B (2.0 MiB) | 524,288 B (0.5 MiB) | 56,819,712 B (54.1875 MiB) | **59,441,152 B (56.6875 MiB)** |
| 256 | 256 | 2,097,152 B | 524,288 B | 56,819,712 B | 59,441,152 B |
| 4,096 | 4,096 | 33,554,432 B (32 MiB) | 8,388,608 B (8 MiB) | 56,819,712 B | 98,762,752 B (94.1875 MiB) |
| 1,048,576 | 1,048,576 | 8,589,934,592 B (8 GiB total K+V) | 2,147,483,648 B (2 GiB) | 56,819,712 B | 10,794,237,952 B (~10.05 GiB) |

Quantized types: F16/F16 target values above; F32/F32 at 256 cells = 2,097,152 B K + 2,097,152 B V + 1,048,576 B indexer + 56,819,712 B recurrent = **62,062,592 B**. Q8_0/Q8_0 at 256 cells adds native rotation buffers: attention K 2,654,208 B, V 688,128 B, indexer 802,816 B, recurrent 56,819,712 B = **60,964,864 B**. (Rotation buffers depend on native default `model.attn_rot`; enabling `LLAMA_ATTN_ROT_DISABLE` can only lower the allocation, so including them is conservative.)

**What this is not:** these are not resident-page measurements, not `state_size` serialization bytes, not file sizes and not a promise of native allocation success. They are source-derived estimates for the validated layout and provider context path; M2-A retry must compare them with native `memory_breakdown`.

---

## 4. RAMforge minimal coherent change

### 4.1 Files and behavior

- `crates/ramforge-runtime/src/model_architecture.rs`
  - records optional `nextn_predict_layers` metadata (`skip_serializing_if = None`, default absent = 0) so the hybrid layout can fail closed on MTP variants;
  - clarifies generic zero-entry/non-KV limitation wording without pretending architecture-specific accounting applies to every architecture.
- `crates/ramforge-runtime/src/kv_intel/architecture.rs`
  - adds `HybridStateLayout` (`nemochonk-hybrid-v1`) with strict validation of all native layout invariants and formula constants derived from adopted source (`ssm_householder_count=3`, F32 recurrent bytes, 32-byte alignment, quantized rotation rules);
  - adds `KvStateBreakdown` and optional `hybrid_state` on `KvArchitecture`;
  - `KvArchitecture::from_architecture` accepts zero `head_count_kv` entries **only** for a fully validated `nemochonk` hybrid layout; all other architectures and all unsupported/mismatched NemoChonk metadata variants keep the previous `zero entries` / `non-KV state` fail-closed errors;
  - validates native constraints for SSM (`state_size=128`, `conv_kernel=4`, `group_count 1..=256`, `time_step_rank==group_count`, `inner_size==64*group_count`), attention (`head_count_kv` entries only 0/1, query heads scalar, equal K/V dims), indexer (required `head_count/key_length/top_k`, no extra numeric cache parameters such as `kpool`), no nextn/sliding-window;
  - computes attention K/V, indexer K, recurrent SSM bytes with native padding/alignment/rotation rules; adds `indexer_cache_bytes`/`recurrent_state_bytes` to `KvEstimate`; non-hybrid estimates are numerically unchanged;
  - hybrid layout sets `confidence_bps=6500` and empty `unknowns` (source-derived estimate, not measured).
- `crates/ramforge-runtime/src/model_requirements.rs`
  - adds optional `state_breakdown: Option<KvStateBreakdown>` (`serde(default, skip_serializing_if=None)`) to `ModelRequirements`; validates components sum to `total_state_bytes` and match `kv_cache_bytes`;
  - hybrid `kv_cache_bytes` is the total context state figure with explicit detail/provenance and an assumption listing exact component bytes, allocated cells, provider `n_rs_seq=0`/default trunk scope, and "not a native measured allocation";
  - `apply_kv_cache_types` recomputes components and breakdown by typed K/V dtypes; legacy bytes-per-element configuration for hybrid layouts fails closed ("typed K/V cache types are required") rather than guessing mixed dtypes with F32 recurrent state;
  - other architectures and incomplete/invalid NemoChonk metadata keep `RequiredResourcesUnknown` and non-KV unknown notes unchanged.
- `crates/ramforge-runtime/src/bounded_cpu.rs`
  - when a validated breakdown is present, adds HostAnonymous Estimated components `kv-cache` (attention KV), `indexer-cache`, and `non-kv-state:ssm` (recurrent state), accounts all three in `known_anonymous`/host totals, and suppresses duplicate Unknown non-KV notes for the accounted `ssm`/`indexer` kinds;
  - when no breakdown is present, behavior is identical to before (unknown KV/non-KV states reject `RequiredResourcesUnknown`);
  - adds an admission assumption that hybrid state is source-derived and still requires native `memory_breakdown` verification after context creation.
- `crates/ramforge-runtime/src/memory_intel/estimate.rs` adds an explicit hybrid-state assumption without changing compute/runtime-overhead estimates.
- `crates/ramforge-runtime/src/kv_intel/mod.rs` exports `HybridStateLayout`/`KvStateBreakdown`.
- Test/helper struct literals updated for optional fields (`state_breakdown: None` / `nextn_predict_layers: None`). No changes to forgeCORE, native, ggml, forge-sys, provider contracts or admission fail-closed semantics for unresolved states.

### 4.2 Focused tests added

1. `kv_intel::architecture::tests::nemochonk_hybrid_state_layout_matches_native_formulas` — validates target metadata shape, 8/32/8 ownership, exact F16 values at 64/256/4096 cells and Q8_0 rotation-inclusive values.
2. `kv_intel::architecture::tests::nemochonk_hybrid_layout_variants_fail_closed` — rejects NextN/MTP, sliding-window, altered SSM state size, indexer `kpool` parameter, and non-0/1 `head_count_kv` values with explicit reasons (zero-containing variants retain `zero entries`).
3. `model_requirements::tests::nemochonk_hybrid_state_requirements_are_accounted_from_metadata` — actual metadata-shape synthetic GGUF gives 59,441,152 B/breakdown/empty unknowns, retypes to Q8_0 -> 60,964,864 B and back, validates breakdown, and fails closed for legacy bytes-per-element config.
4. `bounded_cpu::tests::hybrid_state_breakdown_admits_without_unknown_requirement` — bounded admission admits the synthetic target-shaped requirements with three Estimated HostAnonymous components and no unknown requirement/component.
5. `model_architecture::tests::nextn_predict_layers_is_preserved_as_optional_metadata` — extraction and absent-default behavior.
Existing synthetic hybrid/MoE and zero-entry tests remain fail-closed and pass unchanged.

---

## 5. Actual target metadata-only probe results

No model/context was loaded. Commands ran on the actual read-only shards with the canonical CPU libraries and the rebuilt RAMforge CLI.

- `ramforge machine --model ...-00001-of-00002.gguf --json --export --context 64 --batch 1 --threads 2 --no-prefetch --no-repack --ubatch 1 --sequences 1` — **exit 0**, stderr empty; metadata/machine evaluation only.
  - `model_requirements.kv_cache_bytes`: `bytes=59441152`, `certainty="estimated"`, detail `"architecture-derived hybrid state estimate (attention KV + indexer cache + recurrent F32 state): attention_kv=2097152 indexer_cache=524288 recurrent_state=56819712 total=59441152 bytes; source-derived estimate, not a native measured allocation"`.
  - `model_requirements.state_breakdown`: `{attention_kv_bytes:2097152, indexer_cache_bytes:524288, recurrent_state_bytes:56819712, total_state_bytes:59441152}`.
  - `model_requirements.unknown_requirements`: `[]`.
  - assumption records 8 attention layers, 8 indexer layers (key dim 128), 32 recurrent SSM layers (F32 state), 64 context tokens -> 256 allocated cells, component/total bytes, n_rs_seq=0/default trunk scope, not native measured.
- `ramforge kv inspect --context 64 --json <shard1>` — **exit 0**, stderr empty:
  - `architecture.architecture="nemochonk"`, `layers=40`, `kv_heads_per_layer` 40 entries with 8 ones, `hybrid_state.layout="nemochonk-hybrid-v1"`, `attention_layers=8`, `recurrent_layers=32`, `indexer_layers=8`, `ssm_conv_state_elements=50688`, `ssm_recurrent_state_elements=393216`, `ssm_bytes_per_element=4`, `unknowns=[]`;
  - F16/F16 estimate at 64 context: allocated 256 cells, K 1,048,576, V 1,048,576, indexer 524,288, recurrent 56,819,712, total 59,441,152; F32/F32 62,062,592; BF16 59,441,152; Q8_0 includes rotation buffers as tested.
- Execution capability/registry is unchanged: `nemochonk` remains unregistered for execution; generic plan still reports unsupported execution architecture; no `serve --bounded-cpu` attempt was made in M3-A. The `machine` probe does not load the model, tokenizer or native library model state.

**Artifact unchanged verification:** both shards' sizes, mtimes and SHA-256 match M2-A exactly:
- shard 1: `49,524,185,280` B, mtime `2026-12-19 22:54:26.424055346 +0100`, SHA-256 `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d`;
- shard 2: `3,858,659,584` B, mtime `2026-12-19 22:47:23.885159254 +0100`, SHA-256 `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4`;
- fingerprint `fnv1a64:55398542d5526abb:size=53382844864`.
No leftover `ramforge`/`llama` process remained after probes.

---

## 6. Verification results

| Check | Result |
|---|---|
| `cargo check -p ramforge-runtime --all-targets` | exit 0 (pre-existing warning class only) |
| Focused new tests | 5/5 new tests pass (two architecture, one requirements, one admission, one nextn extraction) plus existing zero-entry/metadata suites |
| `scripts/test.sh -p ramforge-runtime --lib` | **1009 passed / 0 failed / 2 ignored** after changes (includes 5 new runtime lib tests) |
| `scripts/test.sh -p ramforge-runtime --test metadata_foundations --test kv_intel --test memory_intel_pipeline --test resource_profile_bench` | all exit 0; 7+7+1 passed, 2 ignored benchmark tests |
| Full workspace suite `scripts/test.sh --workspace` (canonical CPU native libs) | **1,319 passed / 0 failed / 138 ignored** (prior baseline 1,314 + 5 new tests; 47 result blocks including doc-tests; no model/NemoChonk load) |
| Scoped `cargo clippy -p ramforge-runtime --all-targets` | exit 0; pre-existing warning classes only; no new warnings in changed code (new `is_multiple_of` warnings fixed) |
| Formatting | changed/new code checked with `rustfmt --edition 2021 --check`; passes on all changed files except pre-existing diffs in untouched regions of `inference_service.rs`/`profiling.rs` (not reformatted); `git diff --check` clean |
| Artifact verification | sizes/mtimes/SHA-256 unchanged from M2-A |
| No target load/context/tokenizer/inference | confirmed; only metadata-only CLI probes and unit/integration tests on synthetic fixtures/existing fixtures |

**Limitations:** full workspace suite exercises existing tiny-fixture/provider tests and synthetic metadata tests, not NemoChonk; the 138 ignored tests (real-model/manual/CUDA/lifecycle-gated) were not executed. No hardware/manual validation was performed. M2-A/M4/N3 remain outside this authorization.

---

## 7. Safety decision, residual risks and M2-A retry contract

### 7.1 Decision

RAMforge can safely represent the validated NemoChonk state facts as **Estimated HostAnonymous requirements** because:
- every byte term is derived from exact metadata plus adopted native source formulas, not guesses/file sizes/serialization `state_size`/aggregate `memory_breakdown`;
- the layout gate fails closed unless all metadata invariants needed for the formula hold, including absence of unsupported MTP/sliding-window/indexer-pool variants;
- unsupported architectures and incomplete target variants still reject `RequiredResourcesUnknown`;
- admission continues to include compute estimate, runtime overhead and safety headroom; it does not claim a measured allocation;
- post-context M5/residency checks and planned M2-A retry will measure native memory and reject/revise on mismatch.

### 7.2 Assumptions that M2-A retry must verify

1. **Native context state buffers match the prediction:** at targeted bounded request (context 64 -> effective `n_ctx=256`, `n_ctx_seq=256`, `n_seq_max=1`, F16 K/V, CPU-only, `offload_kqv` CPU, `n_rs_seq=0`, non-paged, default trunk), native `Context::memory_breakdown` CPU **context bytes** should equal **59,441,152 B** for the hybrid memory object (attention KV 2,097,152 + indexer 524,288 + recurrent 56,819,712). Any mismatch is a real finding (e.g., hidden buffer, different alignment/type resolution) and must trigger fail-closed review/rejection, not be normalized away.
2. **Model weights remain file-backed/reclaimable** under `MmapNoPrefetch` + no repack; context+compute anonymous bytes are measured post-load and checked against admission/headroom. The generic compute estimate remains an estimate until M2 measures it.
3. **Effective configuration**: M5 validates post-open `n_ctx/n_ctx_seq/n_batch/n_ubatch/n_seq_max` against policy and re-admits with effective values; state breakdown recalculates with effective context when requirements are re-evaluated.
4. **Residual host overhead** (ggml metadata contexts, cell/vector bookkeeping, thread stacks, rotation hadamard host vectors, backend scheduler) is not in the state byte figure; it is intended to be covered by the 512 MiB runtime-overhead + 256 MiB safety headroom allowances. M2 should verify no large unaccounted allocation exists.
5. **No MTP/draft, no `n_rs_seq>0`, no sliding-window/kpool, no paged KV** in this targeted bounded path. If any is enabled later, layout/accounting must be re-derived/revalidated; unsupported variants remain fail-closed.
6. **Quantized KV rotation buffers**: native environment variable `LLAMA_ATTN_ROT_DISABLE` can disable rotation matrices; including them keeps the estimate conservative. If M2 uses quantized KV, compare measured context bytes to the rotation-inclusive prediction or record the env setting.

### 7.3 Remaining blockers and ownership

- **M2 (Blocked, owner RAMforge validation + provider/native facts):** target model load, all-tensor host/file-backed verification, context creation, measured memory/effective config, cleanup/zero-residue. Next step is a separately authorized **M2-A retry** under the same bounded CPU policy, now with concrete state components and an explicit validation check against native `memory_breakdown`; typed capacity/native/tokenizer failure remains an acceptable outcome.
- **M4 (Blocked, independent):** `tekken-num3` tokenizer load/encode/decode/parity decision; no tokenizer execution occurred here.
- **Provider/upstream coordination:** No provider API/ABI change or issue is requested by M3-A; existing N2.3 `Context::memory_breakdown` (aggregate by buffer type) and `state_size` (serialization-only) satisfy post-context validation of the source-derived state figure without a per-layer contract. If M2-A reveals unaccounted native state or an inability to validate aggregate context bytes, route precise evidence through existing Hub M3/provider coordination under separate authorization; do not modify forgeCORE/native from RAMforge.
- **N3/M6:** NO-GO; no inference, tokenizer execution, GPU or manual validation authorized.

---

## 8. Readiness assessment

- **Updated demonstrated technical readiness:** **~39%** (range **~32–45%**, medium-low confidence; engineering judgment, not execution probability). M1's weighted method scored hybrid state semantics (weight 12) at 10%; M3-A raises that area to ~55% for source-authored semantics + RAMforge implementation + actual target metadata validation, while target context/state measurement, model load and end-to-end execution remain absent (end-to-end load/inference 0%). Generic/foundation, tokenizer, target load/residency/cleanup and N3 authorization gates are otherwise unchanged.
- **Hard blockers remaining:** target native model load/tensor mapping/graph execution (M2), target memory/effective-config/cleanup measurement and post-context state verification (M2), `tekken-num3` validation/decision (M4), and explicit N3 authorization.

---

## 9. Exact evidence commands and publication state

Commands (artifact paths omitted/standardized; all read-only):

| Command | Result |
|---|---|
| Read-only GGUF metadata header parse (shard 1) | 67 metadata keys; target shape confirmed; no nextn/sliding-window/indexer kpool keys |
| `git -C native/src rev-parse HEAD` / `describe --tags` | `517de4be6d22b2a9d6612a384d8d4520ba519cd5` / `b13531` (30 modified files per adopted manifest) |
| `cargo check -p ramforge-runtime --all-targets` | exit 0 |
| `scripts/test.sh --workspace` | exit 0; **1,319 passed / 0 failed / 138 ignored** |
| `cargo clippy -p ramforge-runtime --all-targets` | exit 0; pre-existing warning classes only |
| `ramforge machine --model <shard1> --json --export --context 64 --batch 1 --threads 2 --no-prefetch --no-repack --ubatch 1 --sequences 1` | exit 0; state breakdown + 59,441,152 B; `unknown_requirements=[]`; metadata-only |
| `ramforge kv inspect --context 64 --json <shard1>` | exit 0; hybrid layout fields and 59,441,152 B F16 estimate; metadata-only |
| `stat`/`sha256sum` on both shards | sizes/mtimes/hashes unchanged from M2-A |
| `pgrep -af 'ramforge|llama'` | no leftover process from probes |

**Publication:** research report under `docs/research/M3A_NEMOCHONK_HYBRID_STATE_SEMANTICS_AND_MEMORY_ACCOUNTING_2026-12-23/README.md`; implementation/test commit and docs/index/roadmap commit pushed to RAMforge `main`; tracking issue #32 / Project item `PVTI_lAHOBCifs84BwXpczhURUbw` and existing Hub M3/M2/M4/phase items updated with sanitized evidence; no provider issue/campaign duplicated; no forgeCORE/native changes. **Manual validation: NOT TESTED. NemoChonk execution: NOT TESTED. Inference/tokenizer execution: NOT TESTED.**
