# N2 — NemoChonk execution gap analysis & implementation design (2026-12-20)

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (RAMforge repository only)
**Status:** **investigation/design complete for RAMforge scope**; provider/native implementation, pin adoption and first bounded inference remain **NOT AUTHORIZED / NOT STARTED**
**Baseline:** RAMforge `main` `8d80a9b6a3af6d238c94def4b0ddb06ed221a345` (N1 final; clean at N2 start and throughout design work)
**Dependency pin:** forgeCORE `55166f98327187c45be245c7b734e90555ab2192` unchanged; pinned native upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 changed files; public forgeCORE `main` observed at `0f254cb6f3dcf61e9781e78e48ed8bf220533bee` (docs-only N1 audit; code/contract baseline `635cc40`; 14/29 public native series; not adopted)
**Target artifact (public name):** `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (two GGUF v3 shards; local absolute path intentionally omitted)
**Related reports:** N0 `docs/research/NEMOCHONK_95B_TARGET_ASSESSMENT/README.md`; N1 `docs/research/N1_METADATA_ADMISSION_HARDENING_2026-12-20/README.md`
**Provider handoff:** RAMforge issue #21 `[Coordination → forgeCORE] N2 NemoChonk execution gap analysis & implementation design — provider/native requirements and questions` (OPEN pending acknowledgment; no provider change authorized)
**Manual validation:** **NOT TESTED**

**Separation of states (not interchangeable):**

| State | Result |
|---|---|
| N2 design readiness | **Ready / complete** for the RAMforge investigation/design scope (this report) |
| Implementation authorization | **Not granted** for NemoChonk execution, provider/native changes, pin adoption or async pipeline |
| Executable capability | **No** — target remains unregistered/unimplemented/unvalidated/non-executable on the current pin and runtime |
| Hardware validation | **Not performed / NOT TESTED** — no model load, no context creation, no decode/inference |

**Scope non-claims:** no RAMforge source/runtime/API/test change; no forgeCORE, llama.cpp/ggml, pin, native patch or model change; no model payload load, no context creation and no inference/decode; no tokenizer execution; no performance, quality, memory-admission or hardware-validation claim. This report is an implementation design and coordination handoff, not authorization.

---

## 1. Outcome and recommended path

**N2 design is complete. NemoChonk remains non-executable; the shortest technically sound path to first real MoE inference is provider/native-first, followed by a bounded, canonical, CPU-only, file-backed native execution smoke before any GPU expert streaming or async overlap.**

### 1.1 Decisive findings

1. **The primary blocker is provider/native, not RAMforge metadata or routing code.** The pinned native substrate has no `nemochonk` architecture: no `LLM_ARCH_*` enum/name mapping, no model/hparams/tensor-map class, no graph builder, no hybrid-memory wiring. `llama_model_create` rejects the artifact with `unknown model architecture: 'nemochonk'` before any tensor payload can execute.
2. **A second native load gate is the tokenizer pre-type.** The GGUF declares `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=tekken-num3`. Pinned native dispatch recognizes `tekken` but not `tekken-num3`; `llama-vocab.cpp` throws `unknown pre-tokenizer type: 'tekken-num3'`. RAMforge's own tokenizer also ignores the pre-tokenizer variant and uses a simplified heuristic GPT-2 BPE, unvalidated against Tekken.
3. **The architecture is materially new relative to existing native architectures, though primitives are reusable.** The artifact has four per-layer tensor signatures across 40 layers and tensor families with no pinned-native name mapping (`hc_attn_mix/read/write`, `hc_ffn_mix/read/write`, `hc_moe_read`, `hc_head_read`, `ffn_pre_exp_norm`; a two-matrix routed MoE with latent down/up/norm and no gate-expert tensor; distinct attention shapes on indexer versus SSM layers). Existing hybrid/DSA/hyper-connection/MoE/MXFP4 primitives are building blocks, not execution evidence.
4. **Native MXFP4 kernels exist, but provider MXFP4 support is incomplete/invalidated.** Native CPU and CUDA code contain the one 17-byte/32-value MXFP4 layout and `MUL_MAT_ID`/MMQ paths (including Ampere). However forgeCORE `DType`/`QuantFormat`/`gguf::inspect` do not represent MXFP4 (id 39 is rejected), the provider CUDA-expert dtype set excludes it, and RAMforge's dynamic CUDA bridge admits only `F32/Q4_K/Q5_0/Q8_0`. Native kernel presence is not NemoChonk or callback execution evidence.
5. **Hybrid KV/SSM/indexer state is not authoritative yet.** The artifact has `attention.head_count_kv` with eight `1` entries (layers 3, 7, 12, 17, 22, 27, 32, 36 — the indexer layers) and 32 zeros; explicit K/V length 256; SSM metadata on 32 layers; indexer metadata on 8 layers. N1 correctly refuses scalar/homogeneous KV accounting because zero-entry semantics and SSM/indexer state bytes are not established. Pinned native has no `nemochonk` filters or state layout; forgeCORE exposes only layer-0 `n_head_kv`, no per-layer hybrid state API, and `state_size` is serialization size, not residency.
6. **Memory feasibility is tight but not a reason to force streaming first.** The artifact is 49.72 GiB; the corrected active-weight working set is 5.945 GiB (5.074 GiB fixed/non-routed including shared experts + 0.872 GiB routed experts selected at top-10 across 28 MoE layers). Host RAM is 15.39 GiB total with only ~4.7–4.8 GiB available at N2 observation (swap already heavily used); VRAM is 4 GiB. Full resident loading/repacking is impossible. A **file-backed mmap (`use_extra_bufts=false`, `mmap-no-prefetch`), CPU-only, tiny-context** canonical native path may fit because weights are reclaimable page cache and layer-by-layer routing touches only active experts (~31.9 MiB per MoE layer). This is an **unproven hypothesis requiring measured admission**, not a fit claim. If canonical mmap execution cannot be admitted, N3 must return a typed capacity rejection; dynamic expert streaming belongs to a later milestone.
7. **RAMforge's generic metadata/MoE catalog work is usable but not execution support.** N1 correctly reports 28 MoE layers / 14,336 experts / 3,342,336 bytes per expert / 47,915,728,896 routed bytes, and `capability_assessment` reports `nemochonk` unregistered/unimplemented/unvalidated/non-executable. Static `plan` remains legacy-executor-oriented and reports execution preflight unavailable; `InferenceService::load` attempts native load without enforcing the capability registry; the CLI forgeCORE path warns for unvalidated architectures. N3 needs real provider evidence, not just metadata.

### 1.2 Recommended route (shortest technically sound path)

```text
N2 design (this report)                         [COMPLETE — docs/coordination only]
  |
  +--> N2-I provider/native implementation      [NOT AUTHORIZED]
  |      native `nemochonk` loader + tensor map + graph + hybrid state/KV
  |      + `tekken-num3` pre-tokenizer + MXFP4 compute parity on NemoChonk
  |      + provider facts/tests/native manifest candidate
  |
  +--> N2-P separate pin/adoption decision      [NOT AUTHORIZED]
  |      verify native manifest; adopt forgeCORE revision + native build;
  |      update RAMforge dependency contract/tests/docs
  |
  +--> N3 first bounded inference (RAMforge)    [NOT STARTED; requires N2-I + N2-P]
  |      CPU-only canonical native execution; file-backed mmap; no-repack;
  |      no-prefetch; tiny context; explicit token IDs; finite-logit
  |      determinism; measured memory admission; zero-residue cleanup
  |
  +--> N3.1 optional canonical partial GPU      [LATER]
  |      only after CPU baseline; no RAMforge dynamic expert callback required
  |
  +--> N4 out-of-core/expert streaming/async    [LATER; separate authorization]
         requires provider MXFP4 callback/dtype work, expert-granular contract
         work, RAMforge bridge validation, and Stage 0/async gates
```

**Why this order is shortest and soundest:**

- No RAMforge-side work can bypass native architecture/tokenizer absence without violating ownership (direct FFI is forbidden) or building a second full architecture executor in RAMforge's legacy path (large, unauthorised, unvalidated).
- Canonical native execution does **not** require the RAMforge callback-scoped CUDA expert bridge or its MXFP4 extension. It only requires native architecture/tokenizer/hybrid-state support and a verified native/pin adoption.
- GPU dynamic expert streaming adds provider API, dtype, hardware and lifetime work and is not needed to answer whether first inference is possible at tiny context with mmap. It must not be conflated with N3.
- A CPU-first baseline isolates numerical/logit/tokenizer/KV-state acceptance from GPU driver/placement variables. GPU offload can then be compared against a real CPU baseline in N3.1.

---

## 2. Baseline, scope and method

### 2.1 Observed state at N2

| Item | Observed value |
|---|---|
| RAMforge `main` | `8d80a9b6a3af6d238c94def4b0ddb06ed221a345` (clean; local/origin/public match at N2 start) |
| forgeCORE pin | `55166f98327187c45be245c7b734e90555ab2192` (unchanged; 13-patch/29-file native tree) |
| Native upstream pin | `7fe450e19305b828c199d602c23a8337aaa1f03b` (`v0.5.0`) |
| Public forgeCORE `main` | `0f254cb6f3dcf61e9781e78e48ed8bf220533bee` (N1 audit docs; code baseline `635cc40`; 14/29 public native series; not adopted) |
| N2 tracking | RAMforge issue #20 / Project #6 item `PVTI_lAHOBCifs84BwXpczhTRQjo`; shared parent `PVTI_lAHOBCifs84BwXpczhTRQkQ` |
| Provider handoff | RAMforge issue #21 / Project #6 item `PVTI_lAHOBCifs84BwXpczhTRVXk` (OPEN) |
| Host CPU/RAM | 6 physical cores / 12 logical threads; 16,525,172,736 bytes total (~15.39 GiB); 5,043,027,968 bytes available (~4.70 GiB) at N2 readback (5.20 GiB at session start; 7.35 GiB in N0); swap ~15.39 GiB total with ~12.15 GiB used |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4,096 MiB total, 3,625 MiB free (~3.54 GiB) at session start; driver 620.85.02 |
| Artifact | `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`; 53,382,844,864 bytes (49.72 GiB), two GGUF v3 shards, 1,048 tensors |

### 2.2 Method and evidence classes

- **Read-only source inspection:** pinned native tree (`src/llama-*.cpp/.h`, `src/models/*`, `ggml/src/ggml-cpu/*`, `ggml/src/ggml-cuda/*`), forgeCORE pinned crate at `55166f9`, RAMforge current runtime/CLI/support/KV/cache code.
- **Metadata-only tool output:** current built RAMforge CLI `inspect --json --max-tensors 2000`, `moe catalog --json`, `kv inspect --json`, `plan --ram 8G --context 256 --json`, `memory estimate --context 256 --gpu-layers 0 --json` against the target artifact directory. These read headers, descriptors and metadata only; no context was opened and no tensor payload was consumed for inference.
- **Derived arithmetic:** byte totals, active/fixed/shared/routed working set, per-layer working set, KV/indexer/SSM analytical bounds. Derivation assumptions are stated explicitly.
- **Hub readback:** Project #6 README/items, RAMforge issues, forgeCORE N1 audit/issue state.
- **Evidence classes:** `metadata fact`, `source finding`, `derived arithmetic`, `design proposal`, `unknown/unvalidated`. No `hardware validation` evidence exists.

### 2.3 Not performed

- No `ForgeCoreModel::load*`/`Model::load_with_options` call against the target; no native context open; no tokenizer execution; no logits/decode/generation; no `memory inspect` model load; no artifact write.
- No RAMforge/forgeCORE/native source or test change in N2; no cargo workspace test rerun is claimed for N2 (N1 baseline remains 1,291 passed / 0 failed / 138 ignored per N1 report). N2 changes are documentation/coordination only; `git diff --check` is run for the docs commit.
- No new hardware benchmark, swap analysis beyond `free -b` observation, or provider response is claimed.

---

## 3. Execution path trace (from discovery to cleanup)

The table traces the **actual current path and first failing gate** for the target artifact. Stage names match the code boundaries.

| # | Stage | Current behavior for NemoChonk | Evidence | Status / first gate |
|---:|---|---|---|---|
| 1 | Discovery / sharded GGUF metadata | `discover_model_set` discovers both shards; merged `GgufModel` has 1,048 tensors, 67 metadata keys, no payload load. | N0/N1; fresh `inspect` rc 0 | Works (metadata only) |
| 2 | Generic accounting / MoE catalog | Corrected MXFP4 17-byte geometry gives 53,363,567,164 tensor bytes; `moe catalog` rc 0 with 28 MoE layers / 14,336 experts / 3,342,336 bytes per expert. | Fresh `inspect`, `moe catalog`; N1 report | Works (metadata/arithmetic only) |
| 3 | Capability / KV inspection | `capability_assessment`: metadata recognized, not registered, generic planning true, legacy/forgeCORE implemented/validated/preflight false. `kv inspect` supported=false due 32 zero entries; SSM/indexer state explicit unknown. | Fresh `inspect`, `kv inspect`; `support.rs`; `kv_intel/architecture.rs` | Inspect/plan only; execution unclaimed |
| 4 | Static `plan` | Metadata plan succeeds with `execution_preflight.available=false` (unsupported architecture `nemochonk`, legacy preflight) and `kv_capacity.estimated_bytes=null/certainty=unknown`. `memory estimate` weights 53,363,567,164 / KV 0 explicit unknown / confidence 3000 bps; it assumes legacy repack overhead ~26.68 GB, so its 80.85 GB host figure is not the native mmap path. | Fresh `plan`, `memory estimate`; `plan.rs:128-146`; `model.rs:40-55` | Not a native execution/x feasibility proof |
| 5 | Tokenizer construction | RAMforge `Tokenizer::from_gguf` reads GPT-2/262,144 tokens/532,391 merges and builds hash maps, but ignores `tekken-num3` pre-tokenizer variant and uses a simplified whitespace/`Ġ` heuristic BPE. No execution validation. Overall tokenizer memory is unmeasured. | `tokenizer.rs:205-420`, `485-492`, `607-696` | Unvalidated; text-prompt parity gate |
| 6 | Native model load through forgeCORE | `InferenceService::load` calls `ForgeCoreModel::load_for_execution_with_options` -> forgeCORE `Model::load_with_options` -> native `llama_model_load_from_file`. Native `llama_model_create` maps `general.architecture=nemochonk` via `llm_arch_from_string` to `LLM_ARCH_UNKNOWN` and throws `unknown model architecture: 'nemochonk'`. No tensor payload is loaded. | `inference_service.rs:4040-4075, 4269-4275`; `forgecore.rs:322-390, 391-555`; native `llama-model.cpp:455-461, 436-437`; `llama-arch.cpp:36-162` | **BLOCKED — N2-B01** |
| 7 | Native vocabulary load (if arch added) | Native `llm_load_vocab` dispatch accepts `tokenizer_pre == "tekken"` only; `tekken-num3` falls through to `unknown pre-tokenizer type: 'tekken-num3'` and throws. | native `llama-vocab.cpp:2294-2302, 2422-2424` | **BLOCKED — N2-B02** |
| 8 | Native tensor map / hparams | No `nemochonk` tensor creation/hparams loader exists; artifact tensor families have multiple names absent from `llama-arch.cpp` (`hc_*_mix/read/write`, `hc_moe_read`, `hc_head_read`, `ffn_pre_exp_norm`). `general.file_type=38` is unknown to the native ftype enum but the loader only records/overrides ftype and does not reject on it (source finding; not a demonstrated blocker). | native `llama-arch.cpp` tensor map; `llama-model-loader.cpp:770-800`; fresh tensor inventory | **BLOCKED — N2-B01** (new tensor enums/mappings required) |
| 9 | Context / KV / SSM / indexer state | No architecture support, no hybrid memory filter wiring for `nemochonk`. Existing `llama_memory_hybrid_idx` is wired for other hybrid architectures (e.g. `qwen4exp`), and `llama_hparams` can hold per-layer arrays, but authoritative zero-entry KV semantics and NemoChonk SSM/indexer state layout are absent. forgeCORE `Model::n_head_kv()` exposes layer-0 scalar only; no per-layer state API; `Context::state_size()` is serialization size only. | native `llama-model.cpp:3050-3120` (hybrid memory decisions); forgeCORE `model.rs:1213-1218`, `context.rs:1353+`; N1 provider audit | **BLOCKED — N2-B03** |
| 10 | Graph build / forward compute | Native has no `nemochonk` graph class; model mapping switch would reject it even after enum addition. Existing native primitives (hybrid attention/SSM, DSA indexer, hyper-connection, MoE ffn, MXFP4 kernels) are for other architectures/ layouts and require exact reference semantics and numerical validation. | native `llama-model.cpp:414-437`; `models/*.cpp`; `llama-arch.cpp` tensor map | **BLOCKED — N2-B01** |
| 11 | MoE routing / expert selection | RAMforge `ExpertCatalog`/`moe catalog` resolves 512 experts × 28 layers and byte offsets. Native routing is observable only after top-k; dynamic expert callbacks are post-top-k. Canonical native execution does not require callbacks: native `MUL_MAT_ID` reads routed weights from model storage/mmap. Dynamic streaming requires provider MXFP4 changes and is not first-smoke scope. | RAMforge `expert_cache.rs`, `weight_streaming.rs`, `moe_routing.rs`, `cuda_dynamic_expert.rs:2153-2285`; N1/N0 page-API blocker; native `ggml-cuda.cu:5750-5766`, `mmq-config-ampere.cuh:348-364` | Generic catalog works; callback path **BLOCKED for MXFP4** (N2-B04; N4 scope) |
| 12 | Host staging / device admission / binding | Canonical path uses native backend placement (CPU or native GPU offload). RAMforge `CudaDynamicExpertBridge` exists for callback-scoped GPU experts but rejects MXFP4 before budget/device work (`DType::from_ggml(39)` fails; RAMforge dtype set excludes MXFP4). For N3 CPU-only canonical path, this bridge is intentionally not attached. | `cuda_dynamic_expert.rs:2248-2285`; forgeCORE `dtype.rs:14-67`, `gpu/expert.rs:193-212`; RAMforge `inference_service.rs:4243-4275` | Out of N3 scope; no bridge attached |
| 13 | Inference loop / sampling / cleanup | `InferenceService::generate` tokenizes RAMforge prompt, decodes through `ForgeCoreSession::decode_tokens`, samples, synchronizes, records memory/fault deltas; only reachable after stages 6–10 succeed. Direct CLI forgeCORE path warns when architecture unvalidated and delegates to native; it does not substitute a capability guarantee. No decode reached for NemoChonk. | `inference_service.rs:5969-6290`; CLI `main.rs:10310-11130`; `forgecore.rs:1828-2215` | **Blocked upstream**; cleanup path exists for supported models |

### 3.1 Trace conclusion

The execution path fails **inside provider/native model creation**, not inside RAMforge's MoE catalog, metadata accounting or callback cache. A RAMforge-only fix cannot make the target executable without violating the ownership boundary (no direct llama.cpp/ggml FFI in RAMforge) or implementing a separate full architecture executor in the legacy RAMforge path (not recommended and not authorized). Conversely, once native supports `nemochonk` and its tokenizer, the existing RAMforge forgeCORE adapter/context/generate plumbing is structurally sufficient for a canonical bounded run; the remaining RAMforge work is truthful capability registration/preflight, tokenizer alignment/validation, hybrid KV/state accounting and N3 evidence harness.

---

## 4. Source-level blockers, root causes and ownership

| ID | Blocker / root cause | Source evidence | Impact on first inference | Owner | N3-blocking? |
|---|---|---|---|---|---|
| **N2-B01** | Native `nemochonk` architecture absent: no enum/name mapping, model/hparams/tensor-map class, graph, tensor names for hyper-connection/latent-MoE/attention/SSM/indexer variants, no hybrid memory wiring | native `llama-arch.cpp:36-162` (no name); `llama-model.cpp:455-461` (`unknown model architecture`), `414-437` (mapping default), `2792+` and `3050-3120` (architecture switches); fresh tensor inventory has zero native mappings for `hc_attn_mix/read/write`, `hc_ffn_mix/read/write`, `hc_moe_read`, `hc_head_read`, `ffn_pre_exp_norm` | Model cannot load or execute at all | forgeCORE/native | **Yes — primary** |
| **N2-B02** | Tokenizer pre-type `tekken-num3` unrecognized by native; RAMforge tokenizer ignores Tekken pretokenizer and uses heuristic BPE | native `llama-vocab.cpp:2298-2302` accepts `tekken`; `2422-2424` throws unknown pre-tokenizer; RAMforge `tokenizer.rs:485-492`, `607-696` | Native model load fails at vocab stage; text prompt tokenization would be unreliable | forgeCORE/native (pre-tokenizer); RAMforge (consumer accuracy/parity) | **Yes** |
| **N2-B03** | Hybrid KV/SSM/indexer state layout, per-layer zero/one KV semantics and native cache filters unestablished; no provider state-geometry API | artifact `attention.head_count_kv` 8×1 / 32×0, per-layer SSM/indexer metadata; RAMforge `kv_intel/architecture.rs:94-142` refuses zero entries; forgeCORE `model.rs:1213-1218` layer-0 only; `context.rs:1353+` state_size is serialization; N1 provider audit | Context allocation/state correctness and memory admission unknown; cannot truthfully model KV/state | forgeCORE/native (semantics/cache); RAMforge (accounting) | **Yes — correctness/admission** |
| **N2-B04** | Provider safe MXFP4 representation absent (`DType::from_ggml(39)` rejects, `QuantFormat` lacks MXFP4, `gguf::inspect` rejects, CUDA expert descriptor set excludes MXFP4); native kernels exist but are unvalidated on NemoChonk | forgeCORE `dtype.rs:14-67`, `quant.rs:110-128`, `gguf.rs:569-573`, `gpu/expert.rs:193-212`; RAMforge `cuda_dynamic_expert.rs:2248-2285`; native `ggml-cpu.c:287-292`, `ggml-cuda.cu:5750-5766`, `mmq-config-ampere.cuh:348-364`; N1 provider audit | Not a blocker for canonical native execution if `DType` is only used by safe inspection/callback APIs; **is** a blocker for provider GGUF inspection and any dynamic GPU expert bridge; native compute parity still required | forgeCORE (safe API/callback) + native (architecture compute parity) | Conditional: canonical N3 needs native compute only; callback N4 needs B04 full fix |
| **N2-B05** | Canonical memory feasibility unproven; default CPU repack path is impossible; only file-backed mmap/no-repack tiny-context candidate is plausible; observed available host RAM ~4.7–4.8 GiB < 5.945 GiB active working set | hardware observation; N0/N1 memory arithmetic; forgeCORE `ModelOptions`/RAMforge `forgecore.rs:96-145`, `inference_service.rs:4220-4245`; CLI flags `--no-repack`, `--no-prefetch` (`main.rs:4300-4325`) | Must be measured; if admission cannot be met, typed capacity rejection required; do not force streaming/overcommit | RAMforge admission/evidence; native for actual breakdown | **Yes — gate** |
| **N2-B06** | RAMforge capability/preflight not aligned with provider reality: no `nemochonk` registry entry; static `plan` uses legacy `LlamaConfig` preflight; `InferenceService::load` does not enforce capability registry; CLI forgeCORE path only warns; KV planning explicitly unknown | `support.rs:55-146`; `plan.rs:128-146`; `model.rs:40-55`; `inference_service.rs:4040-4075, 4269-4275`; CLI `main.rs:10310-11130` | Does not cause native failure, but must be updated after N3 evidence to avoid false claims and to make preflight truthful; static plan cannot serve as forgeCORE execution proof | RAMforge | Before claiming support; N3 runbook must account for it |
| **N2-B07** | Expert-granular page API / early-prefetch gap: native page API is whole-tensor; routing visible only post-top-k; dynamic CUDA bridge is callback-scoped and MXFP4-rejected | N1/N0 provider audit; RAMforge `expert_cache.rs`, `cuda_dynamic_expert.rs` | Blocks expert-granular out-of-core/async designs, **not** canonical mmap first smoke; deferred to N4 | forgeCORE/native + RAMforge (later) | No for canonical N3; yes for N4 |
| **N2-B08** | `general.file_type=38` is outside pinned native `ggml_ftype` enum; native loader records it without rejecting in source inspection | native `llama-model-loader.cpp:770-800` | Observed non-blocker at source level; re-verify on load | forgeCORE/native | No (monitor) |
| **N2-B09** | Async pipeline Stage 0/provider adoption/contract gates remain incomplete; no overlap implementation | existing async design docs/reconciliation; Hub state | Out of scope for first bounded inference; no async/overlap claim | forgeCORE + RAMforge (separate workstream) | No (explicitly excluded) |

**Root-cause summary:** N2-B01 + N2-B02 are hard native blockers; N2-B03 is a hard correctness/admission blocker for any real context; N2-B05 is a hard measured-memory gate; N2-B04/B07 are provider gaps for provider inspection/dynamic expert paths and later N4; N2-B06 is RAMforge truthfulness/integration work; N2-B08/B09 are observations/non-goals.

---

## 5. Native architecture substrate: reusable pieces and required provider work

### 5.1 Artifact topology and tensor signatures (metadata facts)

- 40 layers, 512 routed experts/top-10 + 1 shared, `expert_gating_func=2` (native sigmoid enum per N0), `expert_weights_norm=true`, `expert_weights_scale=3.1600000858306885`, `moe_latent_size=768`, `hyper_connection.count=3`.
- Four repeated per-layer tensor signatures:

| Group | Layers | Key tensor families / shapes (ggml dimensions) | FFN / state |
|---|---|---|---|
| Dense-FFN + SSM + attention | 0, 1, 38, 39 (4) | `attn_q [3072,3072]`, `attn_k [3072,9216]`, `attn_v [3072,4608]`, `attn_gate [3072,1536]`, `attn_output [1536,3072]`; `ssm_conv1d [4,16896]`, `ssm_alpha [3072,24]`, `ssm_beta [3072,72]`, `ssm_a [24]`, `ssm_dt [24]`, `ssm_norm [1536]`; hyper-connection `hc_attn_*`, `hc_ffn_*`; dense `ffn_up/down [3072,12288]` | dense FFN, SSM, `head_count_kv=0` |
| No-FFN + SSM + attention | 2, 6, 11, 16, 21, 26, 31, 35 (8) | Same attention/SSM/hyper-connection families as dense group; no dense/shared/routed FFN | no FFN, SSM, `head_count_kv=0` |
| MoE + indexer + attention | 3, 7, 12, 17, 22, 27, 32, 36 (8) | `attn_q [3072,4096]`, `attn_k [3072,256]`, `attn_v [3072,256]`, `attn_output [4096,3072]`; indexer `attn_q_b [3072,512]`, `attn_k [3072,128]`, `proj [3072,4]`, `q_norm [3072]`, `k_norm [128]` (weights + biases); hyper-connection; MoE latent/router/norm/shared/routed | MoE, DSA-style indexer, `head_count_kv=1` |
| MoE + SSM + attention | 4, 5, 8, 9, 10, 13, 14, 15, 18, 19, 20, 23, 24, 25, 28, 29, 30, 33, 34, 37 (20) | Same attention/SSM/hyper-connection families as dense/SSM group plus MoE families | MoE, SSM, `head_count_kv=0` |

- MoE family present on all 28 MoE layers: `ffn_gate_inp.weight` F32 `[3072,512]`, `exp_probs_b.bias` F32 `[512]`, `ffn_pre_exp_norm.weight` F32 `[3072]`, `ffn_routed_norm.weight` F32 `[768]`, `ffn_latent_down.weight` Q8_0 `[3072,768]`, `ffn_latent_up.weight` Q8_0 `[768,3072]`, `ffn_up_exps.weight` MXFP4 `[768,4096,512,1]`, `ffn_down_exps.weight` MXFP4 `[4096,768,512,1]`, `ffn_up_shexp.weight` Q8_0 `[3072,4096]`, `ffn_down_shexp.weight` Q8_0 `[4096,3072]`. Note **no `ffn_gate_exps.weight`** in the artifact: routed experts are a two-matrix (up/down) MLP through the 768 latent, unlike native `build_moe_ffn`'s common gate/up/down-expert shapes.
- Global tensors: `token_embd.weight` Q8_0 `[3072,262144]` (855,638,016 B), `output.weight` Q8_0 same, `output_norm.weight` F32 `[3072]`, `hc_head_read.weight` F32 `[3]`.
- Hyper-connection tensors use `hc_attn_mix [3,3]`, `hc_attn_read [3]`, `hc_attn_write [3]`, `hc_ffn_mix/read/write`, `hc_moe_read [3]`, `hc_head_read [3]` — **none** of these names exist in pinned native `llama-arch.cpp`; existing `hc_attn_fn/base/scale/norm/down/up/inject` and `hc_ffn_*` belong to different architectures and must not be treated as equivalent.
- Tokenizer metadata: GPT-2/tekken-num3, 262,144 tokens, 532,391 merges, 10,060-character chat template, BOS=1/EOS=2/UNK=0/PAD=11, `add_bos_token=true`, `add_eos_token=false`.

### 5.2 Reusable native mechanisms (source findings, not validation)

| Mechanism | Pinned native source | Reuse assessment |
|---|---|---|
| Hybrid attention + recurrent memory / per-layer filters | `llama-model.cpp:3050-3120`; hybrid memory classes; `llama-hparams.h` per-layer arrays | Reusable framework; needs NemoChonk layer masks/filter wiring and authoritative state layout. `llama_memory_hybrid_idx` is currently wired only for specific architectures (`qwen4exp` needs_mem_idx) with custom filters; not automatic for `nemochonk`. |
| DSA/lightning indexer | `glm-dsa.cpp`, `deepseek4.cpp`, `qwen4exp.cpp` indexer code and graph inputs | Reusable pattern for indexer keys/weights/top-k; NemoChonk has a distinct `indexer.proj [3072,4]`, `attn_q_b [3072,512]`, `attn_k [3072,128]`, `q_norm [3072]`, `k_norm [128]` including biases, and `top_k=2048`; exact q/k norm/rotation/scoring and cache semantics must come from reference. |
| Hyper-connection | `deepseek4.cpp` `hc_*_fn/base/scale` low-rank mix; `qwen4exp.cpp` `hc_*_norm/down/up/inject` | Only conceptual reuse; NemoChonk's `hc_*_mix/read/write` and `hc_moe_read` are a different tensor set/math. Requires reference implementation/new graph nodes or simple ops. |
| SSM / Mamba-like op | native Mamba2/Mamba/hybrid models; `ggml-cpu`/SSM ops | Shapes differ (`ssm_beta` [3072,72], `ssm_conv1d [4,16896]`, no standard `ssm_d`/`ssm_in` names); exact recurrence/conv layout and state bytes unestablished. |
| MoE FFN / router | `build_moe_ffn`, gating func enum, router bias/scale/norm support in existing MoE architectures | Generic router/top-k/scale/norm/MUL_MAT_ID mechanisms likely reusable; NemoChonk's latent down/up, `ffn_pre_exp_norm`, `ffn_routed_norm`, two-matrix expert layout, `hc_moe_read`, and shared expert path are not a stock graph. Must be verified against reference, including `expert_weights_scale=3.16`, sigmoid gating, bias space `score`, and normalization semantics. |
| MXFP4 CPU/CUDA kernels | `ggml-cpu.c:287-292` type traits; `ggml-cuda.cu:5750-5766` supports `MUL_MAT`/`MUL_MAT_ID` for MXFP4; `mmq-config-ampere.cuh:348-364`; `dequantize.cuh:439-451` | Kernel-level support exists and 17-byte layout is known. **Not validated** for NemoChonk graph/expert shape, CPU/CUDA parity, or callback external slices. CUDA support is architecture/compiler dependent; only source presence is claimed. |
| Tokenizer / chat template | native `llama-vocab.cpp` GPT-2 BPE and `tekken` pre-type; `llama-chat.cpp` template handling | `tekken-num3` is unrecognized; exact regex/tokenization must be added/validated. Chat template is not required for explicit-token or plain-text N3 smoke and can be deferred. |

### 5.3 Required provider/native work (design requirements, not authorization)

**Minimum for canonical N3 (CPU first):**

1. **Architecture loader and tensor map** (native): add `LLM_ARCH_NEMOCHONK` enum/name mapping; model class and hparams loader parsing all NemoChonk keys (including per-layer arrays `head_count_kv`, `feed_forward_length`, `expert_feed_forward_length`; explicit K/V lengths; `moe_latent_size`, `hyper_connection.count`, SSM/indexer keys, expert gating/scale/norm, `router_bias_space`); tensor enum/name mappings for all existing artifact families (especially new `hc_*_mix/read/write`, `hc_moe_read`, `hc_head_read`, `ffn_pre_exp_norm`); exact shape/type validation fail-closed.
2. **Hybrid layer semantics and memory**: implement the four layer masks and hybrid attention/indexer/SSM state allocation; define semantics of `head_count_kv=0` on SSM layers vs `1` on indexer layers; `llama_memory_hybrid_idx` or equivalent; KV/SSM/indexer cache sizing and sequence state; confirm no unsupported paged-KV/quantized-KV claim.
3. **Graph/forward math**: implement the exact reference forward pass for attention variants (indexer layers vs SSM layers), SSM op, indexer, hyper-connection read/write/mix (including `hc_moe_read`/`hc_head_read`), MoE latent down/up + norms + shared expert + routed experts (up/down MXFP4) + router/gating/scale, dense FFN, output projection. Reuse native ops where identical; add new ops only where required. Provide reference-parity tests on small synthetic NemoChonk-shaped fixtures before claiming correctness.
4. **MXFP4 routed compute on the new graph**: verify native CPU (and later CUDA) `MUL_MAT_ID`/MMQ/vec-dot paths with NemoChonk's shapes `[768,4096,512]`/`[4096,768,512]` and `.weight` layout, exact 17-byte geometry, per-expert slicing, and finite/golden outputs. No callback bridge required for canonical path.
5. **Tokenizer `tekken-num3`**: recognize the metadata pre-type and implement/validate the corresponding GPT-2/Tekken pretokenizer behavior; encode/decode round-trip and special token handling; parity on a bounded ASCII/special prompt with the reference tokenizer. Full 10k-char chat-template execution is not a minimum N3 gate.
6. **Validation evidence:** native/provider unit tests for load, hparams, tensor mapping, hybrid cache boundaries, synthetic forward parity and cleanup; a verified native manifest (patches/changed files/checksums) for any provider revision candidate. Provider must publish exact scope and non-claims.

**Provider API work (scoped separately):**

- **Recommended before/with N3 preflight:** minimal factual per-layer/hybrid state geometry or a documented native state-layout contract (or expose actual context memory breakdown after open) so RAMforge can replace unknown KV/state accounting with truthful estimates. At minimum, document zero-entry semantics and what `Context::state_size` excludes.
- **Required for provider `gguf::inspect` and future dynamic expert callbacks, not for canonical N3:** add safe `DType::MXFP4`/`QuantFormat::MXFP4` with exact `(32 values, 17 bytes)` geometry; update GGUF inspector to accept it; add MXFP4 to provider `supported_expert_dtype` + descriptor validation once native callback compute is validated; optionally fix `QuantFormat::from_dtype` Q5_0 omission (hygiene, unrelated to target).
- **Not required for N3:** expert-granular prefetch/eviction page API redesign, async overlap contract adoption, paged KV support for hybrid architecture, chat-template execution, performance tuning.

**Pin/adoption (separate decision):** any provider/native change must produce a verified forgeCORE revision and native manifest. RAMforge must not local-patch or carry a path override; adoption requires updating workspace `rev`, `EXPECTED_FORGECORE_REV` test, `Cargo.lock`, native verification, dependency docs and authorizing full tests. Public forgeCORE `main` already differs from the pin's native patch count (14/29 vs 13/29); this is not adopted or assumed for N2.

---

## 6. Ownership matrix

| Work item | Owner | N2 status | Notes |
|---|---|---|---|
| Execution-path analysis, gap/blocker register, memory feasibility, design, validation plan | **RAMforge** | Complete (this report) | No runtime/code change in N2 |
| Generic metadata/MXFP4 accounting/expert catalog/KV refusal/capability stages | **RAMforge** | N1 complete | Reuse; do not mistake for execution support |
| `nemochonk` native loader/hparams/tensor map/graph/kernels | **forgeCORE/native** | Not implemented / not authorized | Primary blocker N2-B01; reference math required |
| `tekken-num3` native pretokenizer and tokenizer parity | **forgeCORE/native** (native); RAMforge consumer parity | Not implemented / not authorized | N2-B02; RAMforge tokenizer alignment is follow-up |
| Hybrid KV/SSM/indexer state layout, filters, admission facts | **forgeCORE/native** | Not established | N2-B03; provider owns authoritative state semantics |
| Safe `DType`/`QuantFormat` MXFP4 + provider GGUF inspect + CUDA callback dtype | **forgeCORE** | Not implemented; callback/N4 scope | N2-B04; canonical N3 does not require callback API |
| Dynamic expert streaming, page API, async overlap | **forgeCORE/native + RAMforge later** | Not authorized; deferred | N4/Stage 0 gates; not N3 |
| Capability registration/preflight, tokenizer alignment, admission gate, N3 harness/report | **RAMforge** | Design complete; implementation not authorized | After N2-I/N2-P; keep implemented/validated truthful |
| Pin/native manifest adoption | **RAMforge + forgeCORE coordination** | Not authorized | Separate explicit decision after provider change |
| Hub tracking, handoff, final state/journal | **Shared** | N2 tracking active; handoff OPEN | RAMforge issue #20/#21, Project #6 |

**Boundary rules retained:** RAMforge does not link `forge-sys` or call llama.cpp/ggml FFI; forgeCORE owns safe FFI/model/context/backend/expert lifetimes; RAMforge owns metadata interpretation, accounting, scheduling/admission, cache/eviction policy and lifecycle; shared Hub tracks dependencies but does not authorize implementations.

---

## 7. Memory feasibility on the target host

### 7.1 Observed hardware and footprint

| Resource | Observation | Implication |
|---|---|---|
| CPU | 6 cores / 12 logical threads | CPU-only first smoke uses physical-core thread guidance; no benchmark performed |
| Host RAM | 16,525,172,736 B (15.39 GiB) total; available 5,043,027,968 B (~4.70 GiB) at N2 readback; 5.20 GiB session start; 7.35 GiB in N0 | Dynamic and currently tight; 5.945 GiB active-weight working set exceeds currently available anonymous capacity if fully resident |
| Swap | 16,524,505,088 B total; 13,046,353,920 B used (~12.15 GiB); 3.48 GiB free | Already heavily used; cannot be treated as reliable headroom |
| GPU | RTX 3050 Laptop, 4,096 MiB total, 3,625 MiB free at session start | Full model impossible; canonical partial offload later, not needed for first CPU smoke |
| Artifact | 53,382,844,864 B (49.72 GiB) on disk; 53,363,567,164 B tensor payload; 19,277,700 B header/metadata/padding | File-backed mapping required; resident full load/repack impossible |

### 7.2 Corrected working-set arithmetic (metadata-derived)

| Component | Bytes | GiB | Note |
|---|---:|---:|---|
| Fixed/non-routed including shared experts | 5,447,838,268 | 5.074 | Global 1,711,288,332 + per-layer non-routed 2,987,866,672 + shared 748,683,264 |
| Routed expert total (all 28 × 512 experts) | 47,915,728,896 | 44.625 | 56 MXFP4 tensors; 3,342,336 B/expert; 1,711,276,032 B per MoE layer |
| Routed active at top-10/512 across 28 MoE layers | 935,854,080 | 0.872 | 10/512 × routed total; **arithmetic model, not routing-locality proof** |
| **Corrected active-weight arithmetic** | **6,383,692,348** | **5.945** | Fixed + shared + active routed; excludes KV/state/compute/runtime/page-cache overhead |
| Per-layer fixed working set (includes shared) | 62.7–139.2 MiB | — | No-FFN 62.73 MiB; indexer MoE 65.48 MiB; SSM MoE 99.04 MiB; dense 139.24 MiB |
| Active routed per MoE layer (top-10 experts) | 33,423,360 | 0.031 | 10 × 3,342,336 B; per-token unique across layers up to 893 MiB |

**Key interpretation:** The 5.945 GiB active working set is the total distinct data touched across a token, **not** necessarily simultaneous resident memory when weights are file-backed and accessed layer-by-layer. The 44.625 GiB routed tensor pool is mostly cold; only selected experts are read per token. Conversely, all fixed weights and shared experts are touched each token, and the output projection alone is 855,638,016 B (0.797 GiB) per logits pass. A naive full-resident or CPU-repack path (repack overhead ~26.68 GB in RAMforge's legacy estimate) is decisively infeasible.

### 7.3 Hybrid KV / SSM / indexer state (analytical, explicit assumptions)

N1 refuses zero-entry KV accounting. The following **derived scenarios** are for feasibility sizing only; they are not native allocation claims and must be replaced by provider/native semantics before any support claim.

| Scenario | Assumption | Derived bytes | Implications |
|---|---|---:|---|
| Attention KV from per-layer array | 8 layers × 1 KV head × (key 256 + value 256) × 2 B (F16); zeros mean no ordinary KV for those layers; native 256-token padding not yet applied | 8,192 B/token; 2 MiB at ctx 256 per sequence; 4 MiB at 512; 16 MiB at 2048; 8 GiB at declared max 1,048,576 | Much smaller than N0's 687,194,767,360 B (640 GiB) scalar-16-head fallback. N0 figure is obsolete as a KV estimate; zero semantics remain unknown. |
| Attention KV at F32 | Same, 4 B | 4 MiB at ctx 256; 16 GiB at max context per sequence | Shows dtype matters at large context, not at tiny context. |
| Indexer key cache | 8 indexer layers × 1 key head × 128 × 2 B (F16) | 0.5 MiB at ctx 256 (1 MiB F32) | Layout/head count unconfirmed; DSA indexer cache may use different dtype/layout. |
| SSM recurrent state | Illustrative Mamba2-like: 32 layers × state `1536 × 128` × 4 B = 24 MiB, plus conv `32 × 4 × 16896 × 4 B` = 8.25 MiB | ~32.25 MiB per sequence | **Assumption only**; NemoChonk SSM tensor shapes differ and native reference layout is unknown. Even a several-fold factor remains small at one sequence. |
| Context compute/runtime/tokenizer | RAMforge N0 generic estimate: 256 MiB compute + 512 MiB runtime; tokenizer hash maps/strings unmeasured; native actual buffers unknown | ~0.75 GiB+ unknown | Must be measured via native `memory_breakdown`, process PSS/RSS and available-memory observations. |

**Net N3 tiny-context hypothesis:** at context 64–256 with one sequence, KV/indexer/SSM analytical state is on the order of a few MiB to tens of MiB (dominated by SSM/context compute uncertainty), not hundreds of GiB. The feasibility risk is not tiny-context KV size; it is native compute/runtime/tokenizer allocations plus file-backed page pressure from the 5.945 GiB active-weight touch set against ~4.7–4.8 GiB available host RAM.

### 7.4 Load-mode feasibility

| Mode | Memory behavior | Assessment |
|---|---|---|
| Full resident weights | 49.72 GiB + state; exceeds host/VRAM by >3× / >12× | **Impossible** |
| Legacy CPU repack (`use_extra_bufts=true`) | Attempts anonymous CPU repack buffers; RAMforge legacy estimate alone has ~26.68 GB repack overhead | **Reject** for target; N3 must pass `--no-repack` / plan `weight_repacking=false` |
| File-backed mmap + no repack + no prefetch, CPU-only | Weights are mapped file-backed; OS can reclaim cold pages; native allocates context/KV/state/compute and tokenizer; no 50 GiB anonymous weight buffer | **Only plausible canonical first-smoke path**; must be measured; default plans may use `mmap` and balanced/background profile disables repacking; recommendation is explicit `mmap-no-prefetch`, `use_extra_bufts=false` for N3. |
| File-backed mmap + partial native GPU offload | Moves selected layers/tensors to 4 GiB VRAM; routed MoE layer full tensor pool is 1.59 GiB/layer, plus compute/KV; no callback streaming in canonical path | Deferred to N3.1; not required for CPU baseline; cannot fit full model |
| Dynamic CUDA external experts via RAMforge bridge | Requires GPU-offloaded layers, provider safe `DType::MXFP4`, descriptor validation, callback/upload/cleanup validation; RAMforge currently rejects MXFP4; whole-tensor page API limits prefetch | **Not N3**; N4 separate authorization; does not shorten first smoke |

### 7.5 Memory admission policy for N3 (proposed)

Before claiming a run can execute, N3 must implement and record a fail-closed admission check using observed, dynamic values (not the fixed file-size rule alone):

1. Host available memory (e.g., `/proc/meminfo`/machine profile), current swap usage and GPU free memory read at admission; abort with typed capacity rejection if host available is below the measured/estimated anonymous requirement plus safety headroom (recommended initial guard: do not attempt below **2 GiB available host memory** until real measurements establish a tighter floor; this is a conservative policy choice, not a fit claim).
2. Use CPU-only canonical load (`device=cpu`, `gpu_layers=0`, `use_extra_bufts=false`, `mmap-no-prefetch`); do not attach dynamic expert/CUDA callbacks, paged KV, prefix/KV snapshot cache, speculative decoding, staging pipeline or async streaming.
3. After model load and after tiny context open, record native `Model::memory_breakdown()` / `Context::memory_breakdown()` (backend buffer types, model/context/compute bytes), `state_size()` as serialization-only, process RSS/PSS/anonymous/file/swap and major/minor faults. Abort before first decode if observed anonymous allocation + headroom exceeds available host memory or if native reports allocation failure.
4. During the bounded run, record peak RSS/PSS, available memory minimum and page-fault deltas; verify no OOM kill and no reliance on swap growth; after cleanup verify context/model drop and no leaked resources.
5. If admission fails, report **typed capacity rejection** and route to N4/memory strategy; do not force execution, disable safety checks, or claim model support.

**Explicit unknowns:** actual native loader/context/backend allocations; actual tokenizer memory; actual hybrid KV/SSM/indexer allocation and padding; actual compute buffer size at tiny batch/ubatch; actual mmap page working set and reclaim behavior on this host; whether native loader locks/map-faults any large ranges despite `MmapNoPrefetch`; whether the target filesystem/page cache and free RAM fluctuate enough to change admission.

---

## 8. Approaches considered and recommendation

| Option | Description | Assessment |
|---|---|---|
| **A. Provider/native `nemochonk` implementation + canonical CPU mmap first smoke (recommended)** | Implement architecture/tokenizer/hybrid state in provider/native; verify/adopt pin; run RAMforge N3 CPU-only tiny-context bounded inference with explicit token IDs/logits and measured admission. | **Recommended shortest sound path.** Respects ownership, avoids unvalidated callback/streaming complexity, directly tests model/tokenizer/state correctness and memory feasibility. |
| B. Provider/native implementation + canonical partial GPU offload first | Same as A but offload a few layers/output to RTX 3050. | Useful after CPU baseline (N3.1) for memory/speed verification and MXFP4 CUDA parity; adds VRAM placement/kernel/driver variables before baseline correctness. Not first. |
| C. Provider/native implementation + RAMforge MXFP4 dynamic CUDA expert streaming | Add safe MXFP4 provider dtype/callback support and use existing `CudaDynamicExpertBridge` to stream routed experts. | Solves out-of-core/VRAM capacity and performance later, but substantially larger provider + RAMforge surface, requires callback/lifetime/hardware validation and possible expert-granular contract work. Deferred to **N4**; not needed to prove first inference. |
| D. Implement NemoChonk in RAMforge legacy executor | Add architecture to RAMforge's own managed executor without native dependency. | **Reject.** Violates RAMforge/native boundary, would require substantial new kernels/hybrid state/MoE architecture, no existing legacy MoE/hybrid support, unvalidated and unauthorised. |
| E. Convert/repack/requantize artifact to a supported architecture/format | Rewrite GGUF or model weights. | **Reject for N2/N3.** Not authorized, changes model identity/semantics, directory label `UD-Q4_K_XL` does not reflect actual mix; still ~50 GiB and no native architecture support; conversion is not validation. |
| F. Rely on newer upstream pin without verification | Jump to a newer forgeCORE/native revision hoping `nemochonk` is supported. | Only viable if upstream actually implements/validates it; N2 observed no such support at the checked pin/public state. Needs explicit provider check, manifest and adoption; do not assume. |

**Decision:** proceed only with **A** after separate authorizations; use **B** as an optional follow-up; keep **C** in N4/async workstream; reject D/E; gate F on provider evidence. No implementation is authorized by this report.

---

## 9. Recommended first bounded inference milestone (N3)

### 9.1 Name and gates

**Proposed milestone:** `N3-NEMOCHONK-FIRST-BOUNDED-INFERENCE` (RAMforge integration; requires N2-I provider/native implementation, N2-P verified pin/native adoption, and separate authorization).

**Entry preconditions (all mandatory):**

1. N2-I provider/native changes implemented, reviewed and validated for `nemochonk` loader/graph/hybrid state/tokenizer/MXFP4 compute, with a verified native manifest and explicit scope/non-claims.
2. N2-P explicit RAMforge pin/native adoption decision completed: full 40-char forgeCORE revision, native patch series verification, dependency contract test/lockfile/docs updates; no local override.
3. RAMforge capability/KV/tokenizer/preflight updates are truthful: either `nemochonk` remains unregistered/not-validated (if using an explicitly gated evidence harness) or is registered with `forgecore_run=Supported` only when evidence exists; static legacy preflight remains not applicable/fail-closed. Tokenizer parity for chosen prompt or explicit-token harness defined.
4. Measured admission policy in §7.5 implemented and fail-closed; target artifact available read-only; no model edits.
5. No GPU/async/paged-KV/prefix-cache/speculative/staging-callback flags attached for the first run.

### 9.2 Bounded scope (proposed)

- **Canonical provider/native path**, CPU-only first (`device=cpu`, `gpu_layers=0`, `use_extra_bufts=false`, `mmap-no-prefetch`), tiny context (e.g., 64 tokens; batch/ubatch fitted to a 1–2 token prompt), physical-core thread count from runtime plan.
- **Test levels:**
  - Low-level adapter/N3 harness: open model and context, decode explicit token IDs (e.g., BOS + a plain token such as token `[1, 2]` only if IDs are validated as legal prompt tokens for this model; use a documented plain token from vocab/golden, not an assumed tokenizer string), read finite logits.
  - Optional CLI/service text prompt only after tokenizer parity (RAMforge vs native) on a bounded ASCII prompt.
- **Max output:** produce logits/first greedy token and at most 1–2 generated tokens; repeat in a fresh process/context for determinism. No long generation.
- **Explicit non-goals:** GPU offload/callback, expert streaming, async overlap, paged KV, quantized KV, prefix/KV snapshot reuse, speculative decoding, chat-template validation, performance/throughput claims, 177B target, quality benchmark.

### 9.3 Validation scenarios and success criteria

| ID | Scenario | Procedure / evidence | Success criterion |
|---|---|---|---|
| **N3-V1** | Native architecture/load | Provider/native test and RAMforge `ForgeCoreModel::load` metadata readback on artifact; record native revision/manifest | Load succeeds with CPU placement; readback reports 40 layers, architecture/embedding/vocab consistent with metadata; no unknown arch/tensor/dtype errors; `tensor_storage`/`memory_breakdown` captured |
| **N3-V2** | Native verified manifest | Verify native pin/patch series/checksums and dependency contract | Manifest verification passes; forgeCORE rev matches expected full SHA; no path override/local patch |
| **N3-V3** | Tokenizer pre-type | Provider/native tokenizer load and encode/decode round-trip on bounded ASCII/special inputs; compare RAMforge consumer tokenization for chosen prompt | Native loads `tekken-num3`; round-trip reproduces input; RAMforge/native IDs match on chosen prompt, or N3 uses explicit IDs and marks text tokenizer parity as deferred/open |
| **N3-V4** | Hybrid state/context | Open tiny context with CPU, no callbacks; record native context `memory_breakdown`, `state_size` (serialization only), process RSS/PSS/anon/faults | Context opens; KV/SSM/indexer allocation observed/finite; no allocation failure; admission policy passes with recorded numbers; state semantics documented from provider |
| **N3-V5** | First forward/logits | Decode explicit 1–2 token prompt; collect full logits | Logits length = 262,144; all finite (no NaN/Inf); argmax token ID in vocab; logits checksum/top-k recorded; no native callback/device error; no OOM; no quality/throughput claim is derived from this smoke |
| **N3-V6** | Determinism | Fresh process/context repeated with same token IDs and deterministic decoding; compare logits/top-k/argmax | Argmax identical; max-abs logit diff within provider-declared tolerance (target 0.0 on identical CPU path; if non-zero, provider explains and tolerance is predeclared); repeatable token sequence |
| **N3-V7** | Generated token step (bounded) | Feed greedy first token back for one next decode; read finite logits/token; optionally compare with `ForgeCoreSession` low-level path | Decode succeeds at position 1; finite logits; second token deterministic across repeats; no KV/state bounds error |
| **N3-V8** | Memory/cleanup | Monitor peak RSS/PSS/anon/file, available host memory minimum, swap delta, major/minor faults; drop session/model and read back budgets/native resources | Run completes without OOM; peak anonymous + headroom within admission; no unexpected swap growth/leak; context/model drop releases resources (native resources/budgets zero where observable); artifact unchanged; typed capacity rejection if admission not met |
| **N3-V9** | GPU extension (later, not N3 gate) | After CPU baseline, canonical partial native offload or callback path; compare logits/tokens against CPU baseline | Exact/tolerance parity; placement readback; zero external/native copied bytes for callback scope; memory/cleanup evidence; separate authorization required |
| **N3-V10** | Negative/admission cases | Attempt with insufficient host budget or invalid/unvalidated config | Fail closed with typed capacity/unsupported error before decode or at native load; no forced run, no silent CPU/GPU fallback, no partial support claim |

**Overall N3 success:** V1–V8 pass on the target artifact with recorded commands/logs/JSON (sanitized, no private absolute paths); then and only then may capability evidence be promoted (and any hardware/manual validation terminology used only if actually executed and recorded). If V4/V8 fail admission, N3 is **not failed by forced execution**: record the typed capacity rejection and route to N4/memory work; NemoChonk remains non-executable until evidence exists.

**Manual validation:** remains **NOT TESTED** in N2. N3, when separately authorized and executed, would record manual/hardware validation explicitly.

---

## 10. Provider/native coordination handoff and decisions

**Handoff issued:** RAMforge issue #21 `[Coordination → forgeCORE] N2 NemoChonk execution gap analysis & implementation design — provider/native requirements and questions` (Project #6 item `PVTI_lAHOBCifs84BwXpczhTRVXk`, Cross-repository/Shared/MoE/Architecture/High, N2 milestone, OPEN pending response). **No forgeCORE change, pin change, native patch or implementation is requested or authorized by the handoff.**

**Counterpart coordination observed:** forgeCORE independently established its N2 native/provider investigation issue #9 (`https://github.com/NeonMC23/forgeCORE/issues/9`, Project #6 item `PVTI_lAHOBCifs84BwXpczhTRSYA`, active/open at N2 close; investigation/design only, no source/API/ABI/native/pin changes authorized or made). Its planned deliverable is a forgeCORE-only execution-path/MXFP4/expert/streaming/lifecycle design report; no factual response or design report from that counterpart was available when this RAMforge N2 report was finalized. Handoff #21 is linked to the counterpart investigation; N2 design does not block on its response, but N2-I/N2-P/N3 do.

**Concrete provider questions / requested factual input:**

1. **Q1 Upstream check:** Does any newer upstream llama.cpp/ggml revision already implement `nemochonk` and `tekken-num3`? If yes: candidate SHA(s), patch/native manifest, validation evidence and known limitations. If no: confirm provider-owned implementation at the pin is required.
2. **Q2 Architecture semantics:** Authoritative reference for NemoChonk's four layer signatures, attention variants, SSM variant, indexer, hyper-connection (`hc_*_mix/read/write`, `hc_moe_read`, `hc_head_read`), MoE latent/router/norm/shared/routed/gating/scale, and `general.file_type=38` handling; identify reusable native primitives vs new tensor enums/graphs/ops.
3. **Q3 Hybrid state/KV:** Authoritative meaning of per-layer `head_count_kv=0/1`, ordinary attention KV layout, indexer cache layout, SSM state layout/bytes, required hybrid memory filters and native state/memory facts for admission; can provider expose per-layer/hybrid state facts or actual context breakdown? Confirm `state_size` remains serialization-only.
4. **Q4 MXFP4 safe API:** For canonical N3 (no RAMforge callback), confirm whether `DType`/`QuantFormat` changes are needed at all; for provider `gguf::inspect` and future GPU/expert streaming, define safe MXFP4 geometry `(32,17)`, descriptor validation and callback scope. Confirm native CPU/CUDA MXFP4 compute validation requirements and no reliance on kernel presence.
5. **Q5 Tokenizer:** `tekken-num3` pretokenizer semantics/regex and special handling; whether chat-template support is deferred/out of N3; tokenizer parity expectations between native and RAMforge consumer.
6. **Q6 Pin/manifest:** Exact full SHA, native patch series/changed-file manifest and verification procedure for any provider change, for separate RAMforge adoption decision.

**Provider decisions needed before implementation authorization:**
- Accept/reject provider-native `nemochonk` implementation scope and ownership.
- Confirm upstream-first vs provider-fork patch approach and native manifest.
- Confirm canonical N3 scope (CPU-only mmap, no callbacks) vs any required provider API additions.
- Decide whether to include provider MXFP4 safe dtype/GGUF-inspect/callback work now or defer to N4.
- Provide validation/non-claims evidence; provider response does not itself authorize RAMforge pin adoption.

**Handoff status:** OPEN pending forgeCORE acknowledgment/factual answers; N2 design does not block on provider response, but N3 implementation/adoption does.

---

## 11. Inspections and validation actually performed in N2

| Check/inspection | Result |
|---|---|
| RAMforge Git status/log/remote at start | `main` clean at `8d80a9b6a3af6d238c94def4b0ddb06ed221a345`; local/origin/public match; no uncommitted changes at start |
| forgeCORE public state readback | `main` `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`; N1 audit issue #8 closed/Done; no N2 provider changes |
| Native source scan at verified pinned tree | Confirmed zero `nemochonk` references; `tekken-num3` unrecognized; MXFP4 CPU/CUDA kernels and hybrid/MoE/indexer/hyper-connection primitives present for other architectures; new tensor names absent from native arch tensor map |
| forgeCORE pinned source inspection | Confirmed `DType`/`QuantFormat`/GGUF inspect lack MXFP4; CUDA expert dtype set excludes MXFP4; layer-0 scalar metadata getters/no per-layer hybrid state API; `state_size` serialization-only |
| RAMforge source inspection | Traced discover -> metadata/MoE catalog -> tokenizer -> plan/capability -> `ForgeCoreModel` load -> context -> graph/execute -> generate/cleanup; confirmed capability/preflight gaps and dynamic CUDA bridge dtype set |
| Fresh metadata-only CLI smoke (no model load) | `inspect --json --max-tensors 2000`: rc 0, 1,048 tensors, 53,363,567,164 tensor bytes, capability assessment NemoChonk unregistered/unimplemented/unvalidated/non-executable; `moe catalog --json`: rc 0, 28 layers/14,336 experts/47,915,728,896 routed bytes/3,342,336 B per expert; `kv inspect --json`: rc 0 supported=false with 32 zero entries and SSM/indexer unknowns; `plan --ram 8G --context 256 --json`: rc 0 execution preflight unavailable/kv unknown; `memory estimate --context 256 --gpu-layers 0 --json`: rc 0 weights 53,363,567,164 / KV 0 explicit unknown / confidence 3000 bps |
| Hardware readback | `nproc` 12; `free -b` observed host/swap; `nvidia-smi` RTX 3050 4,096 MiB / 3,625 MiB free; no benchmark |
| Model load / context open / tokenizer execution / decode / inference | **Not performed** (prohibited by N2 scope and would fail at native architecture gate) |
| Workspace test rerun | Not performed for N2; N1 baseline 1,291 passed / 0 failed / 138 ignored remains the last reported code test state; N2 is docs/coordination only |
| Docs-only `git diff --check` | Run before committing; clean for N2 documentation changes |

**Evidence limitations:** no native provider test, no actual memory measurement, no tokenizer parity, no architecture mathematical validation, no GPU/CUDA execution evidence for MXFP4, no provider response yet. All N3 validation criteria remain proposed.

---

## 12. Git, branch, remote and Hub state

- **Branch:** `main`; no new branch created; no destructive Git operations.
- **Starting HEAD:** `8d80a9b6a3af6d238c94def4b0ddb06ed221a345` (N1 final docs). **N2 changes:** documentation only (`docs/research/N2_EXECUTION_GAP_ANALYSIS_AND_DESIGN_2026-12-20/README.md`, `docs/README.md`, `docs/roadmap/DEVELOPMENT_ROADMAP.md`); no source/runtime/API/test/pin/native changes. N2 documentation commit and final pushed HEAD are recorded in RAMforge issue #20 and the Project #6 README snapshot at mission completion.
- **Dependency state:** RAMforge pin `55166f98327187c45be245c7b734e90555ab2192` unchanged; native 13 patches/29 files at upstream `7fe450e19305b828c199d602c23a8337aaa1f03b`; no native rebuild/patch; public forgeCORE `0f254cb6...` (14/29 native series) not adopted.
- **Coordination structure:**
  - N2 RAMforge tracking issue #20 (`https://github.com/NeonMC23/RAMforge/issues/20`, Project item `PVTI_lAHOBCifs84BwXpczhTRQjo`).
  - N2 shared campaign parent Project #6 item `PVTI_lAHOBCifs84BwXpczhTRQkQ`.
  - Provider/native coordination handoff issue #21 (`https://github.com/NeonMC23/RAMforge/issues/21`, Project item `PVTI_lAHOBCifs84BwXpczhTRVXk`, OPEN pending response); counterpart forgeCORE N2 investigation issue #9 (`https://github.com/NeonMC23/forgeCORE/issues/9`, Project item `PVTI_lAHOBCifs84BwXpczhTRSYA`, active/open at N2 finalization).
  - Hub Project #6 README updated with N2 design-complete entry, repository/roadmap/journal state and open handoff.
- **State separation:** N2 design complete = docs/coordination only; provider/native implementation and pin adoption remain not authorized; NemoChonk remains unregistered/unimplemented/unvalidated/non-executable; N3 first bounded inference remains not started/blocked; async pipeline/overlap/production remain NO-GO; historical 177B target retained as subsequent.

---

## 13. Traceability appendix — key source references

| Area | Reference |
|---|---|
| Native architecture lookup/rejection | `src/llama-arch.cpp` `LLM_ARCH_NAMES` (no `nemochonk`); `src/llama-model.cpp:455-461` unknown architecture; `:414-437` architecture mapping default; `:2792+`/`:3050-3120` architecture/hybrid-memory switches |
| Native tokenizer pre-type | `src/llama-vocab.cpp:2298-2302` (`tekken` only), `:2422-2424` unknown pre-tokenizer throw; `:405-424` Tekken regex |
| Native tensor map gaps | `src/llama-arch.cpp` tensor names (`hc_*` DeepSeek-style names only; `ffn_latent_down/up` exists; no `hc_attn_mix/read/write`, `hc_ffn_mix/read/write`, `hc_moe_read`, `hc_head_read`, `ffn_pre_exp_norm`) |
| Native MXFP4 kernels | `ggml/src/ggml-cpu/ggml-cpu.c:287-292`; `ggml/src/ggml-cuda/ggml-cuda.cu:5750-5766`; `ggml/src/ggml-cuda/mmq-config-ampere.cuh:348-364`; `ggml/src/ggml-cuda/dequantize.cuh:439-451`; type `GGML_TYPE_MXFP4=39` / 17-byte block per N1 audit |
| forgeCORE safe dtype/inspect gaps | `crates/forge-core/src/dtype.rs:14-67`; `quant.rs:110-128`; `gguf.rs:569-573`; `gpu/expert.rs:193-212`; `context.rs:1353+` (`state_size` serialization-only); `model.rs:1143-1170, 1213-1218` |
| RAMforge capability/metadata | `crates/ramforge-runtime/src/support.rs:55-146, 278-294, 358-371`; `crates/ramforge-runtime/src/kv_intel/architecture.rs:94-142`; `crates/ramforge-runtime/src/model_execution.rs`/`weight_streaming.rs`/`moe_routing.rs` (N1 generic layout/catalog) |
| RAMforge load/execution | `crates/ramforge-runtime/src/forgecore.rs:322-555`; `inference_service.rs:4040-4075, 4220-4275, 4420-4560, 5969-6290`; `plan.rs:128-146`; `model.rs:40-55`; CLI `main.rs:10310-11130` |
| RAMforge tokenizer | `crates/ramforge-core/src/tokenizer.rs:205-420, 485-492, 607-696` |
| RAMforge dynamic CUDA expert gap | `crates/ramforge-runtime/src/cuda_dynamic_expert.rs:2153-2285`; `weight_streaming.rs`; `expert_cache.rs` |
| N0/N1 baseline evidence | `docs/research/NEMOCHONK_95B_TARGET_ASSESSMENT/README.md`; `docs/research/N1_METADATA_ADMISSION_HARDENING_2026-12-20/README.md` |
