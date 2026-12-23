# M2-A — NemoChonk bounded CPU load and residency validation (2026-12-23)

**Mission:** Establish the first target-specific runtime evidence for `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` on the adopted RAMforge N2.3 production baseline and determine whether RAMforge can safely inspect, admit, load and create a bounded CPU context — or stop at a reproducible, typed gate.
**Result:** **NemoChonk did not load through RAMforge.** The actual target was inspected and evaluated through the real bounded-CPU admission path, which **failed closed with typed rejection `required_resources_unknown` before tokenizer creation or native model load**. No model/context/residency lifecycle was entered; CPU-only failure path exited cleanly with no residue; artifact unchanged.
**Status:** M2-A target-specific investigation complete for the reached path. **M2 remains Blocked** (target load/residency/effective-config/cleanup not established); **M3/M4 remain Blocked**; **N3 remains NO-GO / not authorized**. **NemoChonk execution: NOT TESTED. Inference/tokenizer execution: NOT TESTED. Manual validation: NOT TESTED.**
**Production baseline:** unchanged `main` at `3277120d7ca933c903bbf0d0f7bc38cf212a8075`; forgeCORE `8fe14e3df04bad9f980c8dba09a14942056d211e`; native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; N2.3 manifest `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c` (14 patches / 30 files); canonical CPU/CUDA adoption evidence in [`../M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md`](../M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md).
**Tracking:** RAMforge issue #31 / Project item `PVTI_lAHOBCifs84BwXpczhUFl8g`; existing M2 item `PVTI_lAHOBCifs84BwXpczhT5-WE` and parent phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` updated; M1 item remains Done; M3/M4 remain Blocked; no duplicate campaign or provider issue created.

---

## 1. Answer to the central question and direct questions

**Can RAMforge get beyond metadata-only characterization and establish a real, bounded CPU model-loading lifecycle for NemoChonk?**
**No — not on the current baseline with fail-closed admission preserved.** Metadata-only inspection does get beyond the earlier metadata characterization to actual target-specific admission evaluation, but the first blocking gate is RAMforge's bounded-CPU admission: required KV and non-KV (SSM/indexer) resource facts for the actual target are unknown, so admission rejects `RequiredResourcesUnknown` before any tokenizer or native model/context allocation. This is the correct, designed fail-closed outcome, not a runtime defect to bypass.

1. **Did NemoChonk actually load through RAMforge?** **No.** No native model load, tensor mapping, context creation, tokenizer execution, inference or GPU execution was reached.
2. **First blocking condition?** Bounded CPU admission returned **`required_resources_unknown`** in `service.load()` before `Tokenizer::from_gguf` and before native `ForgeCoreModel` load. Specific unknowns: (a) KV accounting refused because `nemochonk.attention.head_count_kv` is a 40-entry per-layer array with 32 zero entries (positive layers [3, 7, 12, 17, 22, 27, 32, 36]) and zero-entry semantics/non-KV state are not established; (b) `ssm` non-KV state bytes/layout unestablished; (c) `indexer` non-KV state bytes/layout unestablished. Independently, RAMforge's capability registry reports `nemochonk` unregistered and execution/preflight not validated; `plan` reports `execution_preflight.available=false`.
3. **If loaded, what was resident/mapped/allocated?** Not loaded: no model mapping, resident tensor pages, anonymous/KV/compute allocations or provider-owned allocation/ownership facts exist. Actual observed model facts are file/payload sizes and metadata arithmetic only (below); observed process memory is metadata inspection/admission overhead (serve attempt max RSS 315,756 KiB).
4. **Could RAMforge establish/enforce requested effective context?** **No.** The bounded plan accepted the requested configuration and admission rejected before load; no native context or `n_ctx`/`n_ctx_seq`/`n_batch`/`n_ubatch`/`n_seq_max` readback or M5 effective-config enforcement point was reached.
5. **Did cleanup return runtime to safe/empty state?** The failure path is clean: CLI returned exit 1 at admission, no native model/context was allocated, no leftover process remains, no model pages/allocations were retained, and the artifact was unchanged (sizes/mtimes/SHA-256 verified). Target-lifecycle cleanup/unload/zero-residue after a real load was **not entered/tested**.
6. **What remains unknown before minimal inference could be considered?** Authoritative NemoChonk hybrid KV/SSM/indexer state facts/bounds (M3) sufficient for safe bounded admission; target model load/all-tensor host/file-backed residency/measured memory/effective-config/cleanup after admission can pass (M2); `tekken-num3` tokenizer decision/validation (M4); architecture execution registration/validation and explicit N3 authorization. No inference is authorized or attempted here.

---

## 2. Exact target artifact identity and metadata observed

Artifact: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`, two GGUF v3 shards (absolute local path intentionally omitted per repository convention). Read-only inspection only; model was not modified.

| Property | Observed value |
|---|---|
| Shard 1 filename / size | `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` / `49,524,185,280` bytes |
| Shard 2 filename / size | `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf` / `3,858,659,584` bytes |
| Total size | `53,382,844,864` bytes (49.72 GiB) |
| Shard 1 SHA-256 | `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d` |
| Shard 2 SHA-256 | `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4` |
| GGUF version / shards / tensors | GGUF v3; 2 shards; 1,048 tensors total (952 + 96) |
| TF payload / tensor types | `53,363,567,164` bytes; `F32` 598, `Q8_0` 394, `MXFP4` 56 |
| Architecture / name | `nemochonk` / `NemoChonk-Nano-95B-A7B-Preview` |
| Model fingerprint | `fnv1a64:55398542d5526abb:size=53382844864` |
| Layers / embedding / heads / context | 40 / 3,072 / 16 / 1,048,576 |
| Experts | 512 routed, top-10 used, 1 shared; 28 MoE layers; 56 MXFP4 routed-expert tensors |
| Per-layer KV metadata | `nemochonk.attention.head_count_kv` 40 entries: `1` at layers [3, 7, 12, 17, 22, 27, 32, 36], `0` at 32 other layers; scalar `head_count_kv` unavailable |
| SSM metadata | `conv_kernel=4`, `group_count=24`, `inner_size=1536`, `state_size=128`, `time_step_rank=24` |
| Indexer metadata | `head_count=4`, `key_length=128`, `top_k=2048` |
| Tokenizer metadata (not executed) | `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=tekken-num3`, vocab 262,144, merges 532,391 |
| RAMforge inspect verdict | `execution_supported=false`, `forgecore_execution_supported=false`, `architecture_registered=false`, `unsupported_tensor_formats=["MXFP4"]`; `metadata_recognized=true`, generic planning only |

**Sizes vs residency distinction:** `53,382,844,864` bytes is the on-disk artifact; `53,363,567,164` bytes is the sum of tensor payload lengths; `6,383,692,348` bytes (5.945 GiB) is RAMforge's metadata-derived active-weight arithmetic estimate only (routed expert bytes `47,915,728,896`, shared/other arithmetic included; not measured residency or a guarantee of active expert/fitting behavior; excludes KV/SSM/indexer/compute/runtime). None of these is evidence of resident pages or mapped tensor use.

**Artifact unchanged verification:** sizes and mtimes matched before/after read-only inspection, hashing and serve attempt (mtime `2026-12-19 22:54:26 +0100` and `22:47:23 +0100` unchanged); no write/repack/convert operation performed.

---

## 3. Machine capacity and environmental observations at experiment time

Observed immediately before the serve attempt (UTC 2026-12-22T23:56Z; local date 2026-12-23):

| Observation | Value |
|---|---|
| CPU | Intel Core i5-11400H, 6 cores / 12 logical CPUs visible |
| Host RAM total | 16,525,172,736 bytes (15.39 GiB; `/proc/meminfo` MemTotal 16,138,864 KiB) |
| Host RAM available | ~6,884,003,840 bytes from `free -b` / 6,722,432 KiB from `/proc/meminfo` (~6.4 GiB); `machine` sample `host_available_bytes` 6,852,788,224 bytes |
| Swap | total ~16.1 GiB; ~4.9 GiB free at sample; **not counted as available host memory by RAMforge** |
| Cgroup memory.max | unavailable (no cgroup limit observed/exported) |
| Process RSS at machine sample | 171,933,696 bytes; process virtual 204,292,096 bytes |
| Storage free (model filesystem) | 96,241,590,272 bytes (~89.6 GiB, shared filesystem) |
| GPU / CUDA | Not used; CPU-only run; `machine` reports no selectable GPU backend in this process |
| RAMforge execution readiness | generic CPU readiness true; GPU execution false/unavailable |

The artifact (49.72 GiB) is much larger than total host RAM (15.39 GiB), and metadata-derived active weights alone (5.945 GiB) are close to measured available host RAM before context/KV/SSM/indexer/compute/backend overhead. This is a capacity-risk context, **not** a memory-admission guarantee; admission could not establish a complete requirement because target state/KV facts are unknown.

---

## 4. Bounded CPU policy and admission decision

### 4.1 Policy / requested configuration

- **Policy:** `BoundedCpuPolicy::default()`: safety headroom `268,435,456` bytes (256 MiB), max host utilization `8,000` bps (80%), max context `4,096` tokens, max sequences `1`.
- **Bounded plan (`RuntimePlan::resolve_bounded_cpu`) enforces:** CPU-only/device `cpu`, `gpu_layers=0`, file-backed `mmap-no-prefetch`, CPU weight repacking disabled (`no_repack=true`), `sequence_max=1`, KQV/op offload false, plus requested config.
- **Requested experiment configuration:** `--context 64 --batch 1 --ubatch 1 --threads 2 --kv-type-k f16 --kv-type-v f16 --device cpu --gpu-layers 0 --bounded-cpu` on the first shard path (model-set discovery merges sibling shard).
- **Configuration rationale:** smallest practical pilot context for a bounded non-inference setup (native padding to 256 is expected if a context is reached, consistent with prior N2-I tiny-fixture probe); batch/ubatch 1, one sequence, two threads to minimize compute/thread footprint; f16 K/V; CPU-only and no-prefetch/no-repack to avoid eager residency/repack; no tokenizer/text-prompt/inference/decode/generation/GPU/expert-streaming/async work. This mission does not bypass admission.

### 4.2 Observed admission result

`ramforge machine --model <shard1> --json --export --context 64 --batch 1 --threads 2 --no-prefetch --no-repack --ubatch 1 --sequences 1` (read-only metadata/machine path) returned exit 0 and reported:
- file bytes exact `53,382,844,864`; tensor payload bytes exact `53,363,567,164`; fully resident weight estimate `53,363,567,164` (estimate, not allocation/native measurement);
- `kv_cache_bytes`: `bytes=null`, `certainty=unknown`, detail: **KV accounting unavailable: per-layer `attention.head_count_kv` array contains 32 zero entries (positive layers [3, 7, 12, 17, 22, 27, 32, 36], zero layers [0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19, 20, 21, 23, 24, 25, 26, 28, 29, 30, 31, 33, 34, 35, 37, 38, 39]); zero-entry semantics and non-KV state are not established, so scalar/homogeneous KV accounting is refused**;
- `resident_weights_plus_kv_bytes` / `mapped_weights_plus_kv_bytes`: unknown (`null`);
- `unknown_requirements`: KV accounting unavailable (same zero-entry reason), non-KV state `ssm` not included, non-KV state `indexer` not included;
- `memory_hierarchy`: host total 16,525,172,736; available 6,852,788,224; KV cache unknown; file-backed mapping unknown/not sampled; compute graph/backend/staging not exposed/unsupported; RSS not anonymous-only;
- candidate generic plans list unknown runtime activations/graph scratch/streaming workspace; they are planning candidates only, not execution evidence.

`ramforge plan --ram 6G --context 64 --json <shard1>` returned exit 0 for generic planning, with:
- `execution_preflight.available=false`;
- reason: `unsupported execution architecture 'nemochonk': inspection=true planning=true legacy-execution=not-yet forgecore-execution=not-yet (unknown execution architecture); currently supported legacy execution architectures: [llama, qwen2]`.

### 4.3 Actual serve/admission execution path

Executed from the production build against the canonical adopted CPU native libraries (`LD_LIBRARY_PATH` = canonical native `build/bin`):

```
ramforge serve --bounded-cpu --device cpu --gpu-layers 0 \
  --context 64 --batch 1 --ubatch 1 --threads 2 \
  --kv-type-k f16 --kv-type-v f16 <shard1> < /dev/null
```

**Result (measured by subprocess wrapper):**
- exit code **1**; elapsed **0.843 s**; stdout empty (`0` bytes); stderr `1,233` bytes; child maximum RSS **315,756 KiB** (~308.4 MiB).
- Exact error:
  `Error: bounded CPU admission rejected (required_resources_unknown): required host resources are unknown (kv-cache: KV accounting unavailable: per-layer attention.head_count_kv array contains 32 zero entries (positive layers [3, 7, 12, 17, 22, 27, 32, 36], zero layers [0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19, 20, 21, 23, 24, 25, 26, 28, 29, 30, 31, 33, 34, 35, 37, 38, 39]); zero-entry semantics and non-KV state are not established, so scalar/homogeneous KV accounting is refused; non-kv-state:ssm: non-KV state 'ssm' metadata is present but its byte layout/size is not established; non-kv-state:indexer: non-KV state 'indexer' metadata is present but its byte layout/size is not established; ... )`
- **Earliest failing layer:** `InferenceService::load()` bounded-CPU admission evaluation (`evaluate_bounded_cpu_admission`) — **before** `Tokenizer::from_gguf` and **before** `ForgeCoreModel` load / native context creation. Source trace confirms `service.load()` builds model metadata requirements/profiling and calls admission; rejection returns `ServiceError::BoundedCpuAdmissionRejected` before tokenizer or native calls. No native/provider error was raised because native model load was never invoked.
- No admission override/bypass was attempted; no comparable flag was used to force load; no tokenizer/inference command was invoked.

---

## 5. Native architecture recognition / compiled artifact evidence

These observations are **source-inspected and production-build-validated** only; they do not establish target-model load or construction.

- Adopted target source (`b13531` + N2.3 manifest) contains `LLM_ARCH_NEMOCHONK` in `llama-arch.cpp`, model dispatch `case LLM_ARCH_NEMOCHONK: return new llama_model_nemochonk(params)` in `llama-model.cpp`, `struct llama_model_nemochonk` in `models/models.h`, and a 428-line `src/models/nemochonk.cpp` implementing `load_arch_hparams`, `load_arch_tensors`, graph builders (`build_trunk`, `build_indexer_mask`, `build_gdp`, `build_moe`, `build_mqa`, `build_mtp`, `build_arch_graph`) and memory layers.
- The canonical production `libllama.so.1.2.0` contains compiled `llama_model_nemochonk` symbols (e.g. `load_arch_hparams`, `load_arch_tensors`, graph builders, `get_memory_layers`, vtables) and strings including `nemochonk` and `tekken-num3`.
- **Limitation:** compiled architecture code in `libllama` is not proof that the actual NemoChonk GGUF constructs/loads, maps tensors, validates MXFP4/hybrid layouts or runs; those target-specific steps were not reached because bounded admission rejected first. No attempt was made to bypass admission to test native construction. RAMforge capability registry (`support`) still lists only validated architectures `[llama, qwen2]` legacy and `[llama, qwen2, gptneox, deepseek2]` forgeCORE; `nemochonk` is unregistered/not claimed.

---

## 6. Memory, residency and ownership measurements (with limitations)

| Quantity | Observed / status |
|---|---|
| Model file size | Exact `53,382,844,864` bytes across 2 shards; read-only metadata |
| Tensor payload sum | Exact `53,363,567,164` bytes from GGUF descriptors |
| Metadata active-weight arithmetic | `6,383,692,348` bytes (5.945 GiB) estimated; excludes KV/SSM/indexer/compute/runtime; not residency |
| KV / hybrid state bytes | **Unknown / unestablished**; `kv_cache_bytes=null`, SSM/indexer unknown; admission refuses scalar/homogeneous KV accounting; `state_size`/aggregate memory values were not measured on target (no context) |
| Model mapping / resident pages | **Not created/measured**; no native model load |
| Anonymous process allocation | Metadata/admission CLI process max RSS `315,756 KiB` (~308.4 MiB) including debug binary/metadata parsing; not model/runtime allocation |
| Machine host memory before/after | Available ~6.72–6.88 GB (~6.4 GiB) before; ~6.98 GB after process exit; no persistent allocation; swap not counted |
| Tensor residency / file-backed facts | **Not observed**; no `Model::tensor_storage()`/mapping/ownership readback because model never loaded |
| Context/compute/context+compute memory | **Not observed**; no context created |
| Provider-owned allocations / leases / generations | **Not observed**; no provider model/context objects created |
| Native lifetime / cleanup | No native lifecycle entered; failure path returned before allocation |

No observation should be interpreted as file mapping or resident tensor use. Admission correctly did not treat unknown KV/SSM/indexer bytes as zero; known file/payload sizes alone cannot establish a safe anonymous-host requirement.

---

## 7. Cleanup and failure-path results

- Serve process exited with status 1 in 0.843 s; no `ramforge`/`llama` process remained afterward (`ps` check empty).
- No model, tokenizer, native model/context or CUDA runtime was created; service state remained before model load (load returned `Err` before state transition); no native resources existed to clean up.
- Machine available memory after process exit (~6.98 GB) was not below pre-run (~6.72–6.88 GB); no persistent model/runtime memory residue.
- Artifact remained unchanged: file sizes/mtimes matched before/after; SHA-256 hashes recorded; no writes/repack/convert operations occurred.
- Target-model lifecycle cleanup/unload/quiescence/zero-residue **was not reached** and remains untested. CUDA/GPU was not used.

---

## 8. Evidence classification and achieved capabilities

| Capability | Result / validation level | Evidence / blocker |
|---|---|---|
| Metadata inspection | **Achieved / target-specific read-only validation** | `inspect --json` rc 0: architecture `nemochonk`, 1,048 tensors, 2 shards, exact file/tensor sizes/types, metadata/KV/SSM/indexer/tokenizer keys; artifact SHA-256/sizes/mtimes recorded |
| Native architecture recognition / compiled code | **Source-inspected + production-build-validated only** | Target source `models/nemochonk.cpp` + dispatch; compiled `llama_model_nemochonk` symbols/strings in canonical `libllama`; not target-model loaded |
| Bounded CPU admission | **Target-specific evaluation achieved; fail-closed rejection** | Actual `serve --bounded-cpu` exited 1 at admission with `required_resources_unknown`; unknown KV/SSM/indexer facts preserved; no bypass |
| Native model load | **Blocked / not attempted** | Admission rejection occurs before tokenizer/native load; blocker owner M3 state facts + RAMforge bounded policy |
| Tensor mapping / residency / ownership | **Untested / blocked** | No model mapping or `tensor_storage`/ownership readback; no anonymous/KV/compute measurements |
| Effective context configuration | **Untested / blocked** | Requested bounded plan 64/1/1/1/f16/f16/threads2 accepted at plan stage, but no context created/readback/M5 enforcement |
| Minimal inference / tokenizer | **Untested / not authorized** | No tokenizer execution, text prompt, decode, logits or generation; `tekken-num3` metadata only |
| Cleanup / lifecycle | **Failure path clean; target lifecycle untested** | Process exit 1, no native allocation or leftover process, no artifact change; no load to unload/test cleanup |
| CUDA / spectral GPU | **Not used / not authorized** | CPU-only run; no hardware/model validation |

---

## 9. Remaining M2 requirements and dependencies on M3/M4

- **M2 (bounded CPU runtime guarantees) remains Blocked:** NemoChonk target load, all-tensor host/file-backed verification, effective-config readback/policy pass, measured context+compute memory, lifecycle cleanup and zero-residue evidence were not reached. The first blocker is admission's inability to bound unknown hybrid state; after authoritative state facts exist and admission can be evaluated, M2-A should retry bounded CPU load/residency/context/cleanup under separate authorization.
- **M3 (authoritative hybrid-state resource facts) is now the direct prerequisite for further M2-A load progress:** need authoritative derivation/measurement of NemoChonk attention/KV/SSM/indexer state semantics and conservative admission bounds, replacing the explicit `RequiredResourcesUnknown` rejection with grounded facts. Do not infer hybrid state bytes from serialization sizes or aggregate `memory_breakdown`; `state_size` is serialization-only and context not created. Owner: upstream architecture semantics + forgeCORE provider facts + RAMforge accounting validation.
- **M4 (tokenizer compatibility) remains independent/Blocked:** `tekken-num3` metadata/source presence is not tokenizer validation; no target tokenizer load/encode/decode/parity or text-prompt execution occurred. M4 needs separate target tokenizer validation/decision; explicit-token-only boundary would require separate authorization and does not remove the admission blocker.
- **M6/N3 remains NO-GO / not authorized:** target model has not loaded or run; N3 cannot be considered until M2 target load/residency/cleanup, M3 authoritative state facts, M4 tokenizer validation/decision, and explicit N3 authorization exist.
- **Provider/upstream coordination:** no new provider defect was discovered; the observed rejection is expected RAMforge fail-closed behavior given known missing hybrid-state facts already tracked under M3. No duplicate provider issue created. Future provider-owned M3 state-fact measurement/derivation can proceed through existing Hub coordination; RAMforge must not repair provider/native code.

---

## 10. Readiness assessment and recommended next step

- **Readiness estimate:** remains **~34% demonstrated technical readiness** (range ~28–40%, medium-low confidence; not execution-success probability). M2-A increases target-specific evidence about metadata inspection and correct fail-closed admission, but does not establish target model load, residency, context or lifecycle; hard blockers remain unchanged. End-to-end load/inference remains **0%**; target load gate is now **blocked at bounded admission** rather than merely untested.
- **Recommended next step (not started; separate authorization):** **M3-A — NemoChonk authoritative hybrid-state accounting/measurement derivation** to establish conservative, policy-usable KV/SSM/indexer facts (or an explicitly measured native fact path) so bounded CPU admission can evaluate a concrete requirement instead of `RequiredResourcesUnknown`. Then re-run M2-A bounded CPU load/residency/effective-config/cleanup; M4 tokenizer validation remains separate; M6/N3 last. No inference/tokenizer/GPU work is authorized here.

---

## 11. Exact evidence commands and outputs (summary)

All commands ran read-only on the production checkout at `3277120d7ca933c903bbf0d0f7bc38cf212a8075` with canonical native `../native/build` CPU libraries; no production code changes were needed for M2-A.

| Command (artifact paths omitted for public report) | Exit / result |
|---|---|
| `sha256sum` on both shard files + `stat` | rc 0; shard SHA-256 values/sizes above; sizes/mtimes unchanged |
| `ramforge inspect --json <shard1>` | rc 0; metadata facts above; no model load |
| `ramforge support` | rc 0; `nemochonk` not registered; execution not claimed |
| `ramforge machine --model <shard1> --json --export --context 64 --batch 1 --threads 2 --no-prefetch --no-repack --ubatch 1 --sequences 1` | rc 0; requirements show unknown KV/SSM/indexer; host available ~6.85 GB |
| `ramforge plan --ram 6G --context 64 --json <shard1>` | rc 0; generic plan; `execution_preflight.available=false` unsupported execution architecture |
| `ramforge serve --bounded-cpu --device cpu --gpu-layers 0 --context 64 --batch 1 --ubatch 1 --threads 2 --kv-type-k f16 --kv-type-v f16 <shard1> < /dev/null` | **rc 1**, 0.843 s, max RSS 315,756 KiB; **`bounded CPU admission rejected (required_resources_unknown)`**; stdout empty; no leftover process |
| `grep`/`nm -C`/`strings` on adopted native source + canonical `libllama.so.1.2.0` | `nemochonk` source dispatch/model/graph and compiled `llama_model_nemochonk` symbols/strings present; source/compiled evidence only |

**Artifact/environment provenance:** model hashes/sizes from target shards; host memory/timing from same experiment window (`2026-12-22T23:56Z` UTC, local 2026-12-23); canonical adoption build digests recorded in the M1 adoption/readiness report. No private local paths, credentials or sensitive diagnostics are published here or in Hub; Hub stores sanitized summaries.

---

## 12. Coordination, Git and publication state

- **RAMforge issue #31** (`https://github.com/NeonMC23/RAMforge/issues/31`, Project item `PVTI_lAHOBCifs84BwXpczhUFl8g`) records M2-A; closed/Done after publication with final comment/readback in Hub.
- **Existing Hub M2 item** (`PVTI_lAHOBCifs84BwXpczhT5-WE`) updated with M2-A result; remains **Blocked**; existing M3 item (`...T5-Yk`) updated with target evidence and remains **Blocked**; M4 (`...T5-bU`) remains **Blocked**; parent phase (`...T5-Ps`) remains **In Progress**; M1 item remains **Done**. No duplicate campaign or provider issue created.
- **Report publication:** docs-only commit(s) containing this report and indexes/roadmap updates recorded in issue #31/Hub; local/origin/public synchronization and exact HEAD recorded there.
- **Production baseline:** unchanged from `3277120d7ca933c903bbf0d0f7bc38cf212a8075`; pin/forgeCORE/native/manifest/verifier intact. **Manual validation: NOT TESTED. NemoChonk execution: NOT TESTED.**

---

## 13. M3-A addendum — hybrid-state accounting follow-up (2026-12-23)

The subsequent authorized M3-A mission (separate from M2-A; no target load/context/tokenizer/inference) traced the adopted `b13531` native source and implemented strict RAMforge NemoChonk hybrid-state accounting: 32 zero `head_count_kv` entries are recurrent SSM layers; 8 positive layers own attention KV plus a K-only indexer side cache; 32 recurrent layers own F32 conv+state buffers. On the actual target, metadata-only probes now report **59,441,152 B** total state at requested context 64 (effective 256 cells, F16): attention KV 2,097,152 B, indexer cache 524,288 B, recurrent/SSM 56,819,712 B, with `unknown_requirements=[]` and `certainty=estimated` (see [`../M3A_NEMOCHONK_HYBRID_STATE_SEMANTICS_AND_MEMORY_ACCOUNTING_2026-12-23/README.md`](../M3A_NEMOCHONK_HYBRID_STATE_SEMANTICS_AND_MEMORY_ACCOUNTING_2026-12-23/README.md)). **M2 remains Blocked** pending a separately authorized M2-A retry to load the target and validate the predicted state bytes/effective config/cleanup against native `Context::memory_breakdown`; **M4 remains independent/Blocked**; **N3 remains NO-GO**; manual validation/NemoChonk execution NOT TESTED. The M2-A rejection evidence above remains historically correct for the pre-M3-A baseline.
