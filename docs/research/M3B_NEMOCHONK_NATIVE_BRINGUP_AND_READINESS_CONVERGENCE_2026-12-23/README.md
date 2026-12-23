# M3-B — NemoChonk native bring-up and readiness convergence

**Date:** 2026-12-23
**Baseline:** RAMforge `71859f33fdf59331cd850bf597273ab3d4206775`; forgeCORE `8fe14e3df04bad9f980c8dba09a14942056d211e`; native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + N2.3 manifest `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c` (14 patches / 30 files).
**Scope:** RAMforge-only bounded native bring-up and readiness convergence against the actual read-only `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` artifact. CPU-only, zero GPU layers, `mmap-no-prefetch`, no repack, existing bounded-CPU admission unchanged. **No inference, decode, tokenization-to-model, logits execution, generation, chat completion, CUDA execution or N3 work occurred. No forgeCORE, llama.cpp/ggml, provider pin, native patch, provider API or target artifact was modified.**
**Result:** The target passed bounded-CPU admission, loaded through forgeCORE into a native CPU-only model instance, created a ready native context, and unloaded cleanly at the service level. Native `Context::memory_breakdown` matched the M3-A hybrid-state accounting **exactly** for both F16 and F32 K/V. The provider-native `tekken-num3` tokenizer was validated independently on the actual target, and two justified RAMforge integration defects were fixed: provider-native tokenizer routing for loaded models and multi-shard mapping residency diagnostics. **M2 and M4 readiness blockers are resolved at this bounded level; M3 remains complete; N3 remains NO-GO and explicitly unauthorized.**

**Evidence classes used in this report:**

- **Implemented** — RAMforge source/test code changed and compiled.
- **Tested** — automated tests on synthetic/fixture inputs passed.
- **Hardware-validated** — executed against the actual target artifact on the available CPU host through the bounded path.
- **Partially validated** — only part of the claimed lifecycle/behavior was observed.
- **Untested** — not executed.
- **Unsupported** — no capability exists at this baseline.
- **Inconclusive** — evidence is insufficient or ambiguous.

## 1. Executive answers

1. **Did NemoChonk load through RAMforge?** **Yes, at the bounded CPU load/context level.** `InferenceService::load()` admitted the plan, called forgeCORE's native model load, and returned a live CPU-only model instance (`mmap-no-prefetch`, repack disabled, 40 CPU layers, effective GPU layers 0).
2. **Did it create a native context?** **Yes.** `create_session()` opened a ready context with requested context 64 padded natively to **256** cells, `n_ctx_seq=256`, `n_batch=1`, `n_ubatch=1`, `n_seq_max=1`, threads 2. No token was decoded and no logits were requested.
3. **Did memory accounting match?** **Yes, exactly.** Native context bytes were **59,441,152 B** (F16) and **62,062,592 B** (F32), matching the M3-A source-derived predictions. Native compute buffers were **2,095,840 B**, far below the conservative **268,437,504 B** admission estimate. Post-context residency re-check was `within=true`.
4. **Were all tensors host/file-backed?** **Yes.** All **1,048 / 1,048** tensors were host and file-backed, **0** non-host and **0** non-file-backed, total `53,363,567,164 B` (598 F32, 56 MXFP4, 394 Q8_0).
5. **Did cleanup work?** **At the service lifecycle level, yes.** `unload()` returned state `terminated`, cleared model/context IDs with no errors, and removed both GGUF shard mappings (0 mappings, 0 resident bytes). **In-process RSS did not return to baseline** (~570.9 MB remained in the probe process); process exit released it, but in-process zero-residue was not demonstrated.
6. **Is the `tekken-num3` tokenizer valid?** **The provider-native tokenizer is valid on the actual target.** RAMforge's pure-Rust tokenizer is **not** `tekken-num3`-correct. RAMforge's loaded-model service paths were fixed to use the provider-native tokenizer; the explicit-token path remains unchanged.
7. **Can N3 start now?** **No.** No decode, logits, determinism, text generation or inference was attempted or authorized. Generic `nemochonk` execution registration/preflight is unchanged, and N3 requires separate explicit authorization and an execution-readiness decision.

## 2. Baseline, artifact and repository integrity

- Baseline HEAD before edits: RAMforge `71859f33fdf59331cd850bf597273ab3d4206775` (M3-A docs/index closeout), clean worktree, local/origin/public match.
- Dependency pin unchanged: forgeCORE `8fe14e3df04bad9f980c8dba09a14942056d211e`; native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; N2.3 manifest `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`; 14 patches / 30 modified files.
- Target artifact read-only and unchanged (sizes, mtimes and SHA-256 verified before/after):
  - Shard 1: `49,524,185,280` B, mtime `2026-12-19 22:54:26.424055346 +0100`, SHA-256 `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d`.
  - Shard 2: `3,858,659,584` B, mtime `2026-12-19 22:47:23.885159254 +0100`, SHA-256 `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4`.
  - Combined model file size: `53,382,844,864` B; model tensor payload: `53,363,567,164` B.
- No new provider issue was created or edited. The provider-native tokenizer API and aggregate `Context::memory_breakdown` were sufficient; no provider defect requiring RAMforge repair was observed. Architecture boundary `RAMforge → forgeCORE provider → llama.cpp/ggml` was preserved.
- No leftover `ramforge`/`llama`/NemoChonk probe process remained after the probes or the workspace test run.

## 3. RAMforge changes

Only RAMforge changed. Changes are small, narrow and justified by M3-B evidence:

1. **Opt-in bounded target probe** (`crates/ramforge-runtime/src/inference_service/nemochonk_probe.rs`, test-only module in `inference_service.rs`):
   - ignored test `nemochonk_bounded_cpu_m3b_probe`, runs only when `FORGE_NEMOCHONK_GGUF` is set;
   - exercises the real service admission → load → context → memory observation → unload lifecycle without any decode/generation call;
   - records admission, model metadata, service status/residency, native `memory_breakdown`, all-tensor storage summary, process `smaps`/`smaps_rollup`, two-shard mapping residency, provider tokenizer parity cases and cleanup state;
   - fixed the probe's first mapping parser bug by reusing the correct `page_residency` parser and fixed the summary pointer (`/admission/outcome`). The buggy first-probe per-file residency numbers were discarded and are **not** used in this report.
2. **Provider-native tokenizer access in the adapter** (`crates/ramforge-runtime/src/forgecore.rs`, exported in `lib.rs`):
   - added `ForgeCoreAdapterError::Tokenizer`;
   - added `ForgeCoreTokenizerInfo`, `ForgeCoreModel::open_tokenizer`, `tokenizer_info`, `tokenize_text`, `detokenize_text` wrapping forgeCORE's safe `Tokenizer` API;
   - no provider code or provider API change.
3. **Loaded-model text path routed through the provider-native tokenizer** (`inference_service.rs`):
   - `encode_prompt_text` uses `ForgeCoreModel::tokenize_text(prompt, add_special=true, parse_special=false)` when a model is loaded;
   - non-streaming generation outputs (sequence-generation probe, batched, continuous) decode with `ForgeCoreModel::detokenize_text(..., remove_special=false, unparse_special=false)` when a model is loaded;
   - streaming generation/continuous/paged/speculative paths use `StreamingTextDecoder`, which re-decodes the generated token prefix through the provider-native tokenizer and emits only the newly completed suffix; incomplete UTF-8 byte sequences are held until completed, and an incomplete trailing sequence emits one replacement character at finish;
   - pure-Rust tokenizer remains only a pre-load/fallback metadata source; explicit token-ID generation (`TokenGenerationOptions`/`generate_from_tokens`) is unchanged and was not used against the target.
4. **Multi-shard mapping diagnostics** (`page_residency.rs`, `inference_service.rs`):
   - added `model_mapping_residency_paths` to aggregate one `/proc/self/smaps` snapshot over all tensor-backed mapping paths;
   - `InferenceService::memory_observation` now derives mapping paths from `ForgeCoreModel::tensor_mappings()` (with primary-plan path fallback) so split models report both shards rather than only the primary file;
   - added focused aggregation test proving anonymous mappings are not attributed to model shards.
5. **Focused tests:**
   - `page_residency::tests::multiple_targets_are_aggregated_separately_from_anonymous_mappings`;
   - `inference_service::tests::text_tokenization_and_decoding_require_loaded_state`;
   - `forgecore_adapter::forgecore_native_tokenizer_round_trips_fixture_vocab` (loads a real fixture when `FORGE_TEST_MODEL` is set).
6. **Validation run on a tiny non-target fixture** to exercise the new service tokenizer/streaming path end-to-end:
   - `forgecore_native_tokenizer_round_trips_fixture_vocab` with `FORGE_TEST_MODEL` = `pythia-70m.Q8_0.gguf` passed;
   - ignored `inference_service_real::service_executes_streams_and_reports_throughput` with the same fixture passed (`prompt_tokens=5`, `generated=2`, streamed text equals report text). This is fixture evidence only and is not NemoChonk inference evidence.

## 4. Bounded target execution protocol

Two bounded target probes were executed, each in its own process and each immediately unloading:

- **Probe 1 (F16):** requested context 64, batch 1, ubatch 1, sequence max 1, threads 2, K/V F16, CPU-only, GPU layers 0, `mmap-no-prefetch`, no repack. Used to establish bring-up and native accounting; it also exposed the probe's own mapping parser bug.
- **Probe 2 (F32):** requested context 64, batch 1, ubatch 1, sequence max 1, threads 2, K/V F32, CPU-only, same policy. Run after fixing mapping diagnostics and tokenizer routing to validate dtype-dependent state accounting, corrected multi-shard mapping observation, and the provider-backed service prompt encoding path.

Both probes were authorized by current bounded-CPU admission (`outcome=admitted`, `rejection=null`, `unknowns=[]`). Both completed without resource failure, and no repeated load was attempted after any failure. Each process was externally guarded (bounded timeout and memory/available guard) and terminated cleanly with no decode or generation call. The probes were run through the same `InferenceService` admission/load/context/unload orchestration used by the bounded CPU path; no admission rule, policy limit or safety headroom was bypassed or weakened.

### 4.1 Admission (final F32 probe)

- Policy: max context 4,096, max host utilization 80%, max sequences 1, safety headroom `268,435,456 B` (256 MiB).
- Host available at admission: `8,966,725,632 B`; cgroup limit unavailable; cgroup current `1,682,964,480 B`; swap total `16,524,505,088 B`, free `7,444,561,920 B` (diagnostic only, not counted as anonymous memory).
- Components:

| Component | Bytes | Certainty | Class |
|---|---:|---|---|
| `model-file` | 53,382,844,864 | exact | file_backed_model |
| `model-payload` | 53,363,567,164 | exact | file_backed_model |
| `kv-cache` | 4,194,304 | estimated | host_anonymous |
| `indexer-cache` | 1,048,576 | estimated | host_anonymous |
| `non-kv-state:ssm` | 56,819,712 | estimated | host_anonymous |
| `compute-buffers` | 268,437,504 | estimated | host_anonymous |
| `runtime-overhead` | 536,870,912 | estimated | host_anonymous |
| `safety-headroom` | 268,435,456 | estimated | host_headroom |

- Host anonymous requirement: `867,371,008 B`; required with headroom: `1,135,806,464 B`; outcome **admitted**.
- Post-context re-admission after native effective values were observed: context `62,062,592 B`, compute `2,095,840 B`, admitted anonymous `867,377,152 B`, `within=Some(true)`, outcome **admitted**.

For comparison, the F16 probe admitted with host available `8,674,402,304 B`, anonymous requirement `864,749,568 B`, required with headroom `1,133,185,024 B`, and post-context anonymous `864,755,712 B` with observed context+compute `61,536,992 B`, `within=Some(true)`.

## 5. Native load evidence (hardware-validated, CPU-only)

Model metadata and effective placement returned by the provider:

| Field | Observed |
|---|---|
| Description | `nemochonk ?B MXFP4 MoE` |
| Architecture | `nemochonk` |
| Parameters | `95,192,439,439` |
| Vocabulary size | `262,144` |
| Model tensor bytes | `53,363,567,164` |
| Context length max | `1,048,576` |
| Embedding length | `3072` |
| Layers | `40` |
| Head count / KV head count | `16` / `0` |
| Load mode | `mmap-no-prefetch` |
| Weight repacking | disabled (quantized weights stay file-backed) |
| Effective GPU layers | `0` |
| GPU transformer layers / CPU transformer layers | `0` / `40` |
| Output device type | `cpu` |
| Model instance lifetime | `instance_id=1`, `active_contexts=0`, `inflight_contexts=0`, `quiescent=true` |

Tensor residency and storage groups (both probes identical):

| Type | Tensors | Bytes | Buffer type | Host | File-backed |
|---|---:|---:|---|---|---|
| F32 | 598 | 187,001,404 | `CPU_Mapped` | yes | yes |
| MXFP4 | 56 | 47,915,728,896 | `CPU_Mapped` | yes | yes |
| Q8_0 | 394 | 5,260,836,864 | `CPU_Mapped` | yes | yes |
| **Total** | **1,048** | **53,363,567,164** | | **1,048 host** | **1,048 file-backed** |

Residency report: `host_only_verified=true`, `file_backed_verified=true`, non-host tensor count `0`, non-file-backed tensor count `0`, non-file-backed tensor bytes `0`.

### 5.1 Mapping residency and process RSS separation

The corrected multi-shard smaps observation at load/context/after-unload:

| Scope | Mapping count | Mapped bytes | Resident bytes | PSS bytes | Anonymous bytes |
|---|---:|---:|---:|---:|---:|
| Shard 1 | 1 | 49,504,923,648 | 0 | 0 | 0 |
| Shard 2 | 1 | 3,858,657,280 | 0 | 0 | 0 |
| **Combined** | **2** | **53,363,580,928** | **0** | **0** | **0** |

Mapped bytes are the readable GGUF tensor mappings; the difference from file size is metadata/alignment outside the mapped tensor ranges. Resident/rss/pss/anonymous are zero because the model was loaded with `mmap-no-prefetch` and no tensor page was faulted for compute: **mapping presence is not residency.** Process RSS during this phase is program/backend/metadata heap, not model weights.

Process memory in the final F32 probe:

| Phase | VmRSS (B) | PSS (B) | RssAnon (B) | VmHWM (B) |
|---|---:|---:|---:|---:|
| Baseline test process | 12,918,784 | 12,239,872 | 1,708,032 | 12,918,784 |
| After plan/metadata preparation | 174,202,880 | 170,766,336 | 149,925,888 | 174,202,880 |
| After model load | 646,283,264 | 643,679,232 | 619,753,472 | 646,283,264 |
| After context creation | 704,643,072 | 702,039,040 | 676,589,568 | 704,643,072 |
| After service unload (in-process) | 570,867,712 | 568,263,680 | 542,683,136 | — |

F16 probe context RSS was `705,302,528 B`, PSS `701,662,208 B`. The process RSS is well below the admitted anonymous allowance (`864,755,712` / `867,377,152 B`) and includes non-model heap/metadata beyond the native context+compute buffers. Native context+compute allocations are only `61.5 MB` (F16) / `64.2 MB` (F32); the rest is runtime, vocabulary/metadata, backend, allocator and harness overhead not separated by the aggregate provider breakdown.

## 6. Native context and accounting comparison (hardware-validated)

Context creation succeeded in both probes (`context_id=1`, `execution_generation=0`, `inflight=false`, `synchronized=true`; model `active_contexts=1`, `inflight_contexts=0`, `quiescent=true`). `state_size=809` is reported for completeness but is **serialization size only, not residency**.

Effective context configuration (requested → effective):

- `requested_context_tokens=64` → **`effective_context_tokens=256`**, `context_length_per_sequence=256` (native padding).
- `effective_batch_tokens=1`, `effective_ubatch_tokens=1`, `effective_sequence_max=1`.
- `effective_threads=2`, `effective_threads_batch=2`.
- `kv_types_native_readback=false` (requested K/V dtype forwarded, not natively read back).
- `requested_flash_attn="auto"`.

Native `Context::memory_breakdown` (final F32 probe; F16 in parentheses):

| Buffer type | Device | Model bytes | Context bytes | Compute bytes |
|---|---|---:|---:|---:|
| `CPU_Mapped` | — | 53,363,567,164 | 0 | 0 |
| `CPU` | — | 0 | **62,062,592** (F16: **59,441,152**) | **2,095,840** |

Component-wise M3-A prediction versus native aggregate:

| Component | F16 predicted | F32 predicted | Native aggregate verification |
|---|---:|---:|---|
| Attention KV | 2,097,152 | 4,194,304 | Included in context bytes |
| Indexer cache | 524,288 | 1,048,576 | Included in context bytes |
| Recurrent/SSM state | 56,819,712 | 56,819,712 | Included in context bytes |
| **Context total** | **59,441,152** | **62,062,592** | **Exact match, both dtypes** |
| Compute buffers | conservative estimate 268,437,504 | 268,443,648 re-admission | Native **2,095,840** |

**Interpretation:**

- The provider exposes aggregate `context_bytes` and `compute_bytes`, not a separate attention/indexer/SSM breakdown. Both total values match the M3-A component sum exactly; the F32−F16 delta is exactly `2,621,440 B = 2,097,152 (attention KV doubled) + 524,288 (indexer cache doubled)`, while recurrent/SSM state stays constant. This validates both the absolute state total and the dtype scaling of the attention and indexer components.
- The conservative compute-buffer estimate is ~128× larger than native measured compute buffers at this tiny context; this is a deliberate admission safety margin, not a defect.
- Post-context residency verification observed `observed_host_context_bytes=62062592`, `observed_host_compute_bytes=2095840`, total `64158432`, `admitted_anonymous=867377152`, `observed_context_within_admission=true`. (F16: `59441152 + 2095840 = 61536992`, `admitted_anonymous=864755712`, `within=true`.)
- The state accounting `certainty` remains conservative in admission metadata (`estimated` components), while this report classifies the native aggregate context bytes as **Hardware-validated** and the per-component split as **validated indirectly by exact aggregate match across two dtypes**.

## 7. `tekken-num3` tokenizer validation and integration decision

### 7.1 Provider-native tokenizer (independently validated on target)

Opening forgeCORE's native tokenizer on the loaded target returned:

- `vocab_type = Bpe`, `n_vocab = 262,144`, `adds_bos = true`, `adds_eos = false`;
- special IDs: BOS `1`, EOS `2`, PAD `11`, NL `1010`; EOT/SEP/MASK `null`;
- special attributes (BOS/EOS/UNK/PAD) report attr bits `8`; decoding `unparse_special=true` renders `<s>`, `</s>`, `<unk>`, `<pad>`; default/unparse=false skips control tokens (consistent with native behavior); token texts match.

Provider encode/decode cases from the actual target (add_special=true, parse_special=false):

| Input | Provider ids | Provider decode | Verdict |
|---|---|---|---|
| `The capital of France is` | `[1,2599,9056,1398,10188,1460]` | exact text | correct |
| `Hello, world!` | `[1,21424,1044,7451,1033]` | exact text | correct |
| `hello   world\nnext` | `[1,35909,1256,7451,1010,6661]` | exact text | correct |
| `2+2=4; 1234567` | `[1,1050,1043,1050,1061,1052,1059,1032,1049,16557,28299]` | exact text | correct |
| `café naïve — résumé` | `[1,2352,61989,191875,1651,3206,108958]` | exact text | correct |
| `日本語のテスト` | `[1,238579,5760,247718]` | exact text | correct |
| `emoji 😀 test` | `[1,109340,55793,1128,3273]` | exact text | correct |
| `<s>[INST] hi [/INST]` (parse_special=false) | `[1,169258,97437,213975,1093,8892,108237,213975,1093]` | exact text | correct |
| ` leading space` | `[1,15784,9725]` | exact text | correct |
| `trailing space ` | `[1,12611,13896,9725,1032]` | exact text (trailing space preserved) | correct |
| empty string | `[1]` (BOS only) | empty text | correct |

Out-of-range decode (`u32::MAX`) returned the typed provider error `tokenizer error: token id 4294967295 out of range (vocab size 262144)` instead of silently producing text.

### 7.2 Pure-Rust RAMforge tokenizer findings (not target-correct)

The pure-Rust metadata tokenizer constructs successfully (`model=gpt2`, `pre=tekken-num3`, vocab 262,144, merges 532,391, bos 1/eos 2/unk 0/pad 11, add_bos true/add_eos false) and matches simple ASCII cases, but diverges materially on the target vocabulary:

| Input | Provider (native) | Pure-Rust RAMforge | Failure mode |
|---|---|---|---|
| `hello   world\nnext` | `[1,35909,1256,7451,1010,6661]` | `[1,35909,7451,6259]` | collapses repeated spaces/newline; pure decode yields `hello world next` |
| `2+2=4; 1234567` | `... 1032,1049,16557,28299` | `... 1032,9768,2666,4929` | different digit grouping |
| `café naïve — résumé` | `[1,2352,61989,191875,1651,3206,108958]` | `[1,187298,1233,2031,1239,1651,1032,0,0,0,1409,1233,4403,1233]` | emits `<unk>` id 0; pure decode yields replacement characters and `<unk>` |
| `日本語のテスト` | `[1,238579,5760,247718]` | `[1,0,0,...,0]` (21 unk) | all unknown tokens |
| `emoji 😀 test` | `[1,109340,55793,1128,3273]` | `[1,109340,1032,0,0,0,0,3273]` | emoji bytes unknown |
| `<s>[INST] hi [/INST]` | `[1,169258,...]` | `[1,1,1091,...]` | special text handling differs / extra BOS |
| `trailing space ` | `[1,12611,13896,9725,1032]` | `[1,12611,13896,9725]` | trailing space dropped |
| out-of-range decode | typed error | empty string | silent invalid ID |

Conclusion: the pure-Rust tokenizer is **not `tekken-num3`-correct** and must not be used as the target's text-prompt encoder/decoder.

### 7.3 RAMforge integration decision and fix

- **Decision:** keep the pure-Rust tokenizer only as a pre-load metadata/fallback source; once a model is loaded through forgeCORE, **all `InferenceService` prompt encoding and output/streaming decoding use the provider-native tokenizer**, preserving the existing explicit-token API unchanged.
- Probe verification of the fixed service path: `service.encode_prompt_text("2+2=4; 1234567 café 😀")` returned `[1,1050,1043,1050,1061,1052,1059,1032,1049,16557,28299,37862,55793,1128]` (non-unk café/emoji tokens via the provider-native encoder).
- Native-tokenizer adapter and service tokenizer routing are covered by the new adapter test and tiny-fixture streaming test described in §3. **No text-prompt decode/generation was run on the NemoChonk target**; that belongs to N3 and was not authorized.
- **Remaining tokenizer limits:** other legacy/CLI/test call sites outside `InferenceService` still call the pure-Rust tokenizer directly and were not changed; they are not part of the validated bounded-CPU target service path. The provider-native incremental decoder relies on the provider's valid-UTF-8 decode of the generated prefix and holds incomplete sequences; target generation behavior remains untested because inference was out of scope.

## 8. Cleanup and residue assessment

Service-level cleanup after the final probe:

- `unload()` returned state **`terminated`**; `model_instance_id=null`, `context_id=null`, `errors=[]`;
- mapping observation for both shards: mapping count 0, mapped bytes 0, resident bytes 0, anonymous bytes 0;
- no CUDA paged-KV runtime/attachment was started (CPU-only);
- no leftover process after exit; target artifact unchanged (SHA-256/sizes/mtimes).

Limitations:

- **Service cleanup:** Hardware-validated (native model/context released, mappings removed, service state terminated).
- **In-process zero-residue:** **Partially validated / Untested.** The probe process still reported RSS `570,867,712 B` after unload versus baseline `12,918,784 B` (`RssAnon=542,683,136 B`), with PSS `568,263,680 B`. This residual is harness/process heap and allocator retention (the merged metadata profile and probe report scope had been full in-process), not a retained GGUF mapping; the probe cannot distinguish freed-but-retained allocator arenas from retained process metadata. Full return to baseline was observed only via process exit, not measured in-process. A future CLI process-exit memory measurement is the right way to close this, but it is not needed to prove native model/context destruction at the provider boundary.
- No resource-failure or mid-lifecycle cancellation cleanup path was exercised (both probes succeeded and unloaded normally).

## 9. Evidence classification matrix

| Area | Classification | Evidence |
|---|---|---|
| Bounded CPU admission for target | **Hardware-validated** | Both probes `outcome=admitted`, empty unknowns, post-context re-admission `within=true` |
| Native model load (CPU-only, no-prefetch, no-repack) | **Hardware-validated** | 40 CPU layers, effective GPU layers 0, output device cpu, `mmap-no-prefetch`, repack disabled |
| All-tensor host/file-backed residency | **Hardware-validated** | 1,048/1,048 host+file-backed, zero non-host/non-file-backed; 53,363,567,164 B |
| Native context creation and effective config | **Hardware-validated** | Ready context, `n_ctx=256` padded from 64, batch/ubatch 1, seq 1, threads 2 |
| Native context/compute memory accounting | **Hardware-validated** | Exact native `59,441,152`/`62,062,592` context bytes; compute `2,095,840`; post-context `within=true` |
| Component split (attention/indexer/SSM) | **Validated indirectly (Hardware)** | Provider exposes aggregate only; both dtypes match predicted sum and dtype delta exactly |
| Multi-shard mapping residency diagnostics | **Implemented + Tested + Hardware-validated** | Unit test + both shards mapped `53,363,580,928 B`; zero resident due no-prefetch |
| Provider-native `tekken-num3` tokenizer encode/decode | **Hardware-validated** | Full target parity matrix and typed out-of-range error |
| Pure-Rust tokenizer target compatibility | **Unsupported / not target-correct** | Demonstrated mismatches across whitespace, digits, accents, CJK, emoji, controls, trailing space |
| RAMforge service tokenizer routing fix | **Implemented + Tested (fixture)** | Code route + adapter/tiny-fixture tests; target service encode returned provider tokens |
| Service unload lifecycle | **Hardware-validated** | State terminated, IDs cleared, mappings removed, no errors |
| In-process RSS return to baseline after unload | **Partially validated / Untested** | Residual ~558 MB above baseline retained in probe process; process exit clean |
| Inference / decode / logits / generation on NemoChonk | **Untested / not authorized** | No decode/generation call; N3 not started |
| CPU graph execution correctness / determinism / finite logits | **Untested** | No decode occurred |
| CUDA / GPU execution | **Unsupported / Untested** | CPU-only, zero GPU layers; no CUDA call |
| Generic `nemochonk` execution registration/preflight | **Unsupported (unchanged)** | Bounded load/context validated; generic execution registry/preflight not changed |
| Provider/native defects requiring repair | **None observed** | No forgeCORE/native change; no provider issue created |

## 10. Readiness decision, blockers and N3 prerequisites

**What NemoChonk can demonstrate now:** a real, reproducible, CPU-only bounded native bring-up on the available host — admission, mmap-no-prefetch native model load with all tensors host/file-backed, native hybrid context creation with exact source-derived memory accounting for F16 and F32, provider-native `tekken-num3` tokenizer encode/decode on the target, RAMforge service integration fixes, and clean service unload with mapping removal.

**What remains blocked/untested:**

1. **No inference/N3:** no decode, logits, token generation, determinism, finite-logit path or text-prompt generation on NemoChonk. N3 is explicitly unauthorized.
2. **Execution registration/preflight:** generic `nemochonk` execution capability remains unregistered/unsupported; only the bounded CPU load/context lifecycle was exercised.
3. **Cleanup limits:** in-process RSS return to baseline after unload is not demonstrated; process exit was clean. A CLI/process-level zero-residue measurement remains if required by the next milestone.
4. **Resource-failure and long-run paths:** no admission rejection after M3 facts, no OOM/capacity failure during load, no repeated load/unload soak, no larger-context or other-dtype target probes beyond F16/F32 context 64.
5. **Tokenizer generation path:** provider tokenizer parity was validated, and the service decode/streaming path was tested only on a tiny fixture; no target model output decoding was exercised.
6. **Legacy tokenizer call sites:** outside the bounded CPU `InferenceService` path, some CLI/legacy code still invokes the pure-Rust tokenizer and is not target-correct.
7. **GPU/CUDA:** unsupported/untested by design.

**Is further bounded validation justified before N3?** The bounded load/context/accounting/tokenizer readiness objective is satisfied. Further repeat load probes without new questions are **not** justified. The next justified step, only after explicit N3 authorization, is a minimal bounded CPU **decode/inference** validation (e.g., tiny prompt/explicit token IDs, 1–2 decode steps, finite-logit check, determinism comparison, streaming decode, and a process-exit zero-residue check) under the same bounded policy. Before that can be considered, the owner must decide/record: (a) execution-registration/preflight scope for `nemochonk`, (b) explicit N3 authorization and hardware/resource budget, (c) acceptance criteria for finite logits/determinism/output and cleanup residue, and (d) whether any legacy tokenizer call sites need routing before text-prompt N3.

**Updated demonstrated technical readiness:** **~66%** (range **~58–73%**, medium confidence; engineering judgment, not an execution-success probability). M1/M2/M3/M4 readiness items are complete at their documented scope; end-to-end inference/decode/determinism remains 0% (not attempted/authorized); CUDA execution remains unsupported/untested.

**Hub status after M3-B:** M1 Done; M2 **Done** for bounded CPU admission/load/residency/effective-config/accounting/service-cleanup scope (in-process zero-residue limitation recorded); M3 Done; M4 **Done** for provider-native tokenizer validation and RAMforge service integration decision (no generation claim); M1–M4 shared phase **Done**; **N3 NO-GO / not authorized**. No provider issue or provider change was created.

## 11. Validation and reproducibility

- Workspace: `scripts/test.sh --workspace` → **1,322 passed / 0 failed / 138 ignored**. (M3-A baseline was 1,319/0/138; 3 focused tests added.)
- Focused tests:
  - `scripts/test.sh -p ramforge-runtime --lib page_residency::tests` → 5/5 passed;
  - `scripts/test.sh -p ramforge-runtime --lib text_tokenization_and_decoding_require_loaded_state` → 1/1 passed;
  - `FORGE_TEST_MODEL=<pythia-70m.Q8_0.gguf> ... --test forgecore_adapter forgecore_native_tokenizer_round_trips_fixture_vocab` → passed;
  - `FORGE_TEST_MODEL=<pythia-70m.Q8_0.gguf> ... --test inference_service_real service_executes_streams_and_reports_throughput -- --ignored` → passed (fixture only).
- `cargo check -p ramforge-runtime --all-targets` exit 0; pre-existing warning in `execution_intel/preflight.rs` unchanged.
- `cargo clippy -p ramforge-runtime --all-targets` exit 0; warnings are pre-existing (no new warning attributable to the M3-B changes; scoped Clippy was not run with `-D warnings` because the baseline has unrelated warnings).
- `git diff --check` clean; changed files limited to RAMforge runtime source/tests plus docs.
- Artifact read-only verification: SHA-256, sizes and mtimes matched M2-A/M3-A values (see §2).
- Probe implementation: `crates/ramforge-runtime/src/inference_service/nemochonk_probe.rs` (test-only, ignored, gated by `FORGE_NEMOCHONK_GGUF`; report path via `M3B_REPORT_PATH`; optional `M3B_CONTEXT`/`M3B_KV_K`/`M3B_KV_V` overrides used only for the two bounded probes).
- No decode/generation call exists in the probe; cleanup is `service.unload()` followed by process exit.

## 12. Publication and Hub closeout

- Report: `docs/research/M3B_NEMOCHONK_NATIVE_BRINGUP_AND_READINESS_CONVERGENCE_2026-12-23/README.md`.
- Indexes: `docs/README.md`, `docs/roadmap/DEVELOPMENT_ROADMAP.md`.
- Tracking: RAMforge issue **#33** / Project item `PVTI_lAHOBCifs84BwXpczhUSeiQ` (Done).
- Hub updates: M2 shared item `PVTI_lAHOBCifs84BwXpczhT5-WE` → **Done** (bounded load/context/residency/effective-config/accounting/service-cleanup validated; in-process RSS limit recorded); M3 shared item `PVTI_lAHOBCifs84BwXpczhT5-Yk` → **Done** (native confirmation recorded); M4 shared item `PVTI_lAHOBCifs84BwXpczhT5-bU` → **Done** (provider tokenizer validated + RAMforge integration fixed; no generation claim); shared phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` → **Done** for M1–M4 readiness convergence; Project #6 README updated with this campaign evidence.
- **Manual validation: NOT TESTED. NemoChonk inference/decode/generation: NOT TESTED / NOT AUTHORIZED. N3: NO-GO.**
