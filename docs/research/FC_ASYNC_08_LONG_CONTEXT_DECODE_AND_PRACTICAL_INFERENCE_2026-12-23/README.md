# FC-ASYNC-08 — Long-context MoE decode and practical inference on NemoChonk

**Date:** 2026-12-23
**RAMforge baseline:** requested FC-ASYNC-07 baseline `339419b219b5e9a9ba3024c3dfc7f365ac0cffe0`; public `main` had advanced via concurrent N3.4 to `91187d7edac37ee68b14cbde58583e12da308327` (both FC-ASYNC-07 and N3.4 preserved; branch `campaign/fc-async-08-long-context-inference` is based on `91187d7`). FC-ASYNC-08 code commit `f0c5e4f4525f8b18df617e1fad65774b66456d84`; documentation/evidence commit is this commit (public `main` fast-forward target).
**forgeCORE / native pins (unchanged):** forgeCORE `fce6ffce74214aef90be996d4854395aaf85ca02`; upstream native b13531 `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c` (14 patches / 30 files); CUDA artifact `libggml-cuda.so.1.3.0` SHA-256 `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`; `scripts/verify-native-r124.sh --skip-cuda` exit 0. No native or provider change in FC-ASYNC-08.
**Target:** `/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (2 shards, 53,382,844,864 B, `nemochonk`, 40 layers, 512 experts top-10, MXFP4 routed experts), read-only; sizes/mtimes/SHA-256 unchanged (49,524,185,280 B / 3,858,659,584 B; hashes `acaa1922...` / `c874ab8b...`).
**Regression:** DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M (10,364,416,768 B, `deepseek2`, 27 layers, 64 experts).
**Hardware:** RTX 3050 Laptop GPU (4,096 MiB; 3,845,718,016 B observed free at admission when no other GPU work), Intel i5-11400H, 15 GiB host RAM. Final debug CLI binary SHA-256 `a8bf9d7ba40f9232096755e0eae1520c06c1f00011228545e20d3fb77fd53ad8`.

**Result (implemented + tested + hardware-validated long-context prefill and decode):** Long-context inference is demonstrated, not merely admitted. On the target, a **532-token real prompt** was prefilled at **context 8,192** and followed by **16 generated tokens** (`stop_reason=max_tokens`, coherent continuation), with clean unload and bounded resources. The final-binary run used the existing generic host-resident MoE path with an explicit **1,024 MiB native MoE cache budget** (`--gpu-moe-cache-mib 1024`), which auto-selected **17/41 GPU layers** (16 transformer + output; 11 host-resident routed layers, 320 native cache slots ≈2.9 tokens) instead of the default 256 MiB cache's 13 layers / 79 slots. Observed native GPU total was **3,521,282,560 B** within the admitted projection; guard peak GPU used was **3,785,359,360 B** (minimum free 509,607,936 B); host peak anonymous was **955,162,624 B** below the 1,227,016,192 B host requirement; unload released all four mappings with `errors=[]`.

Progressive checks succeeded: a 132-token prompt + 8 decode tokens gave identical greedy IDs/text in two same-process requests and in a fresh process (see exact runs in §3). A separate 697-token prompt prefilled successfully but produced zero tokens because the first sampled token was EOS (`stop_reason=eos`); that prefill-only outcome is recorded separately and **not** counted as successful long-context decode. Context exhaustion was exercised: a 252-token prompt + 4 generated tokens filled the 256-cell boundary and stopped with `stop_reason=context_length`.

FC-ASYNC-08 also enables **generic GPU sampling** (`temperature`, `top_k`, `top_p`, finite/non-negative/range validated) through the existing checked `Sampler`, preserving greedy at temperature 0 and rejecting non-finite logits. Hardware validation: greedy and `temperature=1.0, top_k=1` produced identical deterministic IDs; `temperature=0.8, top_k=32, top_p=0.95` produced valid varied continuations; negative temperature was rejected as a configuration error while the loaded service remained usable and subsequent greedy output matched baseline. No seed field was added to the service API; service sampling is not claimed reproducible (the sampler's seeded unit API remains tested).

## 1. Investigation: complete long-context path and measured limits

### 1.1 Requested/effective context, tokenization and prompt length

- `serve --context 8192` reported `effective_context_tokens=8192`; the generation gate accepts prompts strictly below the planned/native context. Text prompts use the provider-native `tekken-num3` tokenizer; `done.stats.prompt_tokens` reports the actual tokenized length. Tested prompt lengths: 132 (585 chars repeated prose), 242 (1,080 chars), 252 (1,125 chars), 532 (3,336 chars diverse technical prose ending with a continuation cue), and 697 (4,356 chars diverse prose). No truncation or silent clamp occurred.
- The 256-token minimum seen earlier remains native padding, not a cap; request 300 previously read back as effective 512. The 8,192-context run allocated 8,192 context cells.

### 1.2 Prefill batching and native graph execution

- With `--batch 8 --ubatch 8` and the 1,024 MiB cache budget, the FC-ASYNC-07-derived `max_prefill_ubatch_tokens` became **8** (inside native `max_in_graph=8`) because the larger cache raises the conservative slot lower bound enough for 8 tokens (`min(8*10,512) <= slots`). `ForgeCoreSession::decode_tokens` split the 532-token prompt into contiguous 8-token batches (last batch 4) at monotonically increasing positions; native `llama_decode` processed each batch and the final batch returned logits for decode. No batch abort, position error or truncation occurred.
- Cache budget tradeoff (generic policy `--gpu-moe-cache-mib`, no model-name logic): default 256 MiB on the target gives 13 GPU layers, 79 slots (~1.0 token worth), `max_prefill_ubatch_tokens=7`, observed GPU total 2,327,500,928 B at context 256; 1,024 MiB gives 17 GPU layers, 320 slots (~2.9 tokens worth), `max_prefill_ubatch_tokens=8`, observed GPU total 3,521,282,560 B at context 8,192. Explicit budget is user-selected because it trades VRAM headroom for cache capacity and GPU layer count; no automatic tuning was added.

### 1.3 KV/state allocation, placement and accuracy across prefill/decode

With 17 GPU layers (transformer layers 24–39 + output), the validated hybrid state splits by layer: **3 attention layers** (layers 27, 32, 36; K/V F16, dim 256, 1 KV head), **3 indexer layers** (K-only dim 128), and **13 recurrent SSM layers** live in GPU state; **5 attention** (3, 7, 12, 17, 22), **5 indexer**, and **19 recurrent** layers live in CPU state. At context 8,192 the metadata full estimate is **140,705,792 B** (attention KV 67,108,864 + indexer 16,777,216 + recurrent 56,819,712; 8,192 padded cells). Admission reported device state estimate 54,540,288 B and host state estimate 86,165,504 B.

Observed native buffers after load and again after the 532-token prefill + 16-token decode were unchanged: GPU context **1,127,430,400 B** = native MoE cache bank (~1,072,912,640 B; native log `1023.19 MiB`) + device state (~54,517,760 B); CPU context **86,188,032 B**. Device + CPU state reconciles with the metadata estimate within native tensor alignment (~16 KiB). GPU compute buffer was 11,331,072 B after load and 12,050,944 B in the long running context (native growth), well below the admission compute allowance `max(64 MiB, device_state)`. Native `within_admission=true` held; no state growth beyond reserved buffers or placement mismatch occurred.

### 1.4 MoE cache activity, direct I/O and timing envelope

- Final-binary 532-token run: **10,719 hits / 21,733 misses (33.03%)**, **69,273.94 MiB** direct-I/O uploads over 458.4 s (prefill 431.28 s + decode 19.45 s), ≈151 MiB/s effective direct-I/O throughput; storage counters report ~898.2 GB read because of direct-I/O/paging accounting and repeated expert reads. An earlier run of the same prompt on the pre-sampling baseline binary (`84d99e93...`) produced the same prompt/generated counts, the same 16 token IDs and text, 33.03% cache rate and 69,273.94 MiB direct I/O, with prefill 445.40 s + decode 12.84 s. Timing variation is direct-I/O/page-cache dependent; this is not a performance claim.
- The 532-token prompt is diverse prose, so cache reuse is low compared with repeated-prose tests: ~0.81 s/prompt token and ~1.22 s/decode token in the final run. The 132-token repeated-prose prompt took 44–67 s prefill and 3.85–6.2 s for 8 decode tokens across runs. The 697-token prefill took 510.17 s, 32.78% hit rate, 86,990.06 MiB direct I/O.
- Resource peaks during the final 532-token run: guard peak anonymous **955,162,624 B** (host requirement 1,227,016,192 B), GPU max used **3,785,359,360 B**, minimum GPU free **509,607,936 B** on a 4,096 MiB card whose guard baseline includes desktop GPU use. No OOM, eviction error, timeout or guard breach occurred.

### 1.5 Stop conditions, token accounting, repeated requests, context exhaustion

- **EOS / zero generated tokens:** the 697-token run completed prefill (`prompt_processing_ns=510,172,071,444`) and sampled EOS as its first token → `generated_tokens=0`, empty text, `stop_reason=eos`. This is reported separately from successful prefill+decode evidence.
- **Max tokens:** 132/8 and 532/16 runs ended `max_tokens` with exact token/text counts; greedy repeats were identical.
- **Repeated requests and reset:** two 132-token greedy requests in one loaded final-binary process produced identical 8-token IDs `[1879,15327,47938,142486,148678,2584,1327,58479]` / text `" The quick brown fox jumps over the lazy"` (prefill 44.28 s then 66.95 s, decode 4.51 s then 3.85 s; each request performs a full KV reset and re-prefill, MoE cache persists in the process). A fresh final-binary process reproduced the same IDs/text (prefill 52.25 s, decode 5.86 s). A `[1]` greedy request in the same process matched the FC-ASYNC-07 reference `[1035,1032,1050,1046,1344,118969,27530,1268]`.
- **Context exhaustion:** `--context 256`, 252-token prompt, `max_tokens=8` generated exactly 4 tokens `[1879,15327,47938,142486]` (`" The quick brown fox"`), `stop_reason=context_length`, prompt+generated=256; no crash/truncation. An earlier 242-token prompt generated all 8 tokens (242+8=250<256, `stop_reason=max_tokens`), confirming the boundary.
- **Cleanup:** all listed successful runs unloaded `state_after=terminated`, `errors=[]`, mappings released (4→0 for target, 2→0 for DeepSeek, 3→0 for external strategy), no leftover process.

### 1.6 Sampling assessment (implemented)

The GPU generation gate validates and accepts `temperature` (finite, non-negative), `top_k` (at least 1 when supplied) and `top_p` (finite in (0,1]); invalid requests fail before decode with typed `configuration` error. Generation uses checked `Sampler::sample_checked`, which rejects NaN/±Inf logits and preserves greedy argmax at temperature 0. Both text-prompt (`GenerationOptions`) and explicit-token (`TokenGenerationOptions`) service paths share the gate. `ServiceCapabilities` notes and `ExecutionPolicyReport` placement notes now describe bounded batch/ubatch and sampling. Service transport has no seed field; reproducible seeded sampling remains a sampler API capability, not claimed for `serve`.

## 2. Implemented changes

- `crates/ramforge-runtime/src/inference_service.rs`: validate and accept generic GPU temperature/top-k/top-p sampling; finite-logit checks, greedy behavior, admission and prompt/context bounds preserved; tests updated for valid sampled configuration and invalid temperature/top-k/top-p rejection.
- `crates/ramforge-runtime/src/execution_policy.rs`: strategy placement notes updated for sampling and geometry-bounded batch/ubatch on host-resident MoE.
- No changes to native/forgeCORE, admission formulas, placement policy, expert strategies, cache solver or unsupported paths; no multi-sequence, continuous batching, speculative decoding, prefix reuse or overlap introduced.

## 3. Hardware validation matrix (final binary unless noted)

| Run | Config | Prompt → generated | Stop | Key resources / guard |
|---|---|---|---:|---|
| Primary long-context | RTX 3050 context 8192, cache 1024 MiB, 17 layers, batch/ubatch 8, f16, flash off | 532 → 16 | max_tokens | prefill 431.28 s, decode 19.45 s; observed GPU 3,521,282,560 B; peak GPU 3,785,359,360 B / min free 509,607,936 B; peak anon 955,162,624 B < host req 1,227,016,192 B; guard exit 0; unload 4→0, errors none |
| Same 532 prompt (baseline pre-sampling binary) | same | 532 → 16 | max_tokens | identical 16 IDs/text; prefill 445.40 s + decode 12.84 s; guard exit 0, peak anon 955,277,312 B; clean unload |
| Repeated 132 (same process, final) | context 8192, cache 1024, batch 8 | 132 → 8 twice + `[1]` → 8 | max_tokens | identical IDs/text across repeats; guard exit 0; peak anon 954,966,016 B; GPU total 3,521,282,560 B; unload 4→0 |
| Fresh 132 (fresh process, final) | same | 132 → 8 | max_tokens | identical IDs/text; guard exit 0; peak anon 954,998,784 B; unload 4→0 |
| Context exhaustion (final) | context 256, cache 1024, 17 layers, batch 8 | 252 → 4 | context_length | 252+4=256; guard exit 0; peak anon 903,577,600 B; GPU max 3,681,550,336 B / min free 613,416,960 B; unload 4→0 |
| Boundary non-exhaustion (final) | context 256, cache 1024 | 242 → 8 | max_tokens | 242+8=250<256; guard exit 0, peak anon 903,749,632 B; clean unload |
| Prefill-only EOS (not decode success) | context 4096, cache 1024, 17 layers, batch 8 | 697 → 0 | eos | prefill 510.17 s; guard exit 0, peak anon 919,674,880 B; clean unload |
| Sampling (final) | context 2048, cache 1024, 17 layers, batch 8 | 1 → 8 ×5 valid requests | max_tokens | greedy = top_k1 deterministic; sampled varied; invalid temp rejected/recovered; guard exit 0, peak anon 895,700,992 B; unload 4→0 |
| DeepSeek regression (final) | context 256, default cache 256, batch 1 | 1 → 4 twice | max_tokens | 8/28 layers, GPU 582,734,336 B within; deterministic repeat; guard exit 0, peak anon 408,346,624 B; unload 2→0 |
| External-device strategy (final) | context 64, external strategy, batch 1 | 1→2 and text 7→2 | max_tokens | 4/41 layers, GPU 2,970,164,224 B within; 200/200 provider jobs, 10 groups, 0 failures, native consume 200, copied 0, 280/280 demand successes, zero outstanding, last_error null; outputs match reference; guard exit 0, peak anon 1,160,613,888 B; unload 3→0 |
| Default host cache regression + text sampling (final) | context 64, cache 256, batch 1 | 1→2 greedy; text 12→6 sampled | max_tokens | 13 layers, GPU 2,327,500,928 B within; `[1035,1032]`; sampled `[1049,1010,2599,15327,47938,142486]`; guard exit 0, peak anon 886,243,328 B; unload 4→0 |

The 1,024 MiB cache configuration was also load-tested at contexts 2,048/4,096/8,192/16,384: 17 layers at 2,048–8,192 (admission remaining 23,670,144 / 15,805,824 / 77,184 B) and auto 16 layers at 16,384 (remaining 57,135,616 B), all admitted/within admission/guard exit 0. The 8,192 candidate is memory-tight but admitted and bounded; the guard peak GPU used (3.785 GB) and minimum free (0.51 GB) are recorded rather than hidden.

## 4. Automated validation

- **Implemented and tested:** `runtime_lib_tests.log` and `runtime_lib_tests_second.log`: each **1,062 passed / 1 failed / 4 ignored**, sole failure the known unrelated N3.2 VmSwap flake below; isolated VmSwap test rerun passed 1/0; `sampling_tests.log` 7/0; `execution_policy_tests.log` 1/0; generic GPU sampling-gate test passed. Targeted sampling/GPU gate tests pass; the lib target is reported as not fully passing under current host swap pressure.
- **Full CUDA-linked workspace:** `cargo test --workspace --offline --locked --no-fail-fast -- --test-threads=1` (allocator-trim env): **1,373 passed / 1 failed / 153 ignored**; the only failure is the pre-existing unrelated `runtime_measurement::tests::snapshot_keeps_unknown_distinct_from_zero` VmSwap assertion (observed own process `VmSwap=144,711,680 B` vs expected 0; second lib-only rerun 1,062 passed / 1 failed / 4 ignored, same test; isolated rerun passed 1/0). Thus the full workspace run is explicitly **not fully passing**; all non-VmSwap tests passed (1,373 + 1 = 1,374 non-ignored, matching the N3.4 baseline count).
- **Known unrelated N3.2 VmSwap assertion:** `runtime_measurement::tests::snapshot_keeps_unknown_distinct_from_zero` reads `/proc/self/status:VmSwap` and asserts it equals 0. Under host swap pressure (system SwapFree ~1.7 GiB of 15.4 GiB during this campaign; the test binary's own `VmSwap` was observed non-zero, e.g. 117,559,296 B and 149,811,200 B in full-suite runs), that environment-dependent assumption fails; isolated reruns pass and `runtime_measurement.rs` was not modified. This is classified as pre-existing environment-sensitive test instability, not an FC-ASYNC-08 regression, and is never counted as a fully passing workspace run or silently excluded.
- **Checks:** `cargo check --workspace --all-targets --offline --locked` exit 0 (Finished; 5 pre-existing warning lines, no errors); `cargo clippy --workspace --all-targets --offline --locked` exit 0 (pre-existing warning classes only; full log in evidence); scoped `rustfmt --edition 2021 --check` on changed files exit 0; `git diff --check` clean; native verifier exit 0; provider/native/artifact unchanged.
- **Manual validation:** **NOT TESTED**. No quality, performance/benchmark, production, automatic cache tuning, seeded-service sampling, partial-prefix-reuse, multi-sequence/continuous/speculative/overlap or beyond-tested-context claim.

## 5. Reproduction checklist

1. Verify public baseline/code/docs commits and unchanged provider/native pins/artifact; run native verifier.
2. Build CUDA-linked `ramforge` and match binary SHA `a8bf9d7ba40f9232096755e0eae1520c06c1f00011228545e20d3fb77fd53ad8`.
3. Run the `serve` commands in §3/evidence requests with the guard; verify actual prompt/generated counts, stop reasons, memory/cache stats and unload.
4. Re-run workspace tests/check/clippy and classify any VmSwap failure per §4.

## 6. Evidence files

Repository `evidence/`: guard `serve_guard_gpu.py`, extractor `extract_run.py`, `summarize_fc_async08.py`, `run_summary_final.json`, request JSONL and prompt files, per-run `*_stdout.log`/`*_summary.json`/`*_extract.json`, `native_cache_and_memory_stats.txt`, binary SHA, native verifier, check/clippy/build/workspace/runtime logs. Full raw logs: `/var/tmp/fc-async08-evidence/` and `/home/neon/Documents/CODE LOCAL/forge/fc-async-08-evidence/`.
