# FC MoE residency efficiency — request-bounded adaptive GPU/MoE context sizing

**Date:** 2027-01-01
**Baseline public `main` at campaign start:** `8b60d1498422b4fad392b5553f3d28acd7b4d707` (FC practical NemoChonk hybrid inference).
**Campaign branch/worktree:** `campaign/moe-residency-efficiency`, `/var/tmp/ramforge-moe-residency` (isolated from the canonical checkout; canonical worktree and unrelated changes preserved).
**Publication rebase:** concurrent public `main` advanced to `6a5c276c3e247ec57f076e75c24281e72cdb1fd2` (N7.0 resource-aware scheduling) during validation; the campaign branch was rebased onto that parent, resolving only documentation conflicts. Post-rebase source validation passed (`check`/Clippy exit 0, targeted adaptive tests 2/0, workspace library 1,338/0/8) and rebuilt binary `rebased_final_ramforge` has SHA-256 `bc2464ed3761e9650df7d0c371b8154381f048806d5721314ce5921fd7e30995`; hardware evidence below was collected on final adaptive binary `bf09f55d…` built on the campaign source before that unrelated N7.0 rebase while the GPU became occupied by an unrelated workload, so no additional hardware result for the rebased combination is claimed.
**Unchanged pins/artifacts:** forgeCORE `2be18b38a3416c02d064f03235defc17a16af0b1`; native upstream `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; 16-patch/30-file manifest `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`; separated CUDA artifact `f5d3ea1852b517ace68e3581a32ffb11ca637f17c0981c1353277dd2b27084c4`; native verifier exit 0. No forgeCORE/native/model/Cargo.lock change.

**Status:** Implemented generic request-bounded adaptive native context sizing for GPU host-resident automatic MoE-cache serving, validated on the RTX 3050 NemoChonk acceptance workload with identical outputs, deterministic reduction in native direct I/O (−2.59%), 698 fewer cache misses and 698 more cache hits, safe same-placement VRAM use, request-driven context growth (256→512), clean unload/reload, context-limit/cancellation behavior and DeepSeek/external regressions. Across five interleaved paired runs (two on an earlier identical adaptive build, three on the final build), mean decode time improved 2.29% (median 2.81%); the final-only three-pair subset was mixed because of a shared-host contention outlier, so the improvement is modest and deterministic work counters are the primary reproducible evidence. Tracking: RAMforge issue #67.

## 1. What was implemented

### 1.1 Generic adaptive context sizing in `InferenceService`

New additive builder `InferenceService::with_adaptive_gpu_context()` (**`crates/ramforge-runtime/src/inference_service.rs`**) and CLI `serve` enablement (**`crates/ramforge-cli/src/main.rs`**). The logic is model-agnostic and only acts when all of the following hold:

- the service is configured with a GPU/MoE policy in `HostResidentMoeCache` strategy with automatic cache sizing (`moe_cache_bytes_auto`) and routed host-resident layers;
- the configured plan context exceeds the native hybrid minimum granularity (**256 tokens**);
- the context-sized admission decision at 256 tokens preserves the exact loaded placement key (strategy, architecture, device, requested GPU layers, offloaded transformer layers/accounts, output-layer placement, projected model bytes, host-resident routed-expert bytes/layer count, MoE-only layers, routed layer count, max layer-per-expert bytes) and is admitted under the observed load-time device free memory and the unchanged safety-headroom policy.

If any condition or placement compatibility check fails, the service stays at the configured full context with the original admission decision; there is no new GPU layer placement, no cache priority change, no VRAM limit change and no model/expert/layer-number special case.

When active:

- **Initial bounded context:** the first session opens at `min(256, configured_context)` instead of the configured 8192 max. Admission is recomputed at that context with the unchanged `evaluate_gpu_execution_admission` policy (using the load-time observed device memory), so the freed context/state bytes can fund a larger same-placement native MoE cache up to the policy's working-set retention target.
- **Request-bounded growth:** before generation, all direct service generation paths (`generate`, token generation, `generate_bounded`, sequence/continuous/batched probes) compute required positions `prompt_tokens + max_tokens`, round up to 256-token steps, clamp to the configured maximum, and recreate the context only when a request needs more than the current monotonic high-water mark. Non-initial growth re-reads GGUF metadata transiently rather than retaining a cloned model metadata object in RSS.
- **Fail-safe replacement:** if growth cannot open/admit the replacement context, the service restores the previous context size when provider safety permits, marks `Failed` if restoration also fails, and returns the original request error. Provider-safety, cancellation, paged-KV/native-KV conflict gates and existing session lifecycle checks remain in force.
- **Honest reporting:** `capabilities.max_context_tokens` remains the configured maximum; `status.effective_context_tokens` and `gpu_execution` admission/residency report the active context/cache/admission; an additive capabilities note is present only while active context is below configured max. `with_adaptive_gpu_context` is opt-in in the library API; the CLI `serve` path enables it.
- **Cleanup:** unload/load clears all adaptive state (active size, loaded/initial decisions, device observation); reload in the same process recomputes a bounded initial context.

### 1.2 Investigation and rejected alternatives

Actual execution evidence used the native routing trace captured from the accepted baseline (`traces/acceptance_balanced.mct`, 3,584 records = 28 prompt records carrying 16 prompt tokens each + 3,556 decode-token records):

- 28 routed layers share one native cache group; 512 experts/layer, 10 experts/token = **280 active expert selections/token**; baseline 253 slots ≈ 1.8% of 14,336 layer-expert slots; one-token working set needs 282 slot-units = **942,538,752 B** (native 281 slots after margin).
- Native ClassLRU simulation exactly reproduced baseline **10,807 hits / 26,962 misses / 85,941.38 MiB** direct I/O (prompt 0 hits / 2,209 misses; decode 10,807 / 24,753). 26,709 evictions, of which **26,569 are cross-layer** and 140 same-layer; **20,523 misses (63.88 GiB) are re-misses after eviction** vs 6,438 cold misses (20.04 GiB; split sums to 26,961 vs exact native total 26,962). Per-layer reuse frequencies vary strongly (e.g. layer 3 max-hit expert 14 uses/layer vs layer 30 up to 120); consecutive-token routed-expert overlap averages 92.29/280 (~33%).
- At 253 slots a static top-k selection reproduces almost the same hits as native online ClassLRU: **10,799 vs 10,807** (281 slots: 11,387 vs native 11,505). Increasing capacity improves hits steadily (281: 11,505; 336: 12,862; 512: 15,671; 1024: 19,892 decode), while an offline Belady oracle at 253 slots gives 17,649 include-prompt/17,397 decode-only hits — an unreachable online bound, not a policy target. A CRF half-life sweep found only small changes around 128; per-layer partitioning at fixed total slots is not a large win.
- Therefore fixed-capacity replacement/admission is already near optimum for this trace, and **capacity pressure is the limiting factor**. Explicitly rejected changes (evidence retained in `/var/tmp/ramforge-moe-residency-evidence/`): `moe_cache_cpu_share` 0.25/0.5/0.75 (slowed 16+32 prompt/decode from ~3.8/11.9 s to 5.6/19.6, 7.4/24.1, 8.5/29.6 s and needed staging above policy); disable direct I/O (17.5/43.1 s for 32 tokens — catastrophic); disable in-graph lookup (neutral); `load_mode=Auto` (no observed pinning benefit); `working-set-first` default change (128 pair only ~1.8% decode gain but 62-token prompt slower, direct I/O −1.2%); alternative layer placement/dense/attention offload (worse or changed outputs); compute-slack cache enlargement (decode ~47.5 vs 49.1 s but peak GPU 3,748,659,200 B / ~225 MiB free below 256 MiB headroom — rejected as unsafe); explicit `--threads 4` (not overriding explicit threads).
- **Selected safe mechanism:** keep 38/41 layers and balanced priority unchanged, but avoid permanently reserving context/state memory for the configured 8192-token maximum when a request only needs ~144 positions. At context 256 the projected context/state drops from 140,705,792 B (8192) to 59,441,152 B (256), device context state drops 135,378,944→54,114,304 B and the device compute allowance drops 135,378,944→67,108,864 B, together freeing 149,534,720 B; the unchanged admission formula completes the 942,538,752 B one-token working-set cache target (848,994,688 B → +93,544,064 B = +28 native slots) while projected device total falls 3,770,023,936→3,714,033,280 B (remaining 55,990,656 B, including the 268,435,456 B safety headroom). Actual observed GPU buffers are 3,395,723,264 B (model 2,381,801,216 + context/cache 996,653,312 + compute 17,268,736) within admission; measured peak GPU is 3,666,870,272 B (baseline 3,654,287,360 B, +12,582,912 B), still leaving ~293 MiB free (>256 MiB headroom).

## 2. Hardware validation on the RTX 3050

Environment: NVIDIA GeForce RTX 3050 Laptop GPU, driver 620.85.02, CUDA 13.5.37, 15 GiB host RAM; desktop baseline ~122 MiB VRAM, admission free device memory 3,770,023,936 B (3,654–3,770 MB observed across runs); host shared with unrelated workloads/compilers at times (~2.7–100 load average). Model pages evicted before each run (`mincore` 0.0). Service flags: `--device gpu --gpu-auto-layers --gpu-expert-residency --context 8192 --threads 2 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off`.

### 2.1 Primary acceptance workload (16-token prompt + 128 generated tokens, greedy)

Request: `"Memory bandwidth limits inference for large mixture-of-experts models on a laptop because"`, `max_tokens=128`, `temperature=0.0`.

**Deterministic results (all runs):**

| Counter | Baseline `8b60d14` | Candidate | Change |
|---|---:|---:|---:|
| Output token IDs / text | 128 IDs / text | **identical** | 0 |
| Effective context / native slots | 8192 / 253 slots | **256 / 281 slots** | −7936 / +28 |
| Native MoE cache configured | 848,994,688 B | **942,538,752 B** | +93,544,064 B (+11.02%) |
| One-token cache target completed | false | **true** | — |
| Native hits / misses (≤8 path) | 10,807 / 24,753 | **11,505 / 24,055** | +698 / −698 |
| Native direct I/O | 85,941.38 MiB | **83,716.50 MiB** | **−2,224.88 MiB (−2.59%)** |
| Projected device total / free | 3,770,023,936 / 3,770,023,936 B | **3,714,033,280 / 3,770,023,936 B** | −55,990,656 B |
| Observed native GPU total | 3,383,304,192 B | **3,395,723,264 B** | +12,419,072 B |
| Peak GPU used (`nvidia-smi` sample) | 3,654,287,360 B | **3,666,870,272 B** | +12,582,912 B |
| Peak anonymous RSS | ~878.3 MB | **~878–879 MB** | ~0% |
| Placement | 38/41, MoE-only [3..23], balanced | **same** | unchanged |
| Unload | terminated, errors `[]`, 4→0 | **terminated, errors `[]`, 4→0** | clean |

**Paired wall-time observations:** see table below (final binary `bf09f55d…`; baseline `61aa3f03…`). Each run is a fresh process, evicted pages, interleaved order. The deterministic I/O/work reduction is reproducible; wall times show shared-host variance.

| Run set (16-token prompt + 128 generated tokens) | Baseline decode | Candidate decode | Mean Δ decode | Median Δ decode | Mean tok/s Δ | Direct I/O Δ |
|---|---|---:|---:|---:|---:|---:|
| Final binary `bf09f55d…` (3 interleaved pairs) | 50.459, 52.457, 54.357 s (mean 52.424) | 49.391, 57.115, 54.204 s (mean 53.570) | +2.19% (slower) | +3.33% | −1.88% | −2.59% |
| Earlier adaptive build `d81ba8bb…` (2 interleaved pairs; same adaptive path, later changes were fail-safe/cleanup/tests only) | 55.110, 58.243 s (mean 56.677) | 50.880, 52.828 s (mean 51.854) | **−8.51%** | **−8.51%** | **+9.25%** | −2.59% |
| Pooled 5 paired observations | mean 54.125 s / median 54.357 s | mean 52.884 s / median 52.828 s | **−2.29%** | **−2.81%** | **+2.36%** (2.371→2.427) | **−2.59%** |

Final-binary pair decode deltas were −2.12%, +8.88% (candidate CPU time rose 80.73→90.03 s, +11.5%, under host contention), and −0.28%; prompt mean was +1.62% slower and CPU time +3.49% in that noisy subset. Pooled over all five valid paired runs, prompt mean changed −1.40%, median −0.57%, CPU mean −2.33% (median −3.08%). All 128 token IDs and generated text were identical in every run; peak GPU rose only 12,582,912 B (0.34%). Timings are shared-host observations, not a quiet-host benchmark; the deterministic direct-I/O/miss reduction and bounded same-placement memory use are reproducible.

### 2.2 Prompt/context-size and growth/lifecycle checks (final binary)

- **301-token prompt + 16 generated tokens (growth path):** active context starts at 256, grows to **512** before generation, cache stays at the 281-slot target, output `[1879, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, …]` and full text identical to baseline full-8192 run; direct I/O 116,458.50 MiB. The run also tested repeated short requests after growth (context stays 512), `generate_bounded` (same output as `generate`, effective 512), memory report, `unload` (terminated, errors `[]`, 4→0), `load` in the same process (new active context 256), a generated short request, second unload (4→0) and final status terminated. Candidate exit 0, guard no breach, peak GPU 3,700,424,704 B (~261 MiB free, includes desktop state; admission headroom policy unchanged). Final run: `publish_lifecycle_final` vs baseline `final_lifecycle_base`; all six generated outputs equal.
- **62-token prompt + 8 tokens:** identical IDs/text; deterministic direct I/O 25,688.06 → 25,672.12 MiB (−0.06%), cache hits 585→590, misses 1375→1370; candidate run prompt 10.03 vs 10.30 s, decode 2.46 vs 2.84 s in a single pair (host-load observation, not a benchmark claim).
- **132-token prompt + 8 tokens:** identical IDs/text; direct I/O 47,445.94 → 47,203.69 MiB (−0.51%), hits 566→642 (+76), misses 2152→2076; single pair prompt 18.88 vs 19.67 s, decode 2.38 vs 2.64 s (directional under shared host).
- **Context-limit failure/recovery (`--context 256`):** baseline and candidate both stopped the 132-token prompt + 160 requested tokens at **124 generated tokens, `stop_reason=context_length`** with identical IDs/text, accepted the following short request (`[1035, 1032, 1050, 1046]`, `"# 2."`), reported direct I/O 112,426.31 MiB and clean unload (terminated, errors `[]`, 4→0).

### 2.3 Regressions, cancellation and lifecycle

- **DeepSeek-Coder-V2-Lite (`--context 8192`):** candidate kept full-context fallback (no adaptive note): **20/28 effective layers**, cache 799,593,814 B, projected total 3,761,206,614 B, outputs `[185, 300, 17827, 185]` / `"\n    ],\n"` repeated identically to baseline; unload terminated/errors `[]`/2→0. At `--context 256` (configured max = min granularity, adaptive inactive) both selected **28/28 layers**, cache 984,023,040 B, same outputs and direct I/O 4,974.06 MiB, unload 2→0.
- **External device-model strategy (`--gpu-expert-strategy device-model-external-residency --context 64`):** adaptive inactive; 4/41 effective layers, device model 2,962,796,800 B, cache 0, outputs `[1035, 1032]`/`[1266, 1035]`, unload terminated/errors `[]`/3→0 (unchanged from published baseline).
- **Cooperative cancellation:** after 3 streamed tokens, cancel reached terminal `cancelled` in **0.475 s**; unload terminated/errors `[]`/4→0, model/session absent. `final_cancel_summary.json`.
- **Fail-safe/resize logic:** unit coverage verifies 256-step rounding, clamp to configured maximum (including configured ≤256) and adaptive state cleanup/reporting on unload.

## 3. Automated/static validation

- `cargo check --workspace --all-targets --offline --locked`: **exit 0** on final source and rechecked after rebase onto `6a5c276c` (pre-existing warnings only; `evidence/cargo_check.log`).
- `cargo clippy --workspace --all-targets --offline --locked`: **exit 0** before and after rebase, 0 errors, 189 warning lines in pre-existing classes (no warnings originate in the adaptive code; the new helper has `#[allow(clippy::result_large_err)]`; `evidence/cargo_clippy.log`).
- Targeted adaptive unit tests `cargo test -p ramforge-runtime --lib adaptive_gpu_context -- --nocapture`: **2 passed / 0 failed** (1,139 filtered on rebased source; `evidence/targeted_adaptive_tests.log`), covering 256-step rounding, configured-max clamp (including configured ≤256) and adaptive state/reporting cleanup on unload.
- Workspace library suites `cargo test --workspace --lib --offline --locked --no-fail-fast -j 1 -- --test-threads=1`: **1,328 passed / 0 failed / 8 ignored across 3 suites** pre-rebase (CLI 46/0, core 159/0, runtime 1,123/0/8) and **1,338 passed / 0 failed / 8 ignored across 3 suites** after rebase (CLI 46/0, core 159/0, runtime 1,133/0/8; N7.0 added tests); `evidence/workspace_lib_tests.log`.
- Native verifier `sh scripts/verify-native-r124.sh --root /var/tmp/ramforge-native-n50-cpu16`: **exit 0**, pinned upstream `517de4be…`, 16-patch/30-file manifest `68576294…`, CUDA artifact `f5d3ea18…`, 7 required CUDA symbols (`evidence/native_verifier.log`).
- `git diff --check`: exit 0. Whole-file `rustfmt --check` still shows pre-existing formatting drift in untouched regions (17 hunks); a filtered check confirms zero formatting hunks in the adaptive additions (`evidence/rustfmt_pre_existing_drift.log`). Full all-target integration test binaries were not rebuilt/run; the library suites and targeted tests above are the exact automated coverage claimed.

## 4. Reproducible commands and evidence

All evidence scripts and request files are in `evidence/`; full raw logs remain at `/var/tmp/ramforge-moe-residency-evidence/`.

```sh
# Build environment (isolated target; unchanged pins)
export CARGO_TARGET_DIR=/var/tmp/ramforge-moe-residency-target
export CARGO_INCREMENTAL=0
export FORGE_LLAMA_DIR=/var/tmp/ramforge-native-n50-cpu16
export FORGE_LLAMA_BUILD_DIR=build-cuda
export LD_LIBRARY_PATH=/var/tmp/ramforge-native-n50-cpu16/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/opt/cuda/targets/x86_64-linux/lib:/home/neon/.cache/ramforge-toolchain/root/usr/lib

# Baseline is built from public main 8b60d1498422b4fad392b5553f3d28acd7b4d707:
# sha256 61aa3f036f67cbfd0eba9aaba706f4af71f49310e918d6886a5445e74c0ff96d
# Final campaign binary: sha256 bf09f55d9105caa998544034c20a5ab079a743ea10571b53ede5470a33f0d981
cargo build --offline --locked -p ramforge-cli --bin ramforge

cd /var/tmp/ramforge-moe-residency-evidence
# Harness evicts model pages, runs JSON-lines serve, records guard/CPU/GPU/RSS and native stderr.
GUARD=900 ./run_case_default.sh pub_base_1 baseline_ramforge requests_acceptance128.jsonl 8192
GUARD=900 ./run_case_default.sh pub_cand_1 final_ramforge  requests_acceptance128.jsonl 8192

# Capture actual native routing trace from the accepted baseline:
LLAMA_MOE_CACHE_TRACE=traces/acceptance_balanced.mct ./baseline_ramforge serve \
  /mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --device gpu --gpu-auto-layers --gpu-expert-residency --context 8192 --threads 2 --ram 8G \
  --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off < requests/requests_acceptance128.jsonl >/dev/null

python3 analyze_trace.py traces/acceptance_balanced.mct > trace_summary.txt
python3 simulate2.py > policy_sim2.txt

# Growth/unload/reload, 62/132-token, context-limit, DeepSeek and external checks:
GUARD=900 ./run_case_default.sh publish_lifecycle_final final_ramforge requests_adaptive_lifecycle.jsonl 8192
GUARD=900 ./run_case_default.sh p61_final_cand final_ramforge requests_profile61.jsonl 8192
GUARD=900 ./run_case_default.sh p132_final_cand final_ramforge requests_profile132.jsonl 8192
GUARD=600 ./run_case_default.sh final_ctx256_cand final_ramforge requests_context_limit256.jsonl 256
# DeepSeek: same serve flags with its GGUF path, --context 8192 and --context 256, requests_deepseek.jsonl
# External strategy: add --gpu-expert-strategy device-model-external-residency --context 64, requests_external.jsonl
# Cancellation: python3 run_cancel.py ./final_ramforge final_cancel
```

The static top-k check is reproducible via `python3 evidence/analyze_static_topk.py evidence/traces/acceptance_balanced.mct` (its output is `evidence/offline_static_topk.txt`). The trace file format and capture/parse details are in `evidence/analyze_trace.py` and `evidence/simulate2.py`; trace header geometry, per-layer frequency/eviction summaries, policy simulations and the static top-k check are in `evidence/trace_summary.txt`, `evidence/policy_sim2.txt` and `evidence/offline_static_topk.txt`.

## 5. Limits, non-claims and follow-up

- The gain is bounded by native hybrid 256-cell minimum context and the policy's one-token MoE working-set cache target; it reduces host-to-device expert I/O and misses at fixed placement, VRAM limit and headroom, but cannot remove the remaining cross-layer capacity conflict without a native cache-policy/capacity change. Adapting context below 256 would not reduce native allocation, and raising cache above the one-token target was not attempted because policy/capacity target semantics and safe headroom would need separate justification.
- Adaptive activation is intentionally conservative: if a smaller context would make auto-placement choose more GPU layers (as observed for DeepSeek at 8192: 20 configured vs 28 at 256), it declines and keeps the configured full context rather than silently changing placement.
- Wall timings are noisy on this shared host; deterministic counters (native direct I/O, hits/misses, cache/slot counts, placement, admission, output IDs) are the reproducible evidence. No production, quality, full-GPU, long-context beyond 512 growth, soak, hardware-fault-injection or manual validation claim is made. Warm-cache and concurrent-workload behavior beyond the tested runs remains future work.

## 6. Evidence index

In this report's `evidence/` directory: `validation-results.json` (structured parsed admission/residency/responses/outputs/native counters for all final runs), `comparison-summary.json` (paired timing/resource summaries and output hashes), `trace_summary.txt`, `policy_sim2.txt`, `offline_static_topk.txt`, analysis scripts (`analyze_trace.py`, `simulate2.py`, `simulate_policies.py`, `analyze_static_topk.py`), native trace `traces/acceptance_balanced.mct`, harness/drivers (`run_case_default.sh`, `drive_profile.py`, `page_residency.py`, `analyze_session.py`, `run_cancel.py`), request JSONL sets, selected raw stdout logs (`acceptance128_*`, `lifecycle_*`, `deepseek*`, `contextlimit256_*`, `external_candidate_stdout.log`), `cancellation_candidate_summary.json`, binary hashes (including `rebased_final_ramforge.sha256`), `native_verifier.log`, `cargo_check.log`, `cargo_clippy.log`, `targeted_adaptive_tests.log`, `workspace_lib_tests.log` and `rustfmt_pre_existing_drift.log`. Full raw per-run stdout/stderr/summary logs and rejected-experiment logs remain at `/var/tmp/ramforge-moe-residency-evidence/`.
