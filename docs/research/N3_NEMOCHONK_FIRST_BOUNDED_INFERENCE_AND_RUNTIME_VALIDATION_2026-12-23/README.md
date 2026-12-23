# N3 — NemoChonk first bounded CPU inference and runtime validation

**Date:** 2026-12-23
**Repository baseline:** RAMforge `554df8df682996537be3f46eca28b86979eca5d8` + N3 activation changes in this commit series (N4 baseline `05d88bc` advanced by concurrent committed FC-ASYNC-02 adoption `576991f` / `1f6f6cd` / `554df8d`).
**Provider / native baseline:** forgeCORE `692d6003f1ef6461106a968399090fa7bff758fb` (current main pin; N4's `8fe14e3` was superseded by the committed FC-ASYNC-02 adoption) and native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c` (14 patches / 30 files). `scripts/verify-native-r124.sh --skip-cuda` exited 0 before and after the official runs; N3 made no forgeCORE, provider API, native, patch, upstream or target-artifact change.
**Target artifact:** `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (2 shards, 53,382,844,864 bytes, `nemochonk`, 1,048 tensors, `tekken-num3`), read-only; both SHA-256/sizes/mtimes unchanged before and after.
**Scope:** explicitly authorized, narrowly scoped N3 first-inference path only: CPU-only, GPU layers 0, `mmap-no-prefetch`, no repacking, default bounded CPU policy, requested context 64, batch 1, ubatch 1, one sequence, two threads, F16/F16 KV, greedy sampling, max two generated tokens per run, max eight prompt tokens, explicit target/fingerprint authorization required. No long prompt/generation, sampling sweeps, throughput/performance claim, CUDA, multi-sequence, provider/native edit, or production-readiness claim.
**Result:** the explicit-token path and the separate text-prompt/streaming path both completed one prompt decode + one greedy continuation decode in two fresh contexts, returned exact-length finite logits for every decode, advanced token state at the expected positions, produced identical token IDs and identical full-vector logit checksums across repeats, matched streaming/non-streaming/provider decode text, stayed inside the bounded memory/residency limits, and unloaded/terminated with zero mappings and no leftover process. **N3 minimal first-inference evidence is Hardware-validated at this two-token scope; generic NemoChonk inference remains fail-closed / not promoted, production readiness is not claimed, and the remaining limits in §8 apply.**

**Evidence classes used in this report:**

- **Implemented** — RAMforge source/test code changed and compiled.
- **Tested** — automated tests on synthetic/fixture inputs passed.
- **Hardware-validated** — executed against the actual target artifact on the available CPU host through the bounded path.
- **Partially validated** — only part of the claimed lifecycle/behavior was observed or attribution is indirect.
- **Untested** — not executed.
- **Unsupported** — no validated capability exists at this baseline.
- **Inconclusive** — evidence is insufficient or ambiguous.

## 1. Executive decision report

1. **What was executed and what did it establish?**
   - One explicit-token bounded CPU experiment (`--prompt-tokens 1`, `--max-tokens 2`, `--repeat-determinism`): prompt decode at position 0 returned 262,144 finite logits; greedy token `1035` (`"#"`); continuation decode at position 1 returned 262,144 finite logits; greedy token `1032` (`" "`). A second fresh context repeated the identical token IDs `[1035, 1032]` and identical full-vector logit checksums.
   - One separate text-prompt/streaming experiment (`--prompt "café naïve — résumé"`, 7 provider-native `tekken-num3` prompt tokens matching the N4 tokenizer matrix, `--max-tokens 2`, `--repeat-determinism`): prompt decode and continuation decode returned 262,144 finite logits each; greedy tokens `[1266, 1035]` decoded to `"\n\n#"`; streaming pieces `["\n\n", "#"]` concatenated exactly to `report.text`, which equaled non-streaming provider decode of the generated token IDs; the fresh-context repeat produced identical token IDs and identical logit checksums.
   - Both experiments passed bounded admission (`outcome=admitted`, `unknowns=[]`), loaded all 1,048 tensors host+file-backed (53,363,567,164 bytes), created ready contexts with requested 64 → effective 256 cells, batch 1, ubatch 1, sequence 1, threads 2, observed native context bytes 59,441,152 and compute 2,095,840, stayed below the admitted anonymous allowance, and unloaded to `terminated` with mappings `2 → 0` and no errors.
2. **How was N3 activated without weakening the general gate?**
   - A production runtime module `n3_experiment` plus an explicit `InferenceService::authorize_n3_bounded_cpu_experiment` method validates an exact target-scoped authorization (architecture `nemochonk`, exact model fingerprint, validated hybrid layout, default bounded CPU policy, CPU-only/0 GPU layers/no-prefetch/no-repack, context/batch/ubatch/sequence/threads/F16/F16/flash-auto configuration, and input mode/max tokens/max prompt tokens). Ordinary `ensure_inference_execution_supported` and all generic service/CLI inference paths remain fail-closed for `nemochonk`; the activation is only reachable through the explicit authorization API and the explicit `ramforge n3-experiment --confirm-bounded-cpu-n3` production CLI entrypoint.
3. **What RAMforge defects were found and fixed?**
   - **Pre-cancelled generation still decoded the prompt.** `generate_with_prompt_tokens` checked cancellation only inside the token-sampling loop after the prompt decode/KV mutation. Added an early cancellation check after the generation gate and before prefix/KV mutation or native decode; a pre-cancelled request now returns `ServiceError::Cancelled` with state still `Ready`. Extended the real-fixture cancellation test to cover pre-cancel, out-of-range explicit token rejection before native decode, and successful generation afterward.
   - **N3 runner success was too permissive.** Tightened `N3ExperimentRun.success` to require `generated_tokens == request.max_tokens`, `stop_reason == "max_tokens"`, exactly `max_tokens` decode observations, and finite non-empty logits for every observation. This prevents a false success if EOS or a missing continuation shortens a run.
   - **External wrapper total-RSS guard conflated file-backed model pages with anonymous memory** during a pre-official attempt (killed at 2.34 GB VmRSS while anonymous RSS was 680 MB and host available memory was >9 GB, with 1.66 GB of read-only mapped model pages). The wrapper was corrected to enforce the designed guards (available host <512 MiB, anonymous RSS >90% of admitted anonymous requirement, 180 s timeout) and to record total/file-backed RSS separately as observation only. That aborted run produced no report/tokens and is preserved in the pre-baseline audit directory.
4. **What is the readiness/claim boundary?**
   - **Hardware-validated at bounded scope:** prompt decode, continuation decode, finite-logit exact-length output, greedy token progression, provider-native text-prompt/streaming equality, fixed-config fresh-context repeatability, decode-time resource observation, unload/process cleanup.
   - **Implemented + Tested (fixture):** target-scoped authorization/gates, request/config validation, out-of-range token rejection before decode, pre-cancelled request without native decode/residue, resource guard behavior.
   - **Not established / out of scope:** production readiness, model quality, broad numerical determinism, long context/long generation, multi-sequence serving, throughput/performance, CUDA/GPU, allocator trimming, provider decode-time per-buffer delta, general re-enablement of `nemochonk` inference. The capability registry still reports `nemochonk` inference execution as not validated (generic gates remain closed); promotion is a separate reviewed decision.

## 2. Authorization, baseline and integrity

### 2.1 Explicit target-scoped activation mechanism (Implemented)

- `crates/ramforge-runtime/src/n3_experiment.rs` (exported from `ramforge_runtime`) defines:
  - `N3ExperimentAuthorization` (`schema_version`, `experiment_id`, exact `target_model_fingerprint`, `input_mode`, `max_generated_tokens` 1..=2, `max_prompt_tokens` 1..=8);
  - `N3ExperimentInputMode::{ExplicitTokens, TextPromptStreaming}`;
  - `validate_n3_activation(&RuntimePlan, Option<&BoundedCpuPolicy>, &N3ExperimentAuthorization)` — exact architecture/fingerprint, strict `HybridStateLayout` metadata validation, validated metadata/model-load/context/tokenizer capability stages, inference stage still not promoted, default bounded policy, CPU-only/0 GPU layers, `mmap-no-prefetch`, no repacking, offload flags false, context 64 / batch 1 / ubatch 1 / sequence 1 / kv_unified false, threads 2/2, F16/F16, flash auto;
  - `N3ExperimentRequest` mode-specific validation (explicit tokens only vs text prompt only, 1..=8 prompt tokens, 1..=2 generated tokens);
  - resource snapshot/guard (`check_n3_resource_guard`): host available memory <512 MiB or anonymous RSS >90% of admitted anonymous requirement stops; file-backed mapped residency is tracked separately; stage snapshots include process RSS/PSS/anonymity/file, host memory, mapping residency and native memory breakdown;
  - `run_n3_bounded_cpu_experiment`: re-validates request/authorization before load, loads/creates context via the public service methods, captures stage snapshots, records per-decode observations (signature hashes, logits length/finite check/argmin/max/argmax/checksum, timing, process/native memory), updates `generation`/stream/non-stream consistency, optionally repeats in a fresh context, unloads with report, verifies unload/mapping state, and sets success only on complete consistency.
- `InferenceService` additions:
  - `authorize_n3_bounded_cpu_experiment` only accepts state `Empty`, validates activation, stores the authorization, and clears observations; unload clears it;
  - `ServiceCapabilities`, `ServiceStatus` and `GenerationReport` carry the active N3 authorization additively, while `inference_execution_supported` remains `false` for the target;
  - `generation_gate(mode, prompt_token_count, options)` uses the existing validated general capability for supported architectures and, only when the general gate rejects, accepts an authorized N3 experiment for the matching mode, greedy-only sampling, bounded output tokens and bounded prompt token count; `generate_with_prompt_tokens` re-checks the gate and records N3 observations only while authorized, validating finite logits before sampling; non-finite logits return a typed execution error and reset state to `Ready`;
  - `generate`/`generate_from_tokens` pass their mode; explicit-token validation of prompt IDs against the loaded vocab stays before native decode;
  - added early pre-cancellation check before any native decode/prefix mutation.
- `crates/ramforge-cli/src/main.rs` adds the explicit production subcommand `ramforge n3-experiment` requiring `--experiment-id`, `--target-model-fingerprint`, `--input-mode`, mode-specific `--prompt-tokens`/`--prompt`, `--max-tokens` in 1..=2, `--confirm-bounded-cpu-n3`, and optional `--repeat-determinism`/`--report-out`. It builds the exact bounded CPU plan (context 64, batch/ubatch 1, threads 2, F16/F16, default bounded policy), calls the runtime experiment runner, writes the JSON report, and exits nonzero when the report is not successful. No test-only bypass is used for target evidence.

### 2.2 Baseline and integrity records

- **Target artifact (verified before and after official runs):**
  - Shard 1: `49,524,185,280` B, mtime `2026-12-19 22:54:26.424055346 +0100`, SHA-256 `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d`.
  - Shard 2: `3,858,659,584` B, mtime `2026-12-19 22:47:23.885159254 +0100`, SHA-256 `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4`.
- **Provider/native:** provider pin `692d6003f1ef6461106a968399090fa7bff758fb` in `Cargo.toml`/`Cargo.lock`; native verifier exit 0 before and after (`517de4be...`, 30 changed files, 14-patch series, patch 0014 checksum `66396433...`, CPU libraries present); canonical CPU library SHA-256 values recorded (`libllama.so.1.2.0` `1fa3292e...`, `libggml-cpu.so.1.3.0` `b70af620...`). No provider/native modification by N3.
- **Host baseline:** `MemTotal 16,137,864 kB`, `MemAvailable` ~7.4–7.7 GB before official runs, `SwapTotal 16,137,212 kB`, `SwapFree` 0.7–1.0 GB during the official window (other work on the shared host had consumed swap), loadavg ~4.5–5.8, 12 CPUs, no `ramforge` process before/after. Available memory and anonymous guard remained far from their thresholds throughout.
- **External wrapper:** monitors only the target CLI process with 180 s hard timeout, available-host stop 512 MiB, anonymous-RSS stop `778,280,140 B` (90% of `864,755,712 B` admitted anonymous requirement); records peak process total RSS/file-backed pages/PSS and minimum available host memory as observations. It kills the process group on guard breach and writes a JSON wrapper summary.
- **Baseline evolution / excluded pre-official attempts:** N4's acceptance spec named provider `8fe14e3`/native manifest `65a4b14b`. While N3 implementation was being prepared in an isolated worktree, a concurrent campaign committed FC-ASYNC-02 adoption (`576991f`/`1f6f6cd`/`554df8d`) to `main` and installed the new canonical native tree at 16:03:50 on 2026-12-23. Two pre-official target executions at 16:04–16:08 used an isolated worktree binary checked out at `8fe14e3` with the newly installed native libraries; the pre-run native verifier log in that audit shows the mismatch, so **those executions are excluded from acceptance evidence** (preserved under `/home/neon/Documents/CODE LOCAL/forge/n3-evidence-prebaseline-audit/`, including the earlier wrapper total-RSS false-positive attempt). The official experiments were then executed once on the stable main baseline `554df8d` with its matching committed provider pin and verified native tree. No safety limit was weakened; the anonymous/available/timeout guards were identical.

## 3. Official N3 experiments

Both experiments used the built production CLI binary `/home/neon/Documents/CODE LOCAL/forge/RAMforge/target/debug/ramforge` (SHA-256 `a3ebb3fc0cb4a8d9441ab95443fccfaaf3b393682c870b079f611b5f9e9167f0`) with `LD_LIBRARY_PATH` pointing at the verified canonical native build, and the target shard-1 path. Raw compacted reports and wrapper records are in `evidence/`.

### 3.1 Path A — explicit token IDs (Hardware-validated)

Command (via guarded wrapper, experiment `n3-explicit-tokens-001`):

```text
ramforge n3-experiment <target-shard-1> \
  --experiment-id n3-explicit-tokens-001 \
  --target-model-fingerprint fnv1a64:55398542d5526abb:size=53382844864 \
  --input-mode explicit-tokens --prompt-tokens 1 --max-tokens 2 \
  --repeat-determinism --confirm-bounded-cpu-n3 --report-out <report.json>
```

- **Result:** `success=true`, `error=null`, `stop_reason=null`, process exit 0, wrapper no breach, elapsed 23.49 s (debug binary under shared-host load; diagnostic only).
- **Admission:** load `outcome=admitted`, `unknowns=[]`, anonymous required `864,749,568 B`, headroom `268,435,456 B`; context `outcome=admitted`, `unknowns=[]`, anonymous required `864,755,712 B`, headroom `268,435,456 B`.
- **Residency/context:** 1,048/1,048 tensors host + file-backed, model tensor bytes `53,363,567,164`, non-host/non-file-backed 0, observed native context bytes `59,441,152`, compute bytes `2,095,840`, within-admission `true`, effective context 256 / batch 1 / ubatch 1 / sequence 1 / threads 2+2, provider tokenizer `Bpe` vocab 262,144, BOS 1/EOS 2/PAD 11/NL 1010.
- **Run outputs (two fresh contexts):**

| Run | Context | Prompt tokens | Generated IDs | Text | Streaming pieces | Stream/non-stream/prompt match | Logit observations |
|---|---|---|---|---|---|---|---|
| 1 | initial | `[1]` | `[1035, 1032]` | `"# "` | `["#", " "]` | true / true / true | prompt pos 0: len 262,144 finite, argmax 1035, checksum `0aee204261c32001`, min `-16.73795`, max `11.735593`, 5.176 s; continuation pos 1: len 262,144 finite, argmax 1032, checksum `727a966d939b6807`, min `-10.294464`, max `8.632492`, 4.336 s |
| 2 | fresh session | `[1]` | `[1035, 1032]` | `"# "` | `["#", " "]` | true / true / true | prompt pos 0: identical checksum/argmax/min/max, 2.895 s; continuation pos 1: identical checksum/argmax/min/max, 3.135 s |

- **Determinism:** `runs_compared=2`, `token_ids_equal=true`, `logits_checksums_equal=true`; both observations per run have identical FNV-1a 64 checksums over all 262,144 logit f32 little-endian values (1,048,576 bytes each), identical argmax, min and max. This indicates exact bitwise equality of the serialized logit vectors under the controlled same-binary/config/threads repeat; raw max-abs difference was not separately serialized because raw vectors were not retained.
- **Decode resource observation:** before decode process anon `680,775,680 B`; after run 1 prompt observation process RSS `6,251,667,456 B` / PSS `6,248,978,432 B` / anon `670,838,784 B` (file-backed weight faults active); native model/context/compute bytes remained `53,363,567,164 / 59,441,152 / 2,095,840`; after continuation anon `416,993,280 B` with `swap_bytes` recorded by generation stats (`263,770,112 B` run 1, `506,175,488 B` run 2 — anonymous pages partially swapped under host pressure; resident+swapped anonymous total remained around the ~680 MB level). Stage mapping residency after decode `2` mappings / `53,363,580,928 B` mapped / ~`4.97–5.76 GB` resident weights, dropping to 0 at unload.
- **Wrapper peaks:** peak total RSS `6,507,233,280 B`, peak anon `680,787,968 B`, peak file-backed `6,103,035,904 B`, peak PSS `6,509,928,448 B`, minimum host available `6,927,122,432 B`; no breach (available ≫512 MiB, anon < 778,280,140 B guard and < 864,755,712 B admission). Total/file-backed peaks are mapped model pages from `mmap-no-prefetch` decode faults, not anonymous allocation.
- **Unload:** `state_after=terminated`, `model_present_after=false`, `session_present_after=false`, `tokenizer_present_after=false`, mappings `2 → 0` (`53,363,580,928 → 0 B`), `errors=[]`, process RSS `5,952,524,288 → 262,250,496 B`, PSS `5,950,112,768 → 259,838,976 B`, anonymous `174,501,888 → 246,403,072 B` (in-process allocator/heap retention; process exit is the release boundary); N3 authorization cleared in status after unload.

### 3.2 Path B + streaming — provider-native text prompt (Hardware-validated)

Command (via guarded wrapper, experiment `n3-text-prompt-streaming-001`):

```text
ramforge n3-experiment <target-shard-1> \
  --experiment-id n3-text-prompt-streaming-001 \
  --target-model-fingerprint fnv1a64:55398542d5526abb:size=53382844864 \
  --input-mode text-prompt --prompt "café naïve — résumé" --max-tokens 2 \
  --repeat-determinism --confirm-bounded-cpu-n3 --report-out <report.json>
```

- **Result:** `success=true`, `error=null`, `stop_reason=null`, process exit 0, wrapper no breach, elapsed 84.32 s (debug binary, shared-host load/page pressure; diagnostic only).
- **Prompt encoding:** provider-native tokenizer tokens `[1, 2352, 61989, 191875, 1651, 3206, 108958]` (7 tokens ≤ 8), matching the N4 tokenizer matrix for `café naïve — résumé`; `prompt_encoding_error=null`; generation prompt token count matched the tokenizer count (no pure-Rust fallback; provider tokenizer info `Bpe`, vocab 262,144, BOS 1/EOS 2/PAD 11/NL 1010).
- **Admission/residency/context:** identical admitted decisions (`864,749,568`/`864,755,712 B` anon required), 1,048/1,048 host+file-backed, `53,363,567,164 B` model tensors, native context `59,441,152`, compute `2,095,840`, within `true`, effective context 256 / batch 1 / ubatch 1 / sequence 1 / threads 2+2.
- **Run outputs (two fresh contexts):**

| Run | Context | Prompt tokens | Generated IDs | Text | Streaming pieces | Stream/non-stream/prompt match | Logit observations |
|---|---|---|---|---|---|---|---|
| 1 | initial | `[1, 2352, 61989, 191875, 1651, 3206, 108958]` | `[1266, 1035]` | `"\n\n#"` | `["\n\n", "#"]` | true / true / true | prompt (7 tokens) pos 0: len 262,144 finite, argmax 1266, checksum `c0ae924624af0471`, min `-11.532559`, max `13.041191`, 31.584 s; continuation pos 7: len 262,144 finite, argmax 1035, checksum `99de11b3d0595f2d`, min `-10.840666`, max `12.331598`, 4.782 s |
| 2 | fresh session | same 7 tokens | `[1266, 1035]` | `"\n\n#"` | `["\n\n", "#"]` | true / true / true | prompt pos 0: identical checksum/argmax/min/max, 34.751 s; continuation pos 7: identical checksum/argmax/min/max, 4.399 s |

- **Streaming equivalence:** concatenated sink pieces `"\n\n" + "#" = "\n\n#"` equal `generation.text`; non-streaming provider decode of `[1266, 1035]` equals `"\n\n#"`; no prefix/suffix loss or duplication. Empty pieces were not emitted for these tokens; the streaming contract retains prefix/incomplete-UTF8 behavior (covered by N4 tokenizer probe/tests).
- **Determinism:** `runs_compared=2`, identical token IDs and full-vector logit checksums; exact-bitwise indication as for Path A.
- **Decode resource observation:** predecode anon `680,771,584 B`; prompt observation process RSS 5,604,577,280 / PSS 5,603,595,264 / anon 89,092,096 B with generation `swap_bytes` `590,348,288 B` run 1 and `592,703,488 B` run 2 (anonymous pages swapped during heavy file-backed weight faulting under host pressure; resident+swapped anonymous level did not exceed admitted requirement); native model/context/compute stayed `53,363,567,164 / 59,441,152 / 2,095,840`. Mapping residency after decode `2` mappings / `53,363,580,928 B` mapped / ~`5.2–5.7 GB` resident weights, dropping to 0 at unload.
- **Wrapper peaks:** peak total RSS `6,415,577,088 B`, peak anon `680,783,872 B`, peak file-backed `6,309,244,928 B`, peak PSS `6,428,589,056 B`, minimum host available `7,138,406,400 B`; no breach.
- **Unload:** `state_after=terminated`, model/session/tokenizer absent, mappings `2 → 0` (`53,363,580,928 → 0 B`), `errors=[]`, process RSS `5,432,160,256 → 248,057,856 B`, PSS `5,431,261,184 → 247,111,680 B`, anonymous `88,387,584 → 235,278,336 B` (allocator/heap retention until process exit); N3 authorization cleared.

## 4. Acceptance criteria matrix (N3-01..N3-18)

| ID | Status | Evidence / class |
|---|---|---|
| N3-01 Explicit authorization and baseline integrity | **Pass (official runs)** | Exact target authorization via CLI `--confirm-bounded-cpu-n3` + fingerprint; baseline `554df8d` + N3 activation; provider pin/native verifier confirmed before/after; artifact SHA/mtime/size confirmed; resource wrapper active. Evidence: baseline log, wrapper JSONs, code commit. Note: evidence binary built from the exact N3 source content while the activation commit was being finalized; pre-official mismatched-baseline attempts excluded (§2.2). |
| N3-02 Bounded admission and native bring-up | **Pass — Hardware-validated** | Both runs: `admitted`, `unknowns=[]`; 1,048/1,048 host+file-backed; CPU-only; effective n_ctx/seq 256, batch 1, ubatch 1, seq 1, threads 2; native context `59,441,152`, compute `2,095,840`, within `true`. |
| N3-03 Prompt decode transition (Path A) | **Pass — Hardware-validated** | Explicit prompt `[1]` decoded at position 0; 262,144 logits finite; continuation token decoded at position 1; no context/state error. |
| N3-04 Finite logits and sampling validity | **Pass — Hardware-validated** | All observations `finite_logits_ok=true`, check `passed`; argmax IDs `< 262,144`; greedy sampler deterministic; M5 finite check runs before sampling and rejects non-finite values (tested). |
| N3-05 Decode progression (Path A) | **Pass — Hardware-validated** | Prompt logits at pos 0 → greedy `1035`; continuation at pos 1 → greedy `1032`; `[1035, 1032]`; `stop_reason=max_tokens`; generated 2 tokens per run. |
| N3-06 Text-prompt path (Path B) | **Pass — Hardware-validated** | Prompt `café naïve — résumé` encoded by provider-native tokenizer to `[1, 2352, 61989, 191875, 1651, 3206, 108958]` (matches N4 matrix), 7 ≤ 8; decode proceeded through prompt/continuation; no pure-Rust tokenizer fallback on loaded target. |
| N3-07 Streaming equivalence (Path B) | **Pass — Hardware-validated** | Stream pieces `["\n\n", "#"]` + report text `"\n\n#"` + non-streaming provider decode `"\n\n#"` all equal; both runs match. |
| N3-08 Determinism / repeatability | **Pass — Hardware-validated (bounded)** | Fresh-context repeats: token IDs `[1035,1032]` and `[1266,1035]` identical; all logit checksums equal per phase; exact bitwise identity indicated by equal full-vector checksums; no broad determinism/quality claim. |
| N3-09 Invalid input/error recovery | **Pass — Implemented + Tested (fixture)** | Out-of-range explicit token `u32::MAX` rejected typed `Configuration` before native decode; invalid authorization/plan/policy/config tests fail closed; provider tokenizer out-of-range typed (N4 target test); fixture test confirmed context remains `Ready` and usable afterward; no residue. Target invalid-input run not separately executed to avoid extra target runs (same gated service code path). |
| N3-10 Cancellation boundary | **Pass — Implemented + Tested (fixture)** | Early cancellation check added before prefix/KV mutation or native decode; pre-cancelled prompt and explicit-token requests return `ServiceError::Cancelled` with state `Ready`; fixture context usable afterward; unload clean. Mid-decode cancellation is between token decodes only (not kernel cancellation; optional diagnostic not exercised on target). |
| N3-11 Service unload/release report | **Pass — Hardware-validated** | Both runs: `unload_with_report` `state_after=terminated`, model/context IDs null, model/session/tokenizer absent, mappings 0/mapped bytes 0, `errors=[]`, report retained; authorization cleared. |
| N3-12 Process exit and residue | **Pass — Hardware-validated** | Both CLI processes exited 0, wrapper reaped them, no leftover `ramforge` process; in-process RSS/PSS before/after unload recorded (262.3 / 248.1 MB after unload); allocator residual persists in-process until process exit (release boundary). |
| N3-13 External resource guards | **Pass (defined guards)** | Wrapper timeout 180 s, available stop 512 MiB, anon stop 778,280,140 B; official runs no breach: min available 6.93 / 7.14 GB; peak anon 680,787,968 / 680,783,872 B (< admitted 864,755,712 and 90% guard); total RSS peaks 6.51 / 6.42 GB are file-backed mapped weight pages (recorded observation only, not anonymous; rationale in §2.2/limits). |
| N3-14 Artifact/provider integrity after run | **Pass — Hardware-validated** | Artifact sizes/mtimes/SHA-256 unchanged; native verifier exit 0 before/after; provider pin unchanged by N3; no leftover process; no provider/native edit. Concurrent FC-ASYNC-02 baseline advancement documented in §2.2. |
| N3-15 Decode-time resource observation | **Pass — Hardware-validated** | Before/after prompt/continuation stage snapshots include process/file/anon/PSS/RSS, mapping residency and native `memory_breakdown`; native model/context/compute constant; anonymous resident+swapped did not grow beyond admission; file-backed residency rose during faults and dropped to 0 at unload; no sustained unexpected anonymous growth across repeat context. |
| N3-16 Unicode/trailing-space/special-literal output | **Not exercised (optional diagnostic)** | Generated outputs were `"# "` and `"\n\n#"`, so Unicode/trailing-space/special-literal output cases were not produced; provider tokenizer/streaming contract for those cases remains Hardware-validated at tokenizer level in N4. |
| N3-17 Throughput/latency notes | **Recorded diagnostic only** | Prompt/continuation timings and I/O/fault counters recorded in reports (explicit prompt 5.18/2.90 s, continuation 4.34/3.14 s; text prompt 31.58/34.75 s, continuation 4.78/4.40 s; wrapper 23.49/84.32 s). Debug binary, shared-host load/swap and cold page faults make these non-benchmark values; no speed/performance claim. |
| N3-18 Logits checksum / cross-run comparison | **Pass — Hardware-validated** | Each observation records FNV-1a 64 checksum, argmax, min/max; repeats equal for both phases in both paths; raw vectors not retained for separate tolerance/max-abs claim; exact bitwise indication stated. |

## 5. Architecture boundary and resource summary

- Boundary preserved: `RAMforge` policy/runtime -> `forgeCORE` provider safe API -> `llama.cpp/ggml` native; no direct FFI/raw provider/native dependency added; no provider/native/pin/patch/artifact change. The provider's aggregate `Context::memory_breakdown` remains the native observation source; RAMforge's process/mapping observations are external runtime facts; no per-attention/indexer/SSM split or decode-time delta is claimed beyond recorded snapshots.
- Admitted anonymous requirement: `864,755,712 B` context; observed anonymous process memory peaked `680,787,968 B` (201.6 MB below allowance; 778,280,140 B guard threshold). Swap pressure moved some anonymous pages out (`swap_bytes` 263–593 MB during decode) while total resident+swapped anonymous stayed near the same level; this is an observation of shared-host pressure, not a memory-leak/growth signal.
- File-backed weight pages: mapped model bytes `53,363,580,928 B` with no prefetch; resident mapped pages rose to ~5.2–6.1 GB during first-decode weight faults, then dropped to 0 on unload (mappings 2→0). These pages are reclaimable read-only file-backed memory and are deliberately not equated with anonymous allowance; total RSS peaks (6.4–6.5 GB) are recorded as resource observations.
- In-process allocator/process residual after unload: ~235–262 MB RSS across experiments; unload clears model/session/tokenizer, IDs and mappings; process exit is the release boundary. No `malloc_trim`/RSS forcing performed.

## 6. Defects and changes

- **Fixed:** pre-cancelled generation performed native prompt decode before checking cancellation; added early `cancel.load(Ordering::Relaxed)` check in `generate_with_prompt_tokens` before session/KV/prompt decode, returning `ServiceError::Cancelled` with state `Ready`, plus regression coverage in `inference_service_real::service_cancellation_is_explicit` (pre-cancel prompt + explicit tokens, invalid token ID rejection, context reuse after both, unload).
- **Fixed:** N3 runner success now requires exact requested generated-token count/stop reason, exact observation count and finite non-empty logits (prevents false success on EOS/short run).
- **Fixed (operator tooling, not RAMforge code):** external wrapper total-RSS threshold was conflating file-backed mapped weight pages with anonymous memory during a pre-official attempt; corrected wrapper enforces the designed anonymous/available/timeout guards and records file-backed RSS separately. Pre-official mixed-baseline executions are excluded from evidence (§2.2).
- **Added:** N3 experiment module/API, service authorization/gating/observations, explicit CLI subcommand, serializable `ForgeCoreTokenizerInfo`, unit tests for activation/authorization/request/guard/checksum and fixture cancellation/error test.

## 7. Verification and test results

- `cargo check -p ramforge-runtime -p ramforge-cli --all-targets`: pass (pre-existing unused-mut warning in `execution_intel/preflight.rs` only; no new N3 warnings).
- Focused N3 unit tests (`scripts/test.sh -p ramforge-runtime --lib n3`): **10 passed / 0 failed** (activation target/policy/config rejection, wrong architecture/fingerprint, default policy, request validation, resource guard boundary/rejection, finite summary/checksum; existing support/model/planner tests matching filter).
- Fixture cancellation/error test (`FORGE_TEST_MODEL=.../pythia-70m.Q8_0.gguf scripts/test.sh -p ramforge-runtime --test inference_service_real service_cancellation_is_explicit -- --ignored --exact`): **1 passed / 0 failed** (ran against fixture, not skipped; log in `evidence/` if copied).
- Workspace tests (`scripts/test.sh --workspace`, empty `FORGE_TEST_MODEL` so ignored real-model tests remain ignored and the core fixture test uses its own fixture): **1,334 passed / 0 failed / 142 ignored** across 47 suites, exit 0 (`evidence/workspace-test-summary.txt`; full log at `/home/neon/Documents/CODE LOCAL/forge/n3-evidence/workspace-tests.log`). The focused fixture cancellation test ran against `pythia-70m.Q8_0.gguf` (`evidence/fixture-cancellation-test.txt`).
- Clippy (`cargo clippy --workspace --all-targets --offline --locked`): exit 0 with pre-existing warning classes only; the one new `collapsible_if` warning in `n3_experiment.rs` was fixed and the workspace check re-run clean for N3 code. `git diff --check`: exit 0. `rustfmt --edition 2021 --config skip_children=true --check crates/ramforge-runtime/src/n3_experiment.rs`: exit 0; the existing large `main.rs`/`inference_service.rs` files contain pre-existing formatting drift, and all N3-added line ranges were checked/reformatted to match rustfmt (no N3 formatting diff remains).
- Native verifier (`scripts/verify-native-r124.sh --skip-cuda`): exit 0 before and after official runs (`evidence/n3-baseline-pre-explicit.txt`, `evidence/n3-post-run-integrity.txt`).
- Artifact SHA-256/sizes/mtimes and no leftover process verified after official runs.

## 8. Limits, gaps and readiness

- **Bounded evidence only:** two-token greedy CPU decode with context 64/effective 256, one sequence, batch 1, threads 2, F16 KV, explicit token and one 7-token Unicode/whitespace prompt. No claim for long context/long generation, model quality, sampling temperatures/top-k/top-p, MTP/speculative, multi-sequence/batched/continuous serving, CUDA/GPU, throughput/latency performance, or broad bitwise determinism across different binaries/hosts/thread counts.
- **Memory facts:** anonymous observed peak is below admission; decode heavily faults file-backed model pages (GBs), and shared-host pressure caused some anonymous swapping during the text-prompt experiment. No per-buffer provider decode-delta API exists; observations are stage/point-in-time snapshots plus process counters. Total-RSS guard from N4's proposal was intentionally not used as an anonymous-memory proxy because file-backed mapped weights would trip it during any first decode; guard rationale and recorded peaks are explicit.
- **Error/cancellation evidence:** invalid token rejection and pre-cancel behavior are tested on the CPU fixture/shared service code path; no extra target-artifact invalid/cancel run was executed. Mid-decode cancellation is between-token only and not claimed as kernel cancellation; provider exceptions/error recovery paths during active target decode are not fault-injected.
- **Baseline evolution:** main advanced from N4's `05d88bc` to `554df8d` via committed FC-ASYNC-02 adoption during this work; official N3 evidence is on the current committed pin/native tree, not on the superseded `8fe14e3`/`65a4b14b` pair. N3 made no provider/native/pin changes.
- **Capability promotion:** `support`/capability registry still marks `nemochonk` inference execution `NotYet`; generic inference gates remain fail-closed. Promoting it to `Supported` is a separate reviewed decision after this evidence; production readiness is **not** established by this bounded experiment.

## 9. Evidence files

- `evidence/n3_explicit_token_report.json` — compacted official Path A report (native per-tensor arrays summarized by count/bytes; all run/logit/memory/stream/unload fields preserved).
- `evidence/n3_text_prompt_report.json` — compacted official Path B/streaming report.
- `evidence/n3-explicit-token-wrapper.json`, `evidence/n3-text-prompt-wrapper.json` — external wrapper guard/peak summaries.
- `evidence/n3-baseline-pre-explicit.txt`, `evidence/n3-baseline-pre-text.txt`, `evidence/n3-post-run-integrity.txt` — baseline and post-run integrity records; workspace test logs (when added).
- `evidence/fixture-cancellation-test.txt`, `evidence/workspace-test-summary.txt` — focused fixture cancellation/error test and full workspace test summary.
- Full un-compacted reports, full workspace/clippy logs and pre-official audit artifacts are retained outside the repository at `/home/neon/Documents/CODE LOCAL/forge/n3-evidence/` and `/home/neon/Documents/CODE LOCAL/forge/n3-evidence-prebaseline-audit/`.
