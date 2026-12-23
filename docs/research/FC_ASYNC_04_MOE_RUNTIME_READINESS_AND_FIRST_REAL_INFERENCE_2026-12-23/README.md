# FC-ASYNC-04 — Generic bounded CPU inference capability, MoE runtime readiness, and first standard-path target inference

**Date:** 2026-12-23
**Repository baseline:** RAMforge `main` `1f4e8dbb6d34c8bcf8cc3f2a2035f6aad0d51d57` (N3 + FC-ASYNC-03); FC-ASYNC-04 code commit `03311edb1ffc49f879877363c82b979f9b0535a5`; documentation/evidence commit is this commit series.
**Provider / native baseline (unchanged):** forgeCORE pin `666ffa94cb2043abd0a2c8a6b218227559b83c01`; native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; 14-patch / 30-file manifest SHA-256 `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`; CUDA digest `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`. `scripts/verify-native-r124.sh --skip-cuda` exited 0 before and after the runs. No forgeCORE, native, patch, pin, or target-artifact change was made by FC-ASYNC-04.
**Target artifact:** `/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/` (2 shards, 53,382,844,864 bytes, `nemochonk`, 1,048 tensors, `tekken-num3`), read-only; sizes, mtimes, and SHA-256 unchanged before and after.
**Scope:** architecture-capability-driven bounded CPU inference for validated MoE/hybrid architectures, exercised through the existing `ramforge serve --bounded-cpu` JSON-lines path on the actual 53 GB target and on a separate local MoE model. No CUDA/GPU execution claim, no general/unbounded `nemochonk` promotion, no long-context/long-generation/sampling/quality/performance/production claim, no overlap/prefetch/scheduler work, and no provider/native change.

**Evidence classes used:** **Implemented** (source changed and compiled), **Automated-tested** (unit/integration/workspace tests on synthetic/fixture inputs), **Hardware-validated** (executed against the actual target on the available CPU host through the standard bounded service path), **Integrated** (standard CLI/service path used, not a test-only bypass), **Unsupported** (still fail-closed), **Untested** (not executed), **Inconclusive** (evidence insufficient).

## 1. Decision report

1. **What was delivered?**
   - A reusable, metadata/architecture-capability/policy-driven bounded CPU inference path. The capability registry now tracks `forgecore_bounded_cpu_run` separately from general `forgecore_run`; `nemochonk` is declared **bounded CPU supported** while general/GPU/unbounded `forgecore_run` remains `NotYet`.
   - The generic gate in `InferenceService` accepts a bounded-only architecture only when all of these hold: registered architecture with validated metadata/model-load/context/tokenizer stages, `BoundedCpuPolicy` attached, plan metadata valid (including the architecture descriptor's own layout validator), CPU-only placement with zero GPU layers, `mmap-no-prefetch`, repacking disabled, offload flags false, single sequence, non-unified KV, batch=1, ubatch=1, context/sequence within policy, greedy requests (`temperature=0`, no `top_k`/`top_p`), and prompt length within planned context. No model name or target fingerprint is consulted by the generic gate.
   - `ramforge support`, `inspect` (text/JSON), `plan --json`, `ServiceCapabilities`, `BoundedCpuServiceContract`, and the JSON-lines service expose the bounded capability/reason additively. A read-only JSON-lines `bounded_cpu` command returns contract/admission/residency/unload state; `unload` additionally returns the unload report.
   - The N3 target-scoped experiment path (`n3-experiment`, `authorize_n3_bounded_cpu_experiment`) is preserved and still validated by its tests; its gate now sits on top of the generic bounded fallback rather than being the only bounded CPU route.
2. **What was hardware-validated?**
   - Two fresh `ramforge serve --bounded-cpu` processes on the actual target, each using the same standard JSON-lines workflow (`capabilities`, `status`, `bounded_cpu`, explicit-token generate, provider-native text-prompt generate, `status`, `bounded_cpu`, `unload`, `bounded_cpu`, `status`) with context 64 (effective 256), batch/ubatch 1, sequence 1, threads 2, F16/F16 KV, `mmap-no-prefetch`, no repack, greedy, max 2 tokens:
     - explicit tokens `[1]` → `[1035, 1032]` (`"# "`), prompt 1 token, 2 generated, `stop_reason=max_tokens`;
     - text prompt `café naïve — résumé` → 7 provider-native `tekken-num3` prompt tokens → `[1266, 1035]` (`"\n\n#"`), 2 generated, `stop_reason=max_tokens`.
     - Both runs produced identical token IDs, decoded text, and stop reasons across fresh processes; outputs match the N3 bounded experiment outputs.
   - Bounded admission was `admitted` with `unknowns=[]`; all 1,048 tensors were host+file-backed (`53,363,567,164` tensor bytes); native post-context residency was within admission (observed context `59,441,152` B, compute `2,095,840` B; total `61,536,992` B vs `864,755,712` B admitted anonymous allowance); `n3_experiment_authorization` was `null` throughout, i.e. no N3 authorization was used.
   - Unload returned `state_after=terminated`, model/session/tokenizer absent, two-shard mappings `2 → 0` (`53,363,580,928 → 0` mapped bytes), `errors=[]`; both processes exited 0 with no leftover `ramforge` process.
   - **Other-model regression:** the same `serve --bounded-cpu` path executed `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` (architecture `deepseek2`, MoE, 10.36 GB, 27 layers, explicit KV dimensions) and generated `[185, 185]` (`"\n\n"`) for explicit prompt `[1]` and `[315, 284]` (`" de l"`) for `café naïve — résumé`, with admission `admitted`, residency verified, unload `terminated`, exit 0. A `SmolLM2-135M` attempt failed closed at admission with `required_resources_unknown` because its metadata lacks explicit key/value dimensions; this preserves existing fail-closed behavior rather than silently guessing.
3. **What remains unsupported/untested?**
   - `nemochonk` general/GPU/unbounded execution remains **NotYet**; legacy execution, CUDA paged-KV, continuous/multi-sequence, speculative, and unbounded entry points remain fail-closed for bounded-only architectures (`ensure_inference_execution_supported` is intentionally still general-only).
   - Long context/long generation, non-greedy sampling, batch > 1, multiple sequences, CUDA/GPU, throughput/performance, model quality, logits checksum comparison through the generic path, per-buffer decode delta, and production readiness are **not** established by FC-ASYNC-04.
   - The FC-ASYNC-01–03 async expert transfer pipeline is untouched; no target CUDA async execution is claimed or attempted (53 GB model on 4 GB VRAM uses the bounded CPU path; pipeline overlap remains NO-GO).
4. **Defects / changes found while integrating?**
   - N3 unit test asserting the generic gate rejects `nemochonk` without N3 authorization was updated to reflect the intentional generic bounded fallback; it now verifies generic acceptance for valid bounded plans while non-greedy/invalid shapes and general/multi-sequence entry points still reject and N3 wrong-target/wrong-policy tests remain unchanged.
   - `capability_assessment` limitation wording was corrected so bounded-supported/general-NotYet architectures no longer have an unqualified "inference is not validated" limitation that contradicts bounded support; it now distinguishes general/GPU/unbounded execution from bounded CPU execution.
   - No pre-existing safety check was weakened: missing policy, invalid metadata, GPU/repack/sequence violations, policy limits, non-greedy options, invalid/empty prompts, and unknown-resource admission all fail closed.

## 2. Implementation summary (Implemented + Automated-tested)

- `crates/ramforge-runtime/src/support.rs`
  - `ArchitectureCapability::forgecore_bounded_cpu_run`; `RunSupport` defaults to `NotYet`; registry entries mark llama/qwen2/gptneox/deepseek2 (existing general forgeCORE support) and `nemochonk` bounded CPU supported; other architectures remain `NotYet`. `notes` for `nemochonk` now states bounded CPU validation scope and general/GPU fail-closed state.
  - `ModelExecutionSupport::bounded_cpu_run` + `is_bounded_cpu_supported`; `CapabilityStages::bounded_cpu_inference_execution_supported`; `bounded_cpu_execution_architectures()`.
  - `ensure_bounded_cpu_inference_supported()` rejects unregistered or non-bounded architectures with staged reasons; general `ensure_forgecore_inference_supported()` stays unchanged in eligibility and mentions bounded fallback in its reason only.
  - `capability_assessment` reports bounded stage separately from general forgeCORE stage and distinguishes limitations.
- `crates/ramforge-runtime/src/bounded_cpu.rs`
  - `validate_bounded_cpu_inference_plan(&RuntimePlan, Option<&BoundedCpuPolicy>)` derives eligibility from descriptor metadata, architecture capability/stages, `HybridStateLayout` validator (architecture-descriptor validation), effective plan configuration, and policy limits. It does not consult model path, model name, or fingerprint.
- `crates/ramforge-runtime/src/inference_service.rs`
  - `ServiceCapabilities::for_plan_with_bounded_policy` computes general and bounded support separately (`bounded_cpu_inference_supported`, `bounded_cpu_inference_reason`), sets `inference_execution_supported = general || bounded`, keeps streaming/cancellation accurate, and reports bounded-only scope notes. `for_plan` remains the policy-less API.
  - `generation_gate`: general-supported → accept; else active N3 authorization → validate N3 scope; else generic bounded gate (plan/policy validation + greedy/max_tokens/prompt checks). It maps bounded-plan failures to typed `UnsupportedExecution`, while option/prompt failures return `Configuration`.
  - `bounded_cpu_service_contract` reports `inference_execution_supported`/reason, capacity stage (`inference-execution-validated` for general, `bounded-cpu-inference-validated (greedy/single-sequence/file-backed)` for bounded-only), policy notes, and fail-closed scope.
  - `ensure_inference_execution_supported` intentionally remains general-only so CUDA paged-KV, continuous, sequence probe, speculative, etc. remain unavailable for bounded-only architectures.
  - Tests added: `generic_bounded_cpu_gate_uses_metadata_and_policy_not_target_identity` (synthetic non-target fingerprint/model path accepted; no N3 authorization; capability/contract checked), `generic_bounded_cpu_gate_rejects_missing_policy_and_invalid_shapes` (missing policy, non-greedy/top-k/zero tokens/prompt bounds, GPU, sequence>1, repack, policy context cap, invalid `state_size`, unregistered/non-bounded `mistral`); existing N3 tests adjusted and still cover target-scoped rejects/unload clearing.
- `crates/ramforge-runtime/src/service_server.rs`
  - additive read-only `bounded_cpu` JSON-lines command returning contract/admission/residency/last unload report; `unload` response includes `unload_report`. No request/response field removed.
- `crates/ramforge-cli/src/main.rs`
  - `support` table adds BoundedCPU column and validated bounded CPU architecture list; `inspect` text/JSON and `plan --json` expose bounded support fields; runtime stages text includes `bounded_cpu_inference`.
- `crates/ramforge-runtime/src/onboarding/adapter.rs`
  - test fixture literal updated for the additive `bounded_cpu_run` field.

## 3. Verification results (Automated-tested)

- `cargo test --workspace --offline --locked` (with `FORGE_TEST_MODEL` unset so ignored real-model suites stay ignored; `FORGE_LLAMA_DIR` = canonical native): **1,338 passed / 0 failed / 144 ignored across 47 suites**, exit 0 (`evidence/workspace_tests.log`). Baseline was 1,334/0/142; the delta matches the two added unit tests and environment-dependent ignored count.
- `cargo check --workspace --all-targets --offline --locked`: exit 0 (`evidence/workspace_check.log`).
- `cargo clippy --workspace --all-targets --offline --locked`: exit 0; warning classes are pre-existing (large error enums, too-many-arguments, unused mut in pre-existing `execution_intel/preflight.rs`, manifest notices); no FC-ASYNC-04 code warnings (`evidence/clippy.log`).
- `git diff --check`: exit 0. `rustfmt --edition 2021 --config skip_children=true --check` passes for `bounded_cpu.rs`, `support.rs`, `service_server.rs`, `onboarding/adapter.rs`; the large pre-existing `inference_service.rs`/`main.rs` retain baseline formatting drift, and all FC-ASYNC-04-added ranges were formatted to rustfmt style.
- Native verifier (`scripts/verify-native-r124.sh --skip-cuda`): exit 0 pre and post (`evidence/native_verify_pre.txt`, `evidence/native_verify_post.txt`).
- Artifact integrity: both shard SHA-256, sizes, and mtimes unchanged (`evidence/artifact_integrity_pre.txt`, `evidence/artifact_integrity_post.txt`):
  - shard 1: `49,524,185,280` B, `2026-12-19 22:54:26.424055346 +0100`, `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d`;
  - shard 2: `3,858,659,584` B, `2026-12-19 22:47:23.885159254 +0100`, `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4`.
- No leftover process: `pgrep -a ramforge` empty after runs.
- Binary: debug production CLI `/var/tmp/ramforge-fc-async-04/target/debug/ramforge`, SHA-256 `aca83283cf43aa96f24fd4638fa3d9e276a6f83f808c3b31edfaa89a613312ed` (`evidence/binary.sha256`), built from code commit `03311ed` against canonical native, run with `LD_LIBRARY_PATH` pointing at canonical native libraries.

## 4. Hardware validation — standard bounded CPU service path

### 4.1 Target command (run A and run B, fresh process each)

Run via external guarded wrapper (`evidence/serve_guard.py`, 180 s timeout, host available stop 512 MiB, anonymous footprint `RssAnon+VmSwap` guard = 90% of admitted anonymous bytes; file-backed mapped pages recorded separately). Exact target command:

```text
ramforge serve --bounded-cpu --context 64 --threads 2 --ram 8G \
  --device cpu --gpu-layers 0 --batch 1 --ubatch 1 \
  --kv-type-k f16 --kv-type-v f16 --flash-attn auto \
  <target-shard-1>
```

Requests (`evidence/requests.jsonl`): `capabilities`, `status`, `bounded_cpu`, generate explicit `[1]` max 2 greedy, generate text `café naïve — résumé` max 2 greedy, `status`, `bounded_cpu`, `unload`, `bounded_cpu`, `status`.

### 4.2 Results

| Item | Run A (`target_A_stdout.jsonl`) | Run B (`target_B_stdout.jsonl`) |
|---|---|---|
| Process exit / wrapper breach / elapsed | 0 / none / 32.895 s | 0 / none / 27.963 s |
| Capabilities | `inference_execution_supported=true`, `bounded_cpu_inference_supported=true`, reason null, `tokenizer_contract=provider-native tekken-num3`, `n3_experiment_authorization=null`, bounded-only note present | same |
| Contract capacity stage | `bounded-cpu-inference-validated (greedy/single-sequence/file-backed)` | same |
| Effective config/status | context 256, batch 1, ubatch 1, sequence 1, threads 2/2, KV f16/f16, CPU, GPU layers 0, 40 CPU layers, model instance 1, context 1, errors `[]` | same |
| Admission | `admitted`, `unknowns=[]`, fingerprint `fnv1a64:55398542d5526abb:size=53382844864`, file bytes `53,382,844,864`, payload `53,363,567,164`, file-backed model bytes `53,382,844,864`, anonymous required `864,755,712`, headroom `268,435,456`, required+headroom `1,133,191,168`, host available `7,386,206,208` | `admitted`, `unknowns=[]`, anonymous required `864,755,712`, host available `6,607,663,104` |
| Post-load/context residency | 1,048 host, 1,048 file-backed, 0 non-host/non-file-backed, tensors `53,363,567,164` B, observed context `59,441,152`, compute `2,095,840`, total `61,536,992`, within admission `true` | same |
| Explicit generate `[1]` | token IDs `[1035, 1032]`, text `"# "`, prompt 1, generated 2, stop `max_tokens`, generation phase ns: prompt `5,678,056,988`, decode `2,298,304,494`; stats anon `69,533,696`, swap `611,241,984`, PSS `6,407,552,000` (`file 6,338,018,304`, `anon 69,533,696`), RSS `715,706,368 → 6,410,489,856`, storage reads `13,595,148,288` | identical IDs/text/stop; anon `126,296,064`, swap `554,475,520`, PSS `6,343,489,536`, RSS `716,103,680 → 6,346,194,944`, storage reads `13,660,803,072` |
| Text prompt generate | 7 prompt tokens, IDs `[1266, 1035]`, text `"\n\n#"`, generated 2, stop `max_tokens`, phase ns: prompt `17,980,055,521`, decode `2,698,012,469`; stats anon `67,145,728`, swap `613,625,856`, PSS `6,484,875,264` (`file 6,417,729,536`, `anon 67,145,728`), RSS `6,414,200,832 → 6,487,146,496`, storage reads `11,891,560,448` | identical IDs/text/stop; anon `68,390,912`, swap `612,380,672`, PSS `6,694,877,184`, RSS `6,351,626,240 → 6,697,439,232`, storage reads `17,303,994,368` |
| Repeat determinism | `repeat_comparison.json`: token IDs, decoded text, stop reason equal across fresh processes for both generate requests | — |
| Wrapper facts | min host available `7,170,969,600`; peak anon footprint `680,775,680` (< guard `778,280,140` and admission `864,755,712`); peak file-backed `7,097,462,784`; peak total RSS `7,143,411,712`; peak swap `642,113,536` | min host available `6,608,400,384`; peak anon footprint `680,779,776`; peak file-backed `7,268,790,272`; peak total RSS `7,336,968,192`; peak swap `630,345,728` |
| Unload report | `ready → terminated`; mappings `2 → 0`, mapped `53,363,580,928 → 0`; model/session/tokenizer absent; model lifetime quiescent/idle; context synchronized; RSS `6,494,695,424 → 236,986,368`; PSS `6,492,555,264 → 234,846,208`; anon `68,091,904 → 217,460,736`; `errors=[]` | `state_after=terminated`, mappings `2 → 0`, model/session/tokenizer absent, `errors=[]`, RSS `6,705,893,376 → 237,588,480`, anon `69,341,184 → 218,677,248` |
| Post-unload `bounded_cpu`/status | admission/residency cleared; contract still describes plan; last unload report retained; state `terminated`, IDs null, errors `[]`, RSS `237,133,824` | same class of state (post-status `terminated`) |

Interpretation: the target was executed through the standard service/CLI path **Integrated** with no N3 authorization, and the minimal inference result is **Hardware-validated** at the same two-token greedy, context 64/effective 256, single-sequence, file-backed CPU scope as N3. Peak total RSS is dominated by read-only mapped model pages faulted during decode (file-backed, reclaimable); anonymous footprint (`RssAnon + VmSwap`) stayed below the 90% guard and admission allowance while shared-host swap pressure moved some anonymous pages out and back. Process RSS drop on unload is partial in-process (allocator retention); process exit is the release boundary.

### 4.3 Other-model regression (Integrated + Hardware-validated, separate model)

`DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` (architecture `deepseek2`, MoE, 27 layers, 10,364,416,768 B; explicit `attention.key_length=192` / `value_length=128`):

```text
ramforge serve --bounded-cpu --context 64 --threads 2 --ram 8G \
  --device cpu --gpu-layers 0 <deepseek-gguf>
```

Same `requests.jsonl`. Result (`evidence/other_model_deepseek_stdout.jsonl`, `other_model_deepseek_wrapper.json`): exit 0, 7.838 s, capabilities `inference_execution_supported=true`, bounded admitted with `host_anonymous_required_bytes=876,093,440`, residency verified, contract stage `inference-execution-validated` (general forgeCORE execution is already supported for `deepseek2`), explicit `[1]` → `[185, 185]` (`"\n\n"`), text prompt → `[315, 284]` (`" de l"`), unload `terminated`, mappings removed, peak anonymous footprint `203,296,768` B, peak file-backed `5,863,452,672` B, min host available `8,337,747,968` B, no breach/leftovers. This confirms the generic service path preserves existing supported-architecture behavior while exercising a different MoE metadata layout; it is not a target-quality or cross-architecture benchmark claim.

Fail-closed check: `SmolLM2-135M-Instruct-Q4_K_M` through `serve --bounded-cpu` exited 1 in 0.201 s with `bounded CPU admission rejected (required_resources_unknown)` because explicit `key_length`/`value_length` metadata is absent; no native load occurred (`evidence/failclosed_smollm2_*`). No safety rule was relaxed to make more models pass.

## 5. Capability and claim boundary

- **Implemented:** architecture-capability registry split, generic plan/policy validation, service gate/capabilities/contract updates, CLI support/inspect/plan fields, JSON-lines `bounded_cpu`/unload-report exposure.
- **Automated-tested:** synthetic metadata (including non-target fingerprint/model path), missing policy, invalid metadata variants, GPU/sequence/repack/policy/shape rejections, N3 regression updates, existing support/onboarding/serialization/workspace suites (1,338/0/144).
- **Hardware-validated:** target two-token greedy explicit-token and provider-native text-prompt generation through `serve --bounded-cpu` in two fresh processes with deterministic outputs, admission/residency, measured memory/fault observations, clean unload/mapping removal, artifact/provider/native integrity; other-model DeepSeek MoE bounded serve regression.
- **Integrated:** standard `serve --bounded-cpu` JSON-lines path; no test-only bypass; N3 authorization absent.
- **Unsupported / still fail-closed:** `nemochonk` full/general forgeCORE run, GPU/CUDA, CUDA paged-KV, continuous/multi-sequence/speculative, unbounded execution, unregistered or metadata-unknown bounded plans (e.g., missing explicit KV dimensions).
- **Untested / not claimed:** long prompts/generation, non-greedy sampling, batch/context beyond the recorded scope, logits checksum equality through the generic path (N3 logits evidence remains in the N3 report), cross-host/cross-thread bitwise determinism, model quality, throughput/performance, production readiness, manual validation, and async expert-transfer overlap for this target.
- **Precise remaining blockers:** promoting `nemochonk` general/forgeCORE execution remains a separate reviewed decision requiring broader validation evidence; CUDA/GPU target execution is blocked by the 4 GiB VRAM vs 53.38 GB artifact shape (and no target async-expert integration is claimed); no provider/native change is requested by this work.

## 6. Reproduction checklist

1. Check out baseline `1f4e8db` + code commit `03311ed`; verify `forgeCORE` pin/native with `FORGE_LLAMA_DIR=<canonical-native> sh scripts/verify-native-r124.sh --skip-cuda` (exit 0).
2. Build debug CLI with canonical native (`cargo build -p ramforge-cli --offline --locked`); verify binary SHA-256 `aca83283...` (or rebuild hash if toolchain differs).
3. Capture target stat + SHA-256 pre; run guarded `serve --bounded-cpu` command from §4.1 twice with `requests.jsonl`; confirm exit 0, admission admitted/unknowns empty, residency verified, outputs `[1035,1032]`/`"# "` and `[1266,1035]`/`"\n\n#"`, unload mappings `2→0`, no `ramforge` process remains.
4. Capture target stat + SHA-256 post (equal) and native verifier post (exit 0).
5. Run `cargo test --workspace --offline --locked` (expect 1,338/0/144 with fixture env unset), `cargo check --workspace --all-targets --offline --locked`, `cargo clippy --workspace --all-targets --offline --locked`, `git diff --check`.

## 7. Evidence files

In `evidence/`:

- `target_A_stdout.jsonl`, `target_B_stdout.jsonl` — complete JSON-lines events from both fresh target `serve` runs.
- `target_A_wrapper.json`, `target_B_wrapper.json` — external guard summaries/peaks.
- `repeat_comparison.json` — cross-run token/text/stop equality.
- `serve_guard.py`, `requests.jsonl` — guarded wrapper and exact JSON-lines request sequence.
- `other_model_deepseek_stdout.jsonl`, `other_model_deepseek_wrapper.json` — other-model MoE bounded serve regression.
- `failclosed_smollm2_stdout.log`, `failclosed_smollm2_stderr.log`, `failclosed_smollm2_wrapper.json` — fail-closed missing-metadata admission check.
- `fc_async04_inspect_extract.json`, `fc_async04_plan_extract.json` — compact capability/plan inspection extracts for the target.
- `native_verify_pre.txt`, `native_verify_post.txt`, `artifact_integrity_pre.txt`, `artifact_integrity_post.txt`, `binary.sha256`, `code_commit.txt`.
- `workspace_tests.log`, `workspace_check.log`, `clippy.log`.

Full un-compacted run logs (including target `stderr` native loader metadata logs) are retained outside the repository at `/home/neon/Documents/CODE LOCAL/forge/fc-async-04-evidence/`.
