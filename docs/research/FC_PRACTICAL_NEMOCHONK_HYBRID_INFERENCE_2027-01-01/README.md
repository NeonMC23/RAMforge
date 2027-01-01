# FC practical NemoChonk hybrid inference — real prompt/decode acceptance, generic default MoE batching and bottleneck evidence

**Date:** 2027-01-01
**Baseline public `main` at campaign start:** `1ccd1c0b259238463c1fbd68a84f80cd558ee20d` (FC-TRANSFER-LIFECYCLE consumer integration). During the campaign concurrent public main advanced to `341734782378278c8f476b5b3f6e7af53e4084e2` (dynamic-expert callback upload lifecycle integration); the campaign branch (`campaign/nemochonk-hybrid-inference`, isolated worktree `/var/tmp/ramforge-nemochonk-hybrid`) was rebased onto that parent and hardware evidence below was rerun/rebuilt on the published source (`d4430f3`, binary SHA-256 `321ee39b...`), with compile/targeted tests rechecked after rebase.
**Status:** **Bounded RTX 3050 practical NemoChonk generation PASSED with measured placement, memory, transfer/cache and lifecycle evidence; generic default batching fix implemented and validated.** This is a bounded small-context acceptance result on the 4 GiB RTX 3050 with partial GPU placement and host-resident MoE weights, not a full-GPU or quality/production claim.
**Unchanged pins/artifacts:** forgeCORE `2be18b38a3416c02d064f03235defc17a16af0b1`; native upstream `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; 16-patch/30-file manifest `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`; separated CUDA artifact `f5d3ea1852b517ace68e3581a32ffb11ca637f17c0981c1353277dd2b27084c4`; native verifier exit 0. No forgeCORE/native/model/Studio/Cargo.lock change.

## 1. What was implemented

### 1.1 Generic bounded default batching for GPU MoE service serving

Starting public `main` failed on the standalone `ramforge serve --device gpu --gpu-auto-layers --gpu-expert-residency` path when the user did not pass `--batch`/`--ubatch`: native defaults resolved to `batch=2048 ubatch=512`, which exceeded the host-resident MoE-cache prefill admission bound (`16` tokens) and was rejected as `InvalidPlan` before load.

The CLI now applies geometry/strategy-derived defaults after GPU policy construction and before runtime-plan resolution (**`crates/ramforge-cli/src/main.rs`**, helper `apply_gpu_moe_default_batch_bounds`; **`crates/ramforge-runtime/src/lib.rs`** re-exports `HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS`):

- `HostResidentMoeCache` with automatic cache sizing and **both** `--batch` and `--ubatch` unspecified → `16/16` (the existing host-resident cache lookup bound);
- `DeviceModelExternalResidency` with both unspecified → `1/1` (the external device-model path is single-token by construction);
- **any explicit `--batch` or `--ubatch`** leaves both fields untouched so existing explicit behavior, validation and fail-closed rejection are preserved;
- no model-name/fingerprint branch, no runtime/admission/cache formula change, no public Rust API or ABI break, no forgeCORE/native change. Scope is the GPU MoE `serve` path, the only CLI command exposing these GPU/MoE flags.

CLI help text now documents the bounded GPU MoE default. A unit test covers automatic-cache, external, explicit-batch, explicit-cache-policy and CPU/no-policy cases.

### 1.2 Why no default policy change was made from the baseline investigation

The prior campaign left balanced MoE-cache priority as default and batch/ubatch 16 as the host-resident auto-cache default. This campaign rechecked `working-set-first` on the 128-token acceptance prompt: it changed cache `848,994,688 → 942,538,752 B` (253→281 slots) and decode `54.577 → 53.598 s` (~1.8% faster) with identical output, but on the 62-token prompt + 8-token decode it was slower (`14.417` vs `13.744 s`) with identical output. No default-priority change is justified.

Batch 16 was confirmed correct for host-resident auto cache: explicit baseline `--batch 16 --ubatch 16` gave `prompt 4.044 s / decode 55.633 s / 93.497 GB`, and the fixed default-invocation run resolved to graph `pp bs=16` and gave the same output. Prompt timing improvement over the default batch-8 baseline is attributable to the batch-16 path under shared-host variation, not a new kernel/cache optimization.

## 2. Real NemoChonk end-to-end acceptance

**Model:** `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (2 shards, 49,524,185,280 B + 3,858,659,584 B; SHA-256 `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d` / `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4`).
**Environment:** RTX 3050 Laptop 4 GiB (driver 620.85.02, CUDA 13.5.37), desktop ~122 MiB VRAM, 3,770,023,936 B free at admission; 15 GiB host RAM; Intel i5-11400H; shared host load 3.7–139/90+ during runs (not a quiet benchmark). Model pages evicted before runs (`mincore` 0.0%). Service flags: `--device gpu --gpu-auto-layers --gpu-expert-residency --context 8192 --threads 2 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off` and **no `--batch`/`--ubatch`** for the fixed default-path acceptance run.

**Acceptance request:** prompt `"Memory bandwidth limits inference for large mixture-of-experts models on a laptop because"` (16 prompt tokens), `max_tokens=128`, `temperature=0.0`.

**Result (fixed default-invocation binary):** completed `128` generated tokens, stop reason `max_tokens`, with coherent continuation beginning:

> ` the model weights must be read from RAM or storage for every token. This is a common bottleneck when running models like Mixtral 8x7B or Qwen2.5-72B on consumer hardware. ...`

The 128 token IDs and full text are **byte-for-byte identical** to the baseline default binary and the baseline explicit-batch-16 run. First 16 IDs: `[1327, 3871, 44098, 4714, 1527, 5325, 1848, 29563, 1717, 15283, 1476, 5904, 11435, 1046, 3055, 1460]`. Full records: `evidence/{baseline,final}_acceptance128_stdout.log`.

| Metric (16+128) | Baseline default (`1ccd1c0`) | Final fixed default | Baseline explicit 16/16 |
|---|---:|---:|---:|
| Effective batching / graph | native 2048/512 → public binary failed; explicit 16/16 or prior default 8/8 used | default resolves **16/16**, graph `pp bs=16` | explicit 16/16, graph `pp bs=16` |
| Prompt processing | 8.919 s (batch-8 run) | 4.549 s | 4.044 s |
| Decode (128 tokens) | 54.577 s / 2.327 tok/s | 46.832 s / 2.712 tok/s | 55.633 s |
| Process storage read | 94.712 GB | 93.457 GB | 93.497 GB |
| Native MoE cache hits / misses | 10,973 / 27,352 (28.63%) | 10,807 / 24,753 (30.39%) ≤8 + 0 / 2,209 >8 | same as final fixed default |
| Native direct I/O | 87,184.50 MiB | 85,941.38 MiB | 85,941.38 MiB |
| Peak process RSS / anon+swap | 3.94 GB / 877.9 MB | 4.60 GB / 878.3 MB | 4.58 GB / 878.3 MB |
| Peak observed GPU memory | 3,747,610,624 B | 3,654,287,360 B | 3,730,833,408 B |
| Unload | terminated, errors `[]`, mappings 4→0 | terminated, errors `[]`, mappings 4→0 | terminated, errors `[]`, mappings 4→0 |

Timing differences are observations under differing host load; the robust comparisons are identical output, effective `16/16` resolution, placement/cache equivalence to explicit batch 16, and clean lifecycle.

**Placement/admission (both baseline and fixed):** admitted 38/41 control layers (`effective_gpu_layers=38`, 3 CPU layers + 37 transformer GPU layers, output CUDA0); host-resident strategy; 28 routed layers (56 routed host tensors, 47,915,728,896 B verified file-backed/host/not-CUDA); MoE-only device layers `[3..23]` with 536 non-expert host tensors verified (1,852,624,308 B); balanced native MoE cache `848,994,688 B`, 28 layers / 253 slots (1.8%, 0.9 tokens worth); layers 3–23 CPU_Mapped-only, layers 24–39 CUDA0 non-expert + CPU_Mapped routed experts; projected total device `3,770,023,936 B`, post-context observed GPU buffers `3,383,304,192 B` within admission (`3,506,915,328 B` operational allowance). Full audit in `evidence/published_acceptance128_analysis.json`.

**Bottleneck:** 28 routed layers × 10 experts/token ≈ 280 expert demands per token against only 253 shared cache slots (≈1.8% of 14,336 layer-expert slots). That produced 24,753 + 2,209 misses and 85.9 GiB native direct I/O for 16 prompt + 128 decode tokens, about 2.1–2.3 tok/s. The model artifact is ~50 GB against 4 GiB VRAM, so full GPU residency is impossible; this host-resident cache/IO path is the measured bottleneck.

## 3. Lifecycle, sampling, context and regression evidence (final fixed binary)

- **Cooperative cancellation mid-generation:** after 3 streamed tokens (`" the"`, `" model"`, `" weights"`), `{"command":"cancel"}` produced terminal event `cancelled` in 0.443 s; unload reported `state_after="terminated"`, `errors=[]`, mappings 4→0, model/tokenizer/session absent; GPU free returned to 3,669 MiB baseline. `evidence/published_cancel_summary.json`.
- **Sampling and recovery:** greedy repeated deterministic; `temperature=0.7, top_k=40, top_p=0.9` produced two different valid continuations; `temperature=0.7, top_k=1` matched greedy deterministically; invalid `temperature=-1` and `top_k=0` returned configuration errors, and the following valid greedy request succeeded with the same IDs. `evidence/published_sampling_stdout.log`.
- **Context-limit termination/recovery (`--context 256`):** 132-token prompt + `max_tokens=160` generated 124 tokens and stopped `context_length`; the next request in the same process succeeded (`"# 2."` / 4 IDs) and unload was clean. `evidence/published_context_limit256_stdout.log`.
- **DeepSeek-Coder-V2-Lite regression:** same fixed binary selected 28/28 layers, strategy host-resident cache, native cache `984,023,040 B`, projected GPU `2,105,468,928 B`, observed GPU `1,773,569,664 B` within admission; repeated requests returned identical `[185, 300, 17827, 185]` / `"\n    ],\n"`; unload terminated/errors none, mappings 2→0. `evidence/published_deepseek_stdout.log`.
- **External device-model strategy regression:** with no explicit batch/ubatch the fixed default set `1/1`, selected 4/41 layers / 37 CPU layers, `device_model_external_residency`, cache 0, observed GPU `2,970,164,224 B` within admission; outputs `[1035,1032]` (`"# "`) and `[1266,1035]` (`"\n\n#"`) matched the prior regression; unload mappings 3→0. `evidence/published_external_stdout.log`.
- **Explicit batching preserved/fail-closed:** `--batch 17 --ubatch 17` rejected before native model load with `InvalidPlan: ... batch/ubatch in 1..=16 ... got ... batch=17 ubatch=17`. `evidence/published_batch17_stderr.log`. The unit test additionally checks explicit batch/ubatch/cache values are not rewritten.
- **Clean default load-only** succeeded with effective graph `pp bs=16` and clean unload (`fix1_loadonly` evidence in external archive; filename predates the final clean rebuild).

## 4. Automated/static validation

- `cargo check --workspace --all-targets --offline --locked`: **exit 0** (pre-existing warnings only); re-run after rebase onto `public/main` `3417347` also **exit 0** (`evidence/cargo_check_rebased.log`), and the targeted new unit test re-passed after rebase (`evidence/targeted_unit_test_rebased.log`).
- `cargo clippy --workspace --all-targets --offline --locked`: **exit 0, 0 errors, 188 warning lines** (same pre-existing warning classes/count; the three new-test `field_reassign_with_default` warnings found in the first lint pass were removed before the final pass; no new warnings in touched paths).
- New targeted CLI unit test `gpu_moe_default_batch_bounds_are_derived_without_overriding_explicit_values`: **1 passed / 0 failed** (`evidence/targeted_unit_test.log`).
- Workspace library suites (`cargo test --workspace --lib --offline --locked --no-fail-fast -j 1 -- --test-threads=1`): **1,322 passed / 0 failed / 8 ignored across 3 suites** (including CLI library 46/0, `ramforge-core` 159/0, runtime library 1,117/0/8; `evidence/workspace_lib_tests.log`).
- CLI unit binary: **5 passed / 0 failed** including the new targeted test (separate direct run; `evidence/cli_unit_tests.log`).
- CLI integration test binaries built in the isolated target (no fixture/GPU model env): **8 suites, 30 passed / 0 failed / 76 ignored** — `operational_lifecycle` 7/0/0, `runtime_status` 1/0/0, `soak_verify` 3/0/0, `enforce_ram` 17/0/24 ignored, `cuda_paged_status` 2/0/1 ignored, `staging_lifecycle` 0/0/12 ignored, `kv_sequences_real` 0/0/1 ignored, `runtime_real` 0/0/38 ignored (`evidence/cli_integration_tests.log`).
- Native verifier `scripts/verify-native-r124.sh --root /var/tmp/ramforge-native-n50-cpu16`: **exit 0** (unchanged pin/manifest/CUDA artifact; `evidence/native_verifier.log`).
- `git diff --check`: exit 0. Whole-file `rustfmt --check` still reports pre-existing formatting drift in untouched regions; the new helper/test blocks are formatted to match. A full all-target workspace test invocation was attempted on the isolated target but not completed under heavy shared-host link contention (an overlapping concurrent canonical sibling workspace test was left untouched); the workspace library suites and CLI integration binaries above are the exact automated test coverage claimed, and remaining integration/doc-test invocation is not claimed.

## 5. Limits, unresolved risks and remaining work

- This is **not** an instruction-following, reasoning or conversational-quality evaluation; it records one short-prompt 128-token greedy continuation and sampling behavior only.
- **Not tested / deferred:** long 256/512-token generation on the fixed default path, 16K/32K/64K context growth matrix, low-VRAM/fallback resource-margin matrix, host-memory-pressure tests, reload-in-same-process cycles, broad multi-model or manual validation, hardware fault injection, sustained/soak benchmarks. No production or performance-guarantee claim.
- Placement/correctness of the mixed CPU/GPU path is verified for the tested model layouts and resources only. Derived workload quality remains limited by the native cache/IO bottleneck; the highest-value next generic step is improving physical expert-cache hit rate or reducing host-backed expert I/O (e.g., workload/expert cache policy or explicit host-mapped expert path) with paired, fixed-host controls — not more placement tweaking.
- Host was heavily shared during measurements; timings are not a quiet-host benchmark. Tests/static checks are reported separately from hardware observations.

## 6. Evidence index

Evidence in `evidence/`: `comparison_summary.json` (all run metrics), published acceptance stdout/analysis JSON and filtered native logs, published sampling/context/DeepSeek/external/cancel logs, batch-17 rejection log, rebased build/check logs, request JSONL sets, copied drivers (`drive_profile.py`, `analyze_session.py`, `page_residency.py`, `run_cancel.py`), `binary_hashes.txt`, `native_verifier.log`. Full working evidence including all raw stderr/summary JSON remains at `/var/tmp/ramforge-nemochonk-evidence/`.
