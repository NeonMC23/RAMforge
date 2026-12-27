# FC-ASYNC-13 — Practical NemoChonk inference & mixed-placement assurance: fail-closed hardening and deferred GPU validation campaign

**Date:** 2026-12-27
**Baseline public `main`:** `f2d6def4780ee38c47d5c4b6dbcb4f9342907349` (FC-ASYNC-12 merged tree). Branch `campaign/fc-async-13-practical-inference-assurance`; code hardening commit `999b08a8ca768bf44e1d24165516fc3abb3f4ebe`; docs/evidence committed separately on the same branch and fast-forwarded to `main` (no force, no history rewrite, no empty commits).
**Status:** **Hardening and deferred-campaign consolidation complete; all GPU-dependent validation is DEFERRED / NOT TESTED.** The user explicitly directed that Satisfactory/host gaming must not be interrupted or asked to release VRAM, and that practical inference, hardware validation and performance measurements be deferred to a later dedicated validation campaign. No practical inference readiness, throughput, sampling-hardware, DeepSeek-GPU, external-strategy-GPU, resource-margin or production claim is made.
**Pins/artifacts (unchanged):** forgeCORE `fce6ffce74214aef90be996d4854395aaf85ca02`; native b13531 `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c` (14/30); CUDA artifact `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`; native verifier exit 0. No forgeCORE/native/model/Cargo.lock change.

## 1. What was completed without exclusive GPU access

### 1.1 Fail-closed mixed-placement hardening (generic RAMforge code)

Code review of the FC-ASYNC-12 mixed-placement path (`gpu_execution.rs` admission/geometry/residency + `inference_service.rs` host-pattern construction/post-load verification) found one concrete fail-open edge and one discovery-consistency gap:

1. **Empty expected host tensor set could report verified.** `verify_host_resident_expert_residency` computed `verified = expected_names.len() == tensor_count == 0 && all_flags_true`; an empty expected list therefore produced `verified=true`, proving nothing. This could hide a discovery/configuration failure for a routed or MoE-only host placement. It now marks empty expected sets as failed verification (`all_* = false`, explicit detail, `verified=false`). Valid nonempty placements are unaffected.
2. **MoE-only host tensor discovery was not checked against admission counts.** `inference_service.rs` now computes the expected non-expert host tensor count from the admitted MoE-only layer accounts (`tensor_count - routed_expert_tensor_count`) and refuses to build/load patterns when discovered exact names do not match that count. It also requires nonempty names and patterns for nonempty MoE-only layers instead of only checking patterns when names happened to be nonempty.

Only `crates/ramforge-runtime/src/gpu_execution.rs` and `crates/ramforge-runtime/src/inference_service.rs` change (`+43/-2` lines). No public API/ABI break, model-name/fingerprint check, new scheduler/cache/concurrency subsystem, placement change, cache formula change or native/provider change. The FC-ASYNC-12 throughput implementation and all admission/cache/lifecycle contracts are preserved.

### 1.2 Automated and static validation (CPU/unit; no GPU workload acceptance)

- `cargo test -p ramforge-runtime --lib gpu_execution::tests --offline --locked` (allocator env): **16 passed / 0 failed / 0 ignored**, including the added fail-closed empty-expected-set assertions in `host_resident_patterns_are_exact_and_residency_verification_is_fail_closed`.
- Full CUDA-linked workspace `cargo test --workspace --offline --locked --no-fail-fast -- --test-threads=1` (allocator env): **1,398 passed / 0 failed / 159 ignored across 48 targets** on both the baseline `f2d6def` tree and the hardened `999b08a` tree.
- `cargo check --workspace --all-targets --offline --locked` exit 0; `cargo clippy --workspace --all-targets --offline --locked` exit 0 (181 warning lines, 0 errors; known non-blocking `type_complexity` in the host-placement closure and pre-existing warning classes); scoped `rustfmt --edition 2021 --check` on modified runtime files and `git diff --check` exit 0.
- Native verifier `scripts/verify-native-r124.sh --root "/home/neon/Documents/CODE LOCAL/forge/native"` exit 0 (7 required CUDA symbols; native pin/patch-series/artifact verified).
- Model/registry inspection: local `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` remains a registered MoE regression target; local `Qwen3.8-...-IQ2_M` declares unsupported architecture `qwen4exp` (`architecture_registered=false`, `gpu_execution_supported=false`) and is rejected by the capability gate before model load (`UnsupportedArchitecture`), preserving fail-closed behavior and documenting why it is not a generic mixed-placement fixture. No other local compatible MoE fixture exists.
- Binary provenance (compiled, not hardware-validated): baseline `f2d6def` build `baseline13_ramforge` SHA-256 `8c2f948eb16da9ecea10fafe1f641f3f82133c9b03ab2abd0f646eb3eb75ae24`; hardened `999b08a` build `fc13_candidate_ramforge` SHA-256 `6ac69f04511254a68c2fdb3fb8e1b52cfcbdf3c58afa97da5e36b6f4cea3e038`. Binaries are not committed.

### 1.3 GPU-dependent work explicitly DEFERRED / NOT TESTED

All practical NemoChonk inference, live mixed-placement verification, sampling, repeated requests, context-limit/context-growth runs, resource-margin runs, fallback generation, DeepSeek live GPU regression, external-strategy live regression, lifecycle/unload hardware runs and performance comparisons are **DEFERRED / NOT TESTED** for FC-ASYNC-13. The RTX 3050 is actively used by the user's game (~2 GB VRAM plus desktop, leaving ~1.5 GB free; FC-ASYNC-12's target 38-layer placement needs ~3.72 GB free). No GPU service/model-load workload was run for acceptance after that direction was confirmed.

A small number of load-only admission probes and CLI fail-closed checks were run before the deferral instruction was finalized; they are archived only under `/var/tmp/fc-async13-evidence/` and **excluded from FC-ASYNC-13 acceptance evidence**. They are not used for any readiness, correctness or performance claim.

## 2. Deferred validation requirements for the dedicated future campaign

The campaign must run only in a dedicated window with exclusive GPU access (game/desktop VRAM released by the user), recorded host load/page-cache conditions, and unchanged provenance. Prepared request sets and `analyze_session.py` are archived under `evidence/campaign/`.

### DV-01 — Provenance, controls and environment
- Rebuild from the published FC-ASYNC-13 commit (or later published fix), record binary SHA-256, model shard SHA-256/sizes, native/forgeCORE pins, `git status`, remote HEAD; evict model pages (`page_residency.py --evict`) and record `mincore` 0.0%; record start load, free VRAM/host memory, desktop/other GPU processes; use explicit flags `--device gpu --gpu-auto-layers --gpu-expert-residency --context 8192 --threads 2 --batch 8 --ubatch 8 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off`.
- Confirm exclusive access so mixed placement (not low-VRAM fallback) is selected. Never intentionally pressure system memory or kill other workloads.

### DV-02 — Comparable FC-ASYNC-12 reference workloads
Run and record prefill latency, startup vs steady decode distributions, tokens/s, generated token IDs/text, stop reason, CPU/GPU activity, storage/`rchar`/direct-I/O/cache hits/misses/slots, admission projection/remaining headroom, anon+swap peaks, GPU peaks, mapping counts and clean unload for:
- 8-token prompt + 32 tokens (`requests_decode32.jsonl`);
- 8-token prompt + 64 tokens (`requests_decode64.jsonl`);
- 62-token prompt + 8 tokens (`requests_profile61.jsonl`);
- 132-token prompt + 8 tokens (`requests_profile132.jsonl`);
- 532-token prompt + 16 tokens where practical (`requests_profile532.jsonl`).
Compare against FC-ASYNC-12 archived measurements only as reference context; record actual host-state variability rather than assuming identical timings. Preserve the disclosed near-tie output caveat for the synthetic 32/64 prompt and verify deterministic per-placement repeats.

### DV-03 — Practical NemoChonk generation
- Short prompt + 128 greedy tokens (`requests_practical_short128.jsonl`).
- Substantial prompt (~200+ words) + 128 greedy tokens (`requests_practical_substantial128.jsonl`).
- Long generation 256 tokens (`requests_practical_long256.jsonl`), plus optionally ≥512-token sustained run if practical.
- Separate prefill, startup decode (first/early tokens), steady-state decode (exclude first 4 samples; report median/p90/mean/max) and tokens/s; record full token IDs/text and stop reason (`max_tokens`, `eos`, `context_length`).
- Validate coherent output behavior, no truncation/duplication/corruption, and output parity where comparable; do not claim quality guarantees beyond recorded evidence.

### DV-04 — Repeated requests and lifecycle stability
- Same-process request sequence `requests_repeat64.jsonl` (short prompt 64 tokens, different prompt 32 tokens, same short prompt 64 tokens) plus fresh-process control `requests_fresh64.jsonl`; compare greedy IDs/text equality, per-request stats, memory trend/leaks, native cache cumulative hits/misses, residual state and clean unload.
- Verify repeated requests clear/rebind KV state correctly (no stale tokens/state), no mapping growth, no stale cache corruption, no outstanding jobs; unload reports `terminated`, `errors=[]`, mappings 4→0 (DeepSeek 2→0, external 3→0), process exit and no leftover process.
- Add a reload cycle (load → generate → unload → fresh load → generate) if campaign time permits.

### DV-05 — Sampling behavior
- Use `requests_sampling.jsonl`: greedy 32 tokens; two `temperature=0.7, top_k=40, top_p=0.9` samples (expect valid stochastic variation; token IDs may differ); two `temperature=0.7, top_k=1` samples (must be deterministic and ideally equal greedy token IDs for identical prompt/context).
- Use `requests_sampling_recovery.jsonl`: invalid `temperature=-1` then invalid `top_k=0` must return errors; subsequent valid greedy request must succeed and match fresh greedy output.
- Record distinction between expected stochastic variation and correctness failures; service JSON-lines sampling path uses an unseeded RNG (`Sampler` thread RNG), so no reproducible-seed claim without an explicit seed contract.

### DV-06 — Context growth, termination and recovery
- Context-limit run: `--context 256` with `requests_context_limit256.jsonl` (132-token prompt +160 requested → `stop_reason=context_length`; then [1]*8 +4 tokens in same process must succeed after KV clear).
- Context-growth placement matrix: `requests_short32.jsonl` at `--context 8192`, `16384`, `32768` (and optionally 65536 if VRAM/host admission allows): record selected layers/MoE-only/cache/bound/device state/cache shrink or legacy fallback, admission pass/reject, output, resource peaks, unload.
- Verify prompt longer than/equal to context fails cleanly at request time as configuration; verify context termination leaves service reusable.

### DV-07 — Mixed-placement admission and tensor-buffer correctness
On the target balanced run (expected at ~3.72 GB free: 38 device layers, MoE-only `[3..23]`, full `24..39` + output, all 28 routed layers native cache, 238 slots, cache target 942,538,752 B/admitted ≤801,743,232 B, bound 16):
- Verify admission fields: model projection 2,381,835,904 B; observed GPU model ~2,381,801,216 B; context observed ~934,197,504 B including cache; compute ~8,585,216 B; observed total ~3,324,583,936 B within admission; device remaining/headroom computed; host required and anon peaks below limits.
- Verify residency/JSON memory readback: `effective_gpu_layers=38`, `gpu_transformer_layers=37`, `cpu_transformer_layers=3`, `layer_devices=[cpu×3, gpu×37]`, output CUDA0; `host_resident_experts` 56 tensors / 47,915,728,896 B / host=true / file_backed=true / not_cuda_device=true / verified=true; `moe_only_host_tensor_count=536`, bytes 1,852,624,308, verified=true; memory per-layer entries show layers 3..23 only `CPU_Mapped` host/file-backed, layers 24..39 CUDA0 non-expert + CPU_Mapped routed experts, dense layers 26/31/35/38/39 CUDA0, output CUDA0, token embedding CPU_Mapped; native stderr `28 layers, mxfp4: 238 slots`.
- Confirm KV/state placement is hybrid layer-split (device layers 3..39, host 0..2) and matches admission.
- Exercise the new empty-tensor fail-closed guard and MoE-only count consistency via unit tests (already passing) and verify live placement still verifies true (no regression).

### DV-08 — Resource margins, overrides and fallback
- Test multiple available-VRAM levels without dangerous pressure (e.g. natural/controlled desktop allocation or dedicated windows): ~3.72 GB+ target balanced; ~3.2–3.5 GB balanced with reduced cache but still 38 layers if base+floor fits; ~2.9 GB and ~1.5 GB legacy fallback selections; admission rejection if insufficient for safe placement. Record selected layers/cache/bound/retention_target/moe_only and observed GPU total; confirm fail-closed before native load when unsafe.
- Host memory pressure: bounded controlled run only; verify host admission accounting/guard behavior, no OOM/swap thrash; do not stress system-wide memory.
- Explicit overrides: `--gpu-layers 24 --gpu-moe-cache-mib 262` (legacy explicit placement, bound 8, no balanced), `--gpu-auto-layers --gpu-moe-cache-mib 512` (explicit cache semantics), auto with tiny explicit cache (`--gpu-moe-cache-mib 1` → fallback layers/cache 0), explicit 38 layers with insufficient cache/VRAM rejection; verify overrides do not silently engage balanced placement.
- Fail-closed checks: batch/ubatch 17 and batch 64 `InvalidPlan`; explicit 1 MiB `MoeCacheBudgetTooSmall`; explicit 261 MiB `PrefillBatchAboveMoeCacheLimit`; explicit 262 MiB/38 layers admission rejection where over budget; no native load on rejected configs.

### DV-09 — Generic regression beyond NemoChonk
- DeepSeek-Coder-V2-Lite: verify full-placement retention 28/28 layers, cache 984,023,040 B, bound 16, native slots 78+91, 338 hits/910 misses, outputs `[185,300,17827,185]`/`"\n    ],\n"` repeated, observed GPU 1,765,570,688 B within admission, clean unload 2→0; verify layout groups q8_0/q5_0 and no balanced/MoE-only engagement.
- External-device strategy: `--gpu-expert-strategy device-model-external-residency --context 64 --batch 1 --ubatch 1`; 4/41 layers, cache 0, projected model 2,962,796,800 B, outputs `# `/`\n\n#`, provider async lifecycle/residual clean, unload 3→0; confirm no balanced placement engaged.
- `qwen4exp` unsupported local model remains rejected by capability gate before model load; document no compatible additional MoE fixture locally. Unit tests cover two layout groups, retention target formula, overflow regression, MoE-only projections/patterns and fail-closed residency.

### DV-10 — Performance and evidence assessment
- Record tokens/s, per-token timing distribution, CPU cores/GPU utilization/power/temp, storage reads, native direct-I/O/hit-rate, anon/swap, GPU peaks, admission remaining, lifecycle; compare FC-ASYNC-12 reference only with explicit host-load/page-cache differences.
- Assess whether practical runs expose a concrete blocker requiring a generic fix; do not pursue another throughput optimization without evidence.
- Separate automated tests, hardware observations, inconclusive experiments and manual validation (manual remains NOT TESTED unless explicitly performed). Publish fast-forward updates and synchronize docs/issues/Hub.

## 3. Known uncertainties, assumptions and potential regression risks

| ID | Risk / uncertainty | Status / mitigation |
|---|---|---|
| R1 | Combined exact `tensor_buft_overrides` patterns for routed + MoE-only tensors at native runtime | FC-ASYNC-12 ran 56 routed + 536 MoE-only host tensors successfully; FC-ASYNC-13 hardware verification deferred. |
| R2 | Host file-backed MoE-only tensors under page-cache pressure and longer prompts | CPU/mmapped storage dominated FC-ASYNC-11/12; practical resource-margin runs deferred. |
| R3 | Context growth changes balanced cache/full-layer selection; low-VRAM fallback live generation | Static fallback logic tested in unit tests; live multi-context/low-VRAM runs deferred. |
| R4 | Sampling JSON-lines path uses unseeded RNG; stochastic variation vs correctness | Sampler code reviewed; top_k=1 deterministic expectation and invalid-config recovery planned in DV-05. |
| R5 | Repeated requests may expose stale KV/cache/mapping state | Service clears KV per request when native KV cache absent; live repeat/context-limit/reload validation deferred. |
| R6 | Post-load GPU buffer check validates total operational allowance and per-layer device readback, but not independent component-level GPU model/context equality | Existing guards cover placement/layer/residency; assess during DV-07/DV-08; strengthen only with hardware evidence. |
| R7 | Empty expected host tensor verification formerly passed vacuously | Fixed generically in `999b08a`; unit assertion added; valid paths re-tested in workspace. |
| R8 | MoE-only exact name discovery could diverge from admitted non-expert tensor count | Fixed generically in `999b08a` (exact count check + nonempty requirement/patterns); hardware live verification deferred. |
| R9 | Unsupported `qwen4exp` and other unvalidated architectures | Capability gate rejects before model load; no model-name exceptions; generic applicability tested via unit fixtures + DeepSeek deferred live regression. |
| R10 | External GPU/desktop contention invalidates timings/placement and can force fallback | Dedicated exclusive GPU window required; record load/free and verify selected placement before measurement. |

## 4. Non-claims

- **Practical inference readiness is NOT established for FC-ASYNC-13.**
- **No FC-ASYNC-13 GPU hardware validation, performance, sampling-hardware, context-limit, repeated-request hardware, low-VRAM live generation, DeepSeek-GPU or external-strategy-GPU result is claimed.**
- No production, quality, universal MoE compatibility, quiet-host benchmark or manual validation claim; **manual validation NOT TESTED**.
- FC-ASYNC-12 hardware results remain the last accepted hardware evidence for the mixed-placement implementation; the two hardening changes are generic fail-closed checks with unit/workspace coverage, not new placement/throughput behavior.

## 5. Publication, issue and Hub synchronization

- **Branch/commits:** `campaign/fc-async-13-practical-inference-assurance` from `f2d6def`; code commit `999b08a8ca768bf44e1d24165516fc3abb3f4ebe`; docs/evidence committed separately on the same branch; normal fast-forward push to public `main`, no force/history rewrite/empty commits.
- **GitHub issue:** https://github.com/NeonMC23/RAMforge/issues/56 — FC-ASYNC-13 (open; GPU validation deferred). Project #6 item `PVTI_lAHOBCifs84BwXpczhVksWc`, Repository Scope RAMforge, Workstream GPU, Priority High, Work Type Feature, Owner RAMforge, Roadmap Milestone `FC-ASYNC-13`, Status **Deferred**; Project #6 README records the published hardening and deferred campaign.
- **Evidence:** report `evidence/` includes automated test/check/clippy/native logs, capability inspection, binary hashes and `evidence/campaign/` request sets + analyzer; durable working archive `/var/tmp/fc-async13-evidence` retained for audit (pre-deferral load-only probes excluded from acceptance evidence). No binaries are committed to Git.
- **Pins/artifacts:** forgeCORE `fce6ffce...`, native `517de4be...`, manifest `c6a3ac77...` (14/30), CUDA `a64c20eb...` verified unchanged; model shard sizes/hashes inspected unchanged.
