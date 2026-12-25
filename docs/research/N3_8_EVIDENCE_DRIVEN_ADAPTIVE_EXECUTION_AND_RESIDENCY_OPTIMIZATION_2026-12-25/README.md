# N3.8 — Evidence-Driven Adaptive Execution & Residency Optimization

**Mission:** advance the validated N3.7 hybrid execution and asynchronous progress foundation into a more efficient, residency-aware runtime capable of making bounded, explainable execution decisions from trustworthy observations, reducing avoidable runtime cost, and remaining reliable under sustained workloads without weakening admission, safety, lifecycle, observability or provider/native ownership.

**Baseline:** N3.7 implementation `285495747d2cd5f2c1506486ca619fad24390bd6`, N3.7 public documentation/evidence HEAD `5fb9fdf9b291606ba915350a5f0795c0901d3bba`, report `docs/research/N3_7_SUSTAINED_HYBRID_EXECUTION_RESIDENCY_INTELLIGENCE_AND_ASYNCHRONOUS_PROGRESS_2026-12-25/README.md`. During the interval before N3.8, public `main` advanced to `a3e8121bf7cd8c98f68ecdd25db27147fcc34ab1` (FC-ASYNC-11: code `80a5f7f91d854dc3269b1e2f2167aec21f6da7dd`, docs `03d09c0`, evidence `59a320a`/`f12c7d1`/`a3e8121`), which remains the N3.8 implementation base and is preserved unchanged except for N3.8 changes.

**N3.8 implementation commit:** `6f046a4481a153566e8e5dae40be30fccd5e48e1`
**N3.8 docs/evidence publication:** this report, tracked evidence, docs index and roadmap are committed together; final public HEAD is recorded externally in `n3-8-evidence/verification/publication.txt`.

**Provider/native baseline (unchanged, read-only):** forgeCORE `fce6ffce74214aef90be996d4854395aaf85ca02` (open issue #20 FC-N3.6-01 remains open and was refined for N3.7 in comments 8049377072 and 8053316477; open issue #19 FC-N3.5-01 remains distinct and open); native llama.cpp/ggml `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; 14-patch/30-file manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`; CPU-only native verifier exit 0; NemoChonk/DeepSeek artifact sizes, mtimes and SHA-256 unchanged. No forgeCORE/native source, pin, patch, manifest or artifact change was made. No new forgeCORE handoff was needed; rationale is recorded in `provider-boundary-record-n38.md`.

**Official binary:** `c939dab3c343a9f675cb1ceffc4beb8d11c82818f2f1c0b2571df30edf164caf` (`n3-8-evidence/bin/ramforge-n3.8`, built from the final implementation tree).

**Evidence classes:** Implemented, Tested, Hardware-validated, Partially validated, Untested, Unsupported, Inconclusive.

## 1. Authoritative baseline, provenance and repository boundaries

- **Published N3.7 state:** implementation `285495747d2cd5f2c1506486ca619fad24390bd6`, docs/evidence `5fb9fdf9b291606ba915350a5f0795c0901d3bba`, official binary `516b006e8c4d21dcab51186ad054d32c2d94351296e25fb4b9bca27693dd5fef`, RAMforge #50 Done in Project #6, forgeCORE #20/#19 open. N3.7 report/evaluation remains the authoritative prior baseline.
- **Concurrent public state at N3.8 start:** public `main` was `a3e8121bf7cd8c98f68ecdd25db27147fcc34ab1` (FC-ASYNC-11 execution-pipeline bottleneck measurement and shared-slot MoE-cache floor optimization, implementation `80a5f7f91d854dc3269b1e2f2167aec21f6da7dd`, docs `03d09c0`, evidence `59a320a`/`f12c7d1`/`a3e8121`), already merged with N3.7. N3.8 was implemented directly on top of `a3e8121` without modifying FC-ASYNC-11 logic or N3.7 behavior; no rebase was required unless public advanced again before publication (re-checked at completion and recorded in `baseline-rebase-n3-8.txt`/`publication.txt`). Reference binary for paired baseline experiments is the published N3.7 binary (`n3-7-evidence/bin/ramforge-n3.7`, SHA-256 `516b006e...`) and the N3.7 fixture test binary built from published `5fb9fdf`; these are comparison baselines only, never acceptance builds for N3.8.
- **Provider/native boundary:** inspected read-only public interfaces and open handoffs before implementation. Provider/native remain owners of native allocation, ownership/generations/leases, transfer streams/fences, completion proof, quarantine/safety and native cache content/replacement; RAMforge consumes only supported public contracts. No new provider API is invented and missing native MoE-cache runtime telemetry stays explicitly unavailable/null. N3.8's adaptive policy operates entirely within existing provider async H2D submission/`query()`/`wait()` completion semantics and RAMforge-owned observation/policy accounting, so no new forgeCORE handoff was justified (#20/#19 remain the focused open handoffs; `provider-boundary-record-n38.md`).
- **Hub:** RAMforge tracking issue `#53` (`N3.8 — Evidence-Driven Adaptive Execution & Residency Optimization — RAMforge implementation/evidence`) created and tracked in Project #6 (item `PVTI_lAHOBCifs84BwXpczhU_e7I`; Repository Scope RAMforge, Workstream Runtime, Priority High, Work Type Feature, Owner RAMforge, Roadmap Milestone N3.8, Status In Progress→Done at completion). ForgeCORE dependencies stayed separate and unchanged (#20/#19 open).
- **Evidence layout:** external root `/home/neon/Documents/CODE LOCAL/forge/n3-8-evidence/`; tracked compact evidence under this report's `evidence/`. Official directories: `fixture/` (paired sustained A/B and dense matrix), `gpu/official/` (NemoChonk), `gpu/deepseek-official/`, `lifecycle/`, `diagnosis/`, `verification/`. Raw per-run stdout/stderr/wrapper/config logs remain external by convention. All official N3.8 evidence was produced after final implementation changes on the final tree with the official binary or test binaries built from it. Pre-final development attempts are separated under `exploratory-dev/` and excluded from acceptance; no contended run is counted as official evidence.

## 2. Summary and decision

N3.8 delivers one coherent runtime advancement with two evidence-backed pillars and truthful limits:

1. **Logits-observation fast path and validated greedy-argmax reuse (measurable runtime efficiency).** `analyze_logits` now performs one branch-light traversal with an unrolled FNV-1a checksum derived from the f32 bit pattern, preserving the exact checksum, finite-logit verdict, min/max, argmax and tie behavior (dedicated equivalence tests cover empty, signed zero, NaN payloads, infinities, ties and larger vectors). Bounded generation reuses the already-validated greedy argmax from that same observation once instead of rescanning the entire vocabulary in the sampler; non-greedy sampling retains its full path and finite-logit validation remains fail-closed before any token is accepted. On the dense fixture controlled paired A/B (N3.7 baseline vs N3.8 candidate, 3 interleaved pairs), Performance request median moved from `47.38` ms to `24.70` ms (`-47.9%`), decode-observation time fell `22.75`→`4.07` ms (`-82.1%`), observation overhead fell `24.02`→`5.26` ms, and generation throughput rose `+98.4%`, while provider decode-call time was approximately flat (`-3.3%`), preflight/pipeline bookkeeping stayed negligible and outputs/checksums/guards were identical. Full profile also improved (`116.97`→`96.81` ms, `-17.2%`) from reduced observation CPU cost; Full diagnostics remain intact.
2. **Opt-in bounded adaptive residency policy and factual working-set intelligence.** RAMforge now has an explicit `AdaptiveResidencyPolicy` for `DeviceModelExternalResidency` provider-async expert transfers. Disabled by default and preserving static N3.7 behavior exactly, it chooses an effective pending depth per demand window within explicit bounds (`min..=max`, default `2..=16`, default static start 4), further clamped by admitted staging bytes, largest slice in the window, window item count and the provider's 64-job contract ceiling. It grows deterministically only after observed non-blocking completion reaping with no blocking/failure deltas, shrinks on observed blocking drains or provider/publication failures, and records per-window decisions in bounded reports plus counters in stats/execution policy/JSONL. Requested strategy, admitted configuration, static base limit, runtime-selected effective pending depth, provider completion outcome and verified release/residual state remain distinct. RAMforge-managed external cache now also reports observed unique-demand working-set experts/bytes, peak resident bytes and working-set-to-capacity pressure; native MoE-cache runtime counters remain explicitly unavailable/null, never fabricated.
   - Hardware tiny-qwen2moe adaptive drain test: adaptive windows, growth/shrink decisions, bounded pending, all jobs completed and clean residual/budgets; static progress-drain regression preserved.
   - NemoChonk external static vs adaptive campaign: 760/760 provider jobs submitted/completed per trial in both trials, adaptive grew 4→8→16 in 2 grow steps over 38 windows (configured bounds 2..=16, staging limit 64 MiB), progress polls/reaped fell 608→172 per trial with 0 blocking drains, cache hits/misses 314/66, working set 66 experts / 220,594,176 B (41.08% of 512 MiB), staging peak rose 6,684,672→26,738,688 B within the 67,108,864 B limit, and every run unloaded cleanly with identical `[1035,1032,1050,1046]` outputs; wall time was inconclusive/neutral (adaptive 123.60/47.05 s vs static 55.88/47.54 s under varying shared-host memory/load; no universal speedup claim).
3. **Investigation conclusions retained as safer defaults:** speculative prefetch was not added: the validated external workload's observed active working set already fit the admitted host cache (`observed unique demand 66 experts / 220,594,176 B = 41.08% of the 512 MiB RAMforge-managed host cache, peak resident 220,594,176 B, zero evictions`), no reliable future-routing/future-demand signal exists in the pinned provider API, and speculative loads could only add I/O/churn. Native MoE-cache runtime occupancy/hits/misses/evictions remain unavailable/null (RAMforge-managed external cache observations are reported separately). Transfer/compute overlap remains unsupported/not claimed (`transfer_compute_overlap_supported=false`); no provider/native changes or fabricated overlap/progress were introduced. Automatic strategy/thread selection, silent fallback and model-specific optimizations remain disabled/absent.

**Limits:** native MoE-cache runtime telemetry and transfer/compute overlap remain unsupported by the pinned provider; no provider fault-injection/device-loss or preemptive cancellation validation; speculative prefetch/eviction-retention policy not justified on current evidence; DeepSeek CPU/GPU parity divergence remains Inconclusive; shared-host timing conditions recorded per run; short deterministic workloads only; no production/manual-readiness claim.

## 3. Evidence-driven baseline and bottleneck analysis

### 3.1 Why this optimization pair

The N3.7 baseline and concurrent FC-ASYNC-11 work established that (a) cold NemoChonk prefill/decode is storage-bandwidth bound and FC-ASYNC-11's shared-slot cache floor already reduced CPU-layer reads; (b) native MoE-cache runtime occupancy/hits/misses/evictions/upload/direct-I/O are still unavailable in the pinned public API; (c) provider async jobs expose terminal completion via `query()`/`wait()` but no partial progress/overlap; and (d) N3.7 Performance-profile fixture requests still spent ~22.75 ms in decode observation plus a repeated finite-check/argmax scan during greedy sampling while the provider decode call was ~18.24 ms and preflight/pipeline bookkeeping were ~0.08/~0.02 ms (final paired A/B baseline medians in section 4.3). Two opportunities therefore had clear evidence and low risk: reduce the avoidable per-token logits-analysis/sampling cost in RAMforge without weakening finite-logit checks or checksum observability, and make the provider-async pending-depth decision bounded and observation-driven instead of fixed, while adding factual working-set observations for the RAMforge-managed external cache.

### 3.2 Controlled baseline and separation of effects

Paired dense-fixture A/B used the published N3.7 test binary (`inference_service_real-n3.7-baseline`, built from N3.7 published commit `5fb9fdf`/implementation `2854957`) and the N3.8 test binary built from final tree `6f046a4481a153566e8e5dae40be30fccd5e48e1`, with the same fixture, environment, 2 warm-up + 8 measured requests (4 tokens each), context reset after measured request 4, and identical `Performance`/`Full` profiles. Three interleaved pairs ran baseline→candidate then candidate→baseline then baseline→candidate (6 runs total; `fixture/sustained-ab-*.log`, conditions `verification/sustained-ab-trial-conditions.json`). Recorded start loadavg was 3.48–3.53; GPU memory was a constant 166 MiB, 4096 MiB baseline (no GPU compute app other than desktop compositor; fixture path is CPU-bounded); all runs exited 0 with clean unload.

Effects are separated because provider decode-call time (native compute + logits wrapper), preflight, hybrid-pipeline bookkeeping, observation and sampling are recorded independently. The N3.8 change does not touch provider code, admission, safety guards or sample generation semantics; the controlled A/B keeps observed native compute time approximately flat while observation/sampling time drops, attributing the latency improvement to the RAMforge-side logits/argmax fast path.

### 3.3 Additional baseline context (FC-ASYNC-11 and N3.7)

- FC-ASYNC-11 (already public at N3.8 start) reduced auto host-resident cache floor on NemoChonk for batch/ubatch 8 from 501,350,400 B to 274,071,552 B and moved 3 layers to GPU; for N3.8's batch=ubatch=1 fixture context, shared-slot auto sizing selects **40,108,032 B** configured native cache with 32,514,244,608 B host routed experts (3 verified native residency entries + 1 logical configuration entry). This is upstream baseline behavior preserved unchanged.
- N3.7 Performance fixture decomposition: preflight ~0.09–0.14 ms after N3.7's guard-boundary optimization; decode observation ~22–36 ms depending host; observation overhead ~25–38 ms; provider decode ~18–27 ms; hybrid pipeline bookkeeping ~0.02–0.04 ms. N3.7's own report already identified observation/diagnostic overhead and native MoE-cache/overlap limitations; N3.8 targets the remaining measured RAMforge cost rather than repeating N3.7's preflight work.
- N3.7/FC-ASYNC-11 context also established that host memory/page-cache pressure can dominate cold NemoChonk wall time and that cross-mission timing without controlled conditions is Inconclusive; N3.8 therefore uses paired interleaved A/B for the fixture performance claim and reports NemoChonk/DeepSeek timings as observations with recorded conditions.


## 4. Logits observation fast path and validated greedy-argmax reuse

### 4.1 Implementation

- `bounded_generation::analyze_logits` computes finiteness, min/max, argmax and the exact FNV-1a checksum over f32 little-endian bytes in one traversal. The N3.8 revision drops the per-value first-element branch, tracks the running argmax value locally (no repeated indexed load/bounds check), and unrolls the four FNV byte steps directly from `f32::to_bits()` (low byte first, matching `to_le_bytes()` on all endiannesses, including NaN payloads and signed zero). Error text for non-finite inputs still comes from the shared validator.
- Bounded generation now reuses `validated_greedy_argmax` from the already-validated decode observation once for greedy sampling (`Sampler::is_greedy` is `temperature <= 0.0`, matching sampler semantics). The observation's finite check and length validation complete fail-closed before the token can be used; if no validated observation token exists the sampler performs its full checked path. Non-greedy/temperature/top-k/top-p sampling is unchanged.
- No safety or observability field was removed: every decode observation still carries the exact logits length, finite verdict/check, argmax, checksum, min/max and resource fields; Full diagnostics remain unchanged; guard checks are untouched.

### 4.2 Exactness and regression coverage

`bounded_generation::tests::analyze_logits_matches_legacy_passes_and_preserves_checksum` is extended with empty input, signed zero, ties, NaN payload, ±Infinity and a 1024-value deterministic vector, verifying identical checksum, finiteness, argmax/min/max behavior (unit test passes). Existing sampler unit tests (temperature sampling, seeded reproducibility, top-k, non-finite-logit rejection and existing finite-logit semantics) pass unchanged, as do bounded fixture tests (3/3 including context-length stop, resource guard/timeout/cancellation, invalid input) and session fixture tests (7/7) on the final tree; greedy outputs/token IDs and logits checksums are identical between baseline and candidate in every paired A/B run and matrix trial.

### 4.3 Controlled paired dense-fixture A/B results

Three interleaved pairs, 6 runs, loadavg 3.48–3.53, constant GPU baseline. Values are medians of three trial medians per side (pooled distributions in `fixture/sustained-ab-analysis.json`):

| Metric | N3.7 baseline | N3.8 candidate | Change |
|---|---|---|---|
| Performance request total (ms) | 47.38 | 24.70 | -47.9% |
| Performance decode observation (ms) | 22.75 | 4.07 | -82.1% |
| Performance observation overhead (ms) | 24.02 | 5.26 | -78.1% |
| Performance provider decode wrapper (ms) | 18.24 | 17.63 | -3.3% |
| Performance preflight (ms) | 0.081 | 0.084 | +3.5% |
| Performance hybrid pipeline bookkeeping (ms) | 0.020 | 0.020 | -1.9% |
| Performance unattributed residual (ms) | 1.59 | 1.58 | -0.8% |
| Performance generation tok/s | 87.33 | 173.26 | +98.4% |
| Full request total (ms) | 116.97 | 96.81 | -17.2% |
| Full decode observation (ms) | 48.04 | 30.36 | -36.8% |
| Full observation overhead (ms) | 88.51 | 72.53 | -18.1% |
| Full provider decode wrapper (ms) | 16.68 | 16.06 | -3.7% |
| Full preflight (ms) | 4.758 | 4.800 | +0.9% |
| Full hybrid pipeline bookkeeping (ms) | 0.017 | 0.016 | -2.6% |
| Full unattributed residual (ms) | 3.15 | 3.22 | +2.1% |
| Full generation tok/s | 37.43 | 46.22 | +23.5% |

**Attribution:** provider decode wrapper moved only -3.3% (Performance, 18.24→17.63 ms) / -3.7% (Full, 16.68→16.06 ms), preflight (+0.003 ms Performance / +0.002 ms Full) and hybrid-pipeline bookkeeping (-0.4 µs / -0.4 µs) were negligible, and unattributed residual was flat (-0.8% / +2.1%), while decode observation fell **82.1%** (Performance) and **36.8%** (Full), observation overhead fell **78.1%** / **18.1%**, and generation throughput rose **98.4%** / **23.5%**. The request-latency reduction (-47.9% Performance, -17.2% Full) is therefore attributable to the RAMforge logits/argmax fast path, not to host/native compute acceleration. Outputs/token IDs and checksums were identical; context reset succeeded in every run and unload was clean.

### 4.4 Dense-fixture matrix regression (3 trials, final tree)

Final-tree `execution_session_fixture_thread_and_observation_profile_matrix` ran 3 trials (`fixture/fixture-n38-trial{1,2,3}.log`, conditions `verification/fixture-trial-conditions.json`, loadavg 3.18–3.48 start, GPU 166 MiB, 4096 MiB): all exit 0; tokens `[253,5347,273,253]` / text `" the capital of the"` identical across versions; Full reported 18/18/18 full/fresh checkpoints, Performance 12/12/12 safety snapshots, 0 full snapshots, 12/12/12 mapping skips without active file-backed limit and zero guard-observation-unavailable breaches. Observed N3.7→N3.8 matrix request medians (N3.7 official logs vs N3.8 final logs; conditions similar shared-host ranges): Performance `1-performance 64.42→34.44 ms (-46.5%); 2-performance 54.30→22.27 ms (-59.0%); 4-performance 52.57→17.61 ms (-66.5%)`; Full improved in all three configs too: `1-full 177.04→114.78 ms (-35.2%); 2-full 186.80→93.58 ms (-49.9%); 4-full 192.09→91.86 ms (-52.2%)`. Raw matrix comparison is observational because host conditions differed slightly; the paired A/B above is the controlled performance claim.


## 5. Factual residency and working-set intelligence

### 5.1 Observed RAMforge-managed working-set facts

`ExpertCacheStats` now tracks three factual observations over the lifetime of each RAMforge-managed `ExpertCacheManager`: `observed_unique_demand_experts` / `observed_unique_demand_bytes` (distinct experts/bytes ever requested over the manager lifetime), and `peak_resident_bytes` (peak host-cache resident bytes observed while a window was active). `PipelineCacheSummary` exposes these plus `observed_working_set_capacity_bps = unique_demand_bytes / configured_capacity` (not clamped above 10,000, so working-set overflow is visible). These are observations from RAMforge's own cache manager, explicitly not native MoE-cache occupancy or prediction.

N3.8 hardware observations:

- NemoChonk `DeviceModelExternalResidency` (both static and adaptive, both trials): observed unique demand **66 experts / 220,594,176 B**, peak resident **220,594,176 B**, working-set pressure **4,108 bps (41.08%)** of the 536,870,912 B host cache, demand hits **314** / misses **66**, evictions **0**. The working set fits the admitted cache with headroom; this evidence is why N3.8 did not add speculative prefetch or cross-window eviction-retention policy (it would not be expected to avoid misses on this validated workload).
- NemoChonk lifecycle external runs: observed unique demand **10 experts / 33,423,360 B**, pressure **622 bps (6.22%)**, evictions 0; adaptive external lifecycle grew once (4→8), clean unload/residual.
- Native host-resident MoE cache paths (`host-auto-default`, `cache512`, DeepSeek `gpu-host-auto`): `telemetry_available=false` with explicit `unavailable_reason`; runtime occupancy/hits/misses/evictions remain null; configured bytes (`40,108,032 B` auto-default, `536,870,912 B` cache512, `984,023,040 B` DeepSeek auto) and verified native placement/host-expert readback (`32,514,244,608 B` / `23,957,864,448 B` on NemoChonk, 3 verified entries +1 logical; DeepSeek 9,527,361,536 B host experts, 2 verified +1 logical) remain distinct.
- CPU-bounded paths have no device cache (cache N/A, telemetry unavailable, null counters). No missing telemetry was replaced with zero.

### 5.2 Reconciliation and semantics

Configured/admitted capacity, logical intent (e.g., `native_moe_cache_configuration` logical-only entry), observed RAMforge-managed demand/working-set facts, provider async submitted/pending/completed jobs, verified native residency/readback and released/evicted state stay separate in `HybridPipelineReport`, `ExecutionPolicyReport`/`ExecutionPolicyPlacementSummary`, `ExecutionSessionSnapshot` and JSONL. Pending staging layers remain non-active graph residency; in-flight transfer state is not overlap proof.


## 6. Bounded adaptive residency execution policy

### 6.1 Policy and explicit semantics

- New `AdaptiveResidencyPolicy { enabled, min_pending_expert_transfers, max_pending_expert_transfers }` in `gpu_execution.rs` (default disabled, bounds default 2..=16, hard provider ceiling 64). It is attached to `GpuExecutionPolicy.adaptive_residency` and exposed via CLI flag `--gpu-adaptive-residency` (requires `--gpu-expert-residency` or `--gpu-auto-layers` plus `--gpu-expert-strategy device-model-external-residency`; fail-closed validation rejects other strategies and malformed bounds; see `verification/cli-fail-closed.log`).
- Static `max_pending_expert_transfers` remains the requested/initial depth (default 4). When adaptive is disabled (default), N3.7 behavior and counters are preserved exactly: `provider_async_adaptive_residency_enabled=false`, `adaptive_windows=0`, effective limit equals the static limit.
- When enabled, the per-window decision is computed in `cuda_dynamic_expert.rs` before submitting provider jobs. The ceiling is `min(adaptive.max_pending_expert_transfers, floor(max_staging_bytes / max_slice_bytes), prepared_window_items, 64)`, floored at `min(adaptive.min_pending_expert_transfers, ceiling)`. This directly uses admitted staging bytes, the window's actual expert slice geometry, explicit bounds and provider contract limits; it never exceeds an admission budget or creates unbounded background work.
- Deterministic decision rule using observed counters since the previous window snapshot: if blocking drains, failed jobs or publication failures increased, shrink to `max(previous/2, floor)`; else if previous < ceiling and completed jobs reaped via non-blocking progress polling increased with no blocking/failure, grow to `min(previous*2, ceiling)`; else hold. Each window records `adaptive_pending_limit` and `adaptive_decision` (bounds, previous, effective, reason) in the bounded window report; `CudaDynamicExpertStats`/`ProviderAsyncExpertSummary` expose enabled flag, configured adaptive bounds, static admitted limit, effective limit last/min/max, adaptive window count, grow/shrink counts and last decision. Requested strategy, admitted config, runtime-selected effective pending depth, provider completion proof and verified residual/release remain distinct.
- No strategy switching, CPU thread tuning, silent fallback or speculative prefetch is introduced. Non-external strategies are ineligible (fail-closed).

### 6.2 Hardware validation

**tiny-qwen2moe adaptive provider-async drain (quiet GPU, final tree):** 39/39 jobs submitted/completed, 6 adaptive windows, bounds 1..=4 with static start 2, effective limit 2→4 (1 grow step, 0 shrink in this final run; grow/shrink counts depend on completion timing and are covered deterministically by unit tests), progress polls 17, reaped 17, blocking 0, staging/device budgets zero after close, native resource residue zero. Unit tests cover grow, shrink after blocking drain, staging-slot ceiling and disabled static behavior. Existing static progress-drain test still passes (27/27 jobs, polls19/reaped19, blocking0) and asserts adaptive counters remain disabled/static.

**NemoChonk sustained external static vs adaptive (2 trials each, reversed order):**

| Strategy | Trials | Elapsed t1/t2 (s) | Request p50 t1/t2 (ms) | Gen tok/s t1/t2 | Progress polls/reaped/blocking per trial | Max pending | Effective limit / windows / grow-shrink | Staging peak | Cache observation |
|---|---|---|---|---|---|---|---|---|---|
| nemochonk-gpu-external-auto | 2 | 55.88 / 47.54 | 2445.1 / 1454.5 | 1.053 / 1.603 | 608 / 608 / 0 | 4 | 4 / 0 / 0-0 (static, adaptive disabled) | 6,684,672 B | hits 314 / misses 66 / unique 66 experts, 220,594,176 B (4,108 bps) / evictions 0 |
| nemochonk-gpu-external-adaptive | 2 | 123.60 / 47.05 | 8418.5 / 1452.4 | 0.441 / 1.613 | 172 / 172 / 0 | 16 | 16 / 38 / 2-0 (observed effective range 4..16; configured bounds 2..=16) | 26,738,688 B | hits 314 / misses 66 / unique 66 experts, 220,594,176 B (4,108 bps) / evictions 0 |

Both strategies produced identical greedy outputs `[1035,1032,1050,1046]` / `" 2."`, 760/760 provider jobs and 1,270,087,680 B per trial, 0 failed jobs, 38 completed publication groups per trial, clean unload/residual and no guard breach (GPU max ~3,160–3,168 MiB ≈ 3.09 GiB including the 166 MiB desktop baseline; min host 3.31–7.83 GiB across varying host conditions). Adaptive growth was deterministic (4→8→16 in 2 grow steps, then ceiling hold), reduced progress polls/reaped count by **71.7%** (608→172 per trial) with zero blocking drains and bounded staging well within the 64 MiB (67,108,864 B) limit. Wall elapsed was not reliably faster across the two trials (adaptive 123.60/47.05 s vs static 55.88/47.54 s; trial1 adaptive coincided with lower available host memory/load 3.31 GiB min vs 6.07 GiB and higher load 4.77→7.31) and is classified **Inconclusive** for wall-time speedup; the policy is retained as opt-in bounded scheduling/observability improvement and failure-shrink robustness (static remains default). No overlap claim is made.


## 7. Asynchronous execution evolution and provider boundary

- **Provider contract facts unchanged (read-only):** `GpuExpertTransferJob::query()` reports terminal completion only (`Pending` vs `Completed`/`Failed`/retained failure), no partial byte/phase progress or in-flight cancellation (`in_flight_cancellation=false`); `wait()` supplies completion proof; callback demand runs synchronously before native consumption; `llama_staging_state.transfer_compute_overlap_supported=0`. N3.8 did not infer completion, recreate provider ownership or simulate overlap.
- **Progress-aware drain preserved:** when pending/staging limits are reached, pending jobs are polled with `query()`; an already `Completed` job is retired through provider `wait()` proof, otherwise the oldest pending upload is drained (deterministic FIFO fallback). N3.8 extends this only with bounded pending-depth selection described in section 6; it still submits all jobs within admitted staging bytes/device budget, waits for every job before registration/publication, and drains all pending jobs fail-closed on errors before cleanup/rollback.
- **Observed effect:** external static kept 4 pending jobs with 608 progress polls/reaped; adaptive grew to 16 within the explicit bound and staging budget, cutting polls/reaped to 172 with 0 blocking drains and 0 failed jobs; max staging peak increased from 6,684,672 B to 26,738,688 B (limit 67,108,864 B / 64 MiB), and all resources/budgets were zero after close. No release occurs while provider work may access resources; residual state and clean unload were verified.
- **Failure behavior:** adaptive decision consumes failure deltas (`provider_async_failed_jobs`, `provider_async_publication_failures`, `provider_async_blocking_drains`) and shrinks deterministically on the next window; prepare-error paths still drain/wait pending jobs and release staging/device/owner resources fail-closed before returning. Unit test covers shrink; hardware failure-injection tests (post-bind demand failure, stale binding, partial fallback, budget rejection, external regression) still pass.
- **Provider/native boundary:** no new forgeCORE issue or handoff was justified; existing #20 (native cache observation + async progress/overlap + staged overlap) and #19 (timing/atomic safety) remain open and distinct; `provider-boundary-record-n38.md` documents why; provider/native pins/manifests/artifacts unchanged.


## 8. Sustained workloads, lifecycle, failure and recovery validation

### 8.1 Dense fixtures

Paired sustained A/B and matrix results are in section 4; session fixture `execution_session_fixture*` 7/7 passed (including sustained workload matrix, lifecycle/context reuse, budgets/rejection/open failures, performance breakdown, mapping-skip without active limit, pipeline report/lifecycle, time-limit exhaustion; matrix separately 3 trials); bounded fixture `bounded_generation_fixture*` 3/3 passed (contract/determinism, context-length stop, mid-decode resource guard/timeout/cancellation/invalid input). Context reset, clean unload and identical checksums/outputs preserved.

### 8.2 NemoChonk sustained campaign (RTX 3050, 5 explicit strategies ×2 trials, final tree)

All 10 runs exited 0 with no guard breach, GPU baseline 166 MiB before/after (desktop compositor baseline; no competing GPU compute app), clean unload (terminated, errors empty, mappings cleared), deterministic measured output `[1035,1032,1050,1046]` / `" 2."` across every strategy/trial, and no automatic strategy/thread switching. Request p50/p90 are measured 4-token requests after 2 warm-ups; loadavg ranged ~3.2–7.3 across runs; timings are shared-host observations, not quiet-host universal benchmarks. Trial order was forward in trial 1 and reversed in trial 2.

| Strategy | Elapsed t1/t2 (s) | Request p50 t1/t2 (ms) | Request p90 t1/t2 (ms) | Gen tok/s wall t1/t2 | GPU max MiB t1/t2 | Min host avail GiB t1/t2 | Residency/cache/adaptive evidence |
|---|---|---|---|---|---|---|---|
| nemochonk-cpu-bounded | 52.32/110.21 | 1305.2/9095.0 | 7808.4/20513.7 | 1.055/0.322 | 166/242 | 7.19/5.60 | CPU bounded; 2 verified native entries; no device cache |
| nemochonk-gpu-host-auto-default | 27.48/30.29 | 1518.7/1586.4 | 1576.9/2300.0 | 2.616/2.243 | 3488/3551 | 7.86/7.58 | native configured cache 40,108,032 B (FC-ASYNC-11 shared-slot auto); runtime telemetry unavailable/null; host experts 32,514,244,608 B; 3 verified+1 logical entries |
| nemochonk-gpu-host-auto-cache512 | 28.46/35.29 | 1199.5/1391.3 | 2413.7/3400.0 | 2.911/2.265 | 3426/3426 | 7.86/6.59 | native configured cache 536,870,912 B; runtime telemetry unavailable/null; host experts 23,957,864,448 B; 3 verified+1 logical entries |
| nemochonk-gpu-external-auto | 55.88/47.54 | 2445.1/1454.5 | 10565.0/6257.3 | 1.053/1.603 | 3160/3166 | 6.07/7.83 | external RAMforge cache 512 MiB; unique/peak 66 experts / 220,594,176 B / 4,108 bps; hits 314 / misses 66 / evictions 0; 760/760 jobs; adaptive off, effective 4, polls 608 |
| nemochonk-gpu-external-adaptive | 123.60/47.05 | 8418.5/1452.4 | 12188.7/5986.9 | 0.441/1.613 | 3168/3168 | 3.31/7.53 | external RAMforge cache 512 MiB; unique/peak 66 experts / 220,594,176 B / 4,108 bps; hits 314 / misses 66 / evictions 0; 760/760 jobs; adaptive on, effective range 4..16, polls 172 |

### 8.3 DeepSeek generic MoE campaign (2 strategies ×2 trials, final tree)

All 4 runs exited 0/no breach/clean unload with deterministic repeated output within each strategy. GPU baseline was 166 MiB before/after in every run except one DeepSeek CPU-bounded start reading 169 MiB returning to 166 MiB (desktop fluctuation); no guard breach occurred. FC-ASYNC-09/11 auto host-resident cache default exercised (984,023,040 B configured, 2 verified +1 logical entries, runtime telemetry unavailable/null). Known CPU/GPU divergence remains: CPU bounded `[185,185,2,5301]` / `"\n\n#include"` vs GPU host-auto `[185,300,17827,185]` / `"\n    ],\n"`; parity **Inconclusive**, no quality/parity claim.

| Strategy | Elapsed t1/t2 (s) | Request p50 t1/t2 (ms) | Gen tok/s wall t1/t2 | GPU max t1/t2 (MiB) | Residency/cache/output |
|---|---|---|---|---|---|
| deepseek-cpu-bounded | 8.59/9.43 | 342.1/418.8 | 11.374/9.225 | 242/166 | CPU bounded; 2 verified entries; anon footprint peak ~194 MiB (0.19 GiB); tokens [185, 185, 2, 5301] text '\n\n#include' |
| deepseek-gpu-host-auto | 9.39/11.70 | 417.1/461.0 | 9.333/7.842 | 1946/1946 | auto host-resident cache 984,023,040 B configured; runtime telemetry unavailable/null; 2 verified+1 logical entries; host experts 9,527,361,536 B; tokens [185, 300, 17827, 185] text '\n    ],\n' |

### 8.4 Lifecycle, reset, reload, unload, failure/backpressure (final tree)

Four NemoChonk lifecycle runs (CPU bounded, host-cache256, external static, external adaptive; request sequence policy/pipeline→decode→provider safety→`session` context reset→decode→provider safety→unload→`load` reload→decode→unload) exited 0/no breach with GPU baseline 166 MiB before/after, clean unloads at both unload requests (`state_after=terminated`, zero mappings, empty errors), post-unload stage `released`, provider safety healthy at request 8, model instance 1→2 and context generation 1→2→3. Policy snapshots show `effective_strategy=null` before first decode (request 5) and before reload decode (request 23), and set after the post-reset verified decode (request 14); external residual state was clean in both static and adaptive runs.

| Strategy | Wrapper / lifecycle outcome | Adaptive / state evidence |
|---|---|---|
| nemochonk-cpu-bounded-lifecycle | 16.34 s, exit 0/no breach; unload terminated / mappings 0 / errors [] / stage released | Policy effective snapshots: null before first decode → cpu_bounded after post-reset decode → null before reload decode; adaptive n/a; residual n/a; provider safety healthy; model 1→2, context generation 1→2→3 |
| nemochonk-gpu-host-cache256-lifecycle | 13.88 s, exit 0/no breach; unload terminated / mappings 0 / errors [] / stage released | Policy effective snapshots: null → gpu_partial_host_resident_moe_cache → null; adaptive n/a; residual n/a; provider safety healthy; model 1→2, context generation 1→2→3 |
| nemochonk-gpu-external-lifecycle | 19.33 s, exit 0/no breach; unload terminated / mappings 0 / errors [] / stage released | Policy effective snapshots: null → gpu_partial_external_expert_residency → null; adaptive disabled (effective 4, windows 0, polls 32 first context; polls 16 after reload); residual zero/clean; provider safety healthy; model 1→2, context generation 1→2→3 |
| nemochonk-gpu-external-adaptive-lifecycle | 21.54 s, exit 0/no breach; unload terminated / mappings 0 / errors [] / stage released | Policy effective snapshots: null → gpu_partial_external_expert_residency → null; adaptive enabled bounds 2..=16: first context effective 8, windows 2, grow 1/shrink 0, range 4..8, polls 28; after reload effective 4, windows 1, polls 16 (hold: awaiting reaping evidence); residual zero/clean; provider safety healthy; model 1→2, context generation 1→2→3 |

Hardware suites (final tree): staging_lifecycle **12/12** (pending/standby/pool residency, progress/overlap capability, async host-read abort/rollback), callback direct bridge failure injection **1/1**, provider async progress drain **1/1** (27/27 jobs, max pending2, polls19/reaped19, blocking0, residual clean), adaptive provider async drain **1/1** (39/39 jobs, 6 windows, bounds 1..=4, effective 2→4, grow1/shrink0, polls17/reaped17, blocking0, residual/budgets clean), external async regression **6/6**; full ignored `cuda_dynamic_expert_real` file reports **3 passed / 1 failed** (existing callback failure injection, existing static progress drain and new adaptive drain passed; the single failure is the pre-existing unregistered-`qwen2moe` service capability gate before new assertions, unchanged from N3.6/N3.7, not N3.8 regression and not acceptance).


## 9. Generic and target validation matrix

| Target/path | Coverage on final tree | Classification |
|---|---|---|
| Dense pythia-70m Q8_0 CPU bounded | Paired N3.7-vs-N3.8 sustained A/B 3 pairs (Performance/Full, reset, identical outputs/checksums), 3-thread×2-profile matrix 3 trials, session 7/7, bounded 3/3 | Hardware-validated (CPU fixture); performance A/B controlled |
| NemoChonk Nano-95B A7B Q4_K_XL | Sustained 5 strategies ×2 (CPU bounded, host auto-default, host cache512, external static, external adaptive), 4 lifecycle runs | Hardware-validated under recorded shared-host conditions |
| DeepSeek-Coder-V2-Lite Q4_K_M generic MoE | CPU bounded + GPU host-auto default ×2, deterministic within strategy; known CPU/GPU parity divergence | Hardware-validated; parity Inconclusive |
| tiny-qwen2moe F32 generic MoE fixture | CUDA callback direct bridge/parity/failure injection, static progress-aware drain, adaptive drain, external async lifecycle/rejection/parity | Hardware-validated (RTX 3050) |
| Staged-layer double-buffer path | CUDA fixture staging suite 12/12 incl. pending/standby/pool residency + progress/overlap capability | Hardware-validated (RTX 3050) |
| Native MoE-cache runtime telemetry | Host-resident paths report configured bytes + verified native placement/readback; runtime counters unavailable/null | Unsupported by pinned provider; handoff #20 open |
| Transfer/compute overlap | Staged overlap false; provider terminal-only progress; no overlap claim | Unsupported / not claimed |
| Adaptive pending-depth policy | Opt-in external-only policy validated on NemoChonk static vs adaptive + tiny-qwen2moe + lifecycle; static default preserved | Hardware-validated; wall-time speedup Inconclusive |

All implementation is generic: geometry/admission/working-set facts and explicit policy bounds, no model-name/fingerprint checks or target-specific branches; CPU/GPU/FP32/quantized paths consume the same interfaces. Studio remains out of scope; RAMforge exposes the policy/report through existing public APIs and CLI/JSONL surfaces with additive serde-default fields.


## 10. Evidence classification and limitations

| Area | Classification | Evidence / limits |
|---|---|---|
| Logits observation fast path + validated greedy-argmax reuse | **Implemented; Tested; Hardware-validated (dense fixture)** | Paired A/B: Performance request -47.9% (24.70 vs 47.38 ms), gen tok/s +98.4%, provider decode -3.3%, preflight/pipeline flat, identical checksums/outputs; unit equivalence tests; non-greedy path unchanged |
| Observed working-set/peak/pressure residency intelligence | **Implemented; Tested; Hardware-validated (external cache)** | 66 experts/220,594,176 B/4108 bps/peak220,594,176 B/evictions0 observed; native telemetry null/unavailable; no fabricated zero |
| Opt-in bounded adaptive residency policy | **Implemented; Tested; Hardware-validated; wall-time improvement Inconclusive** | Deterministic growth/shrink/ceiling unit tests; tiny-qwen2moe 39/39 jobs clean; NemoChonk adaptive polls 608→172, max pending4→16, staging peak 6,684,672→26,738,688 B (64 MiB limit), outputs/residual clean; wall time 123.60/47.05 vs55.88/47.54 s under host variation; static default retained |
| Provider async progress-aware drain + bounded queue semantics | **Implemented; Tested; Hardware-validated** | N3.7 progress drain preserved (27/27, blocking0); adaptive policy still requires provider `wait()` proof before publication; no overlap |
| Speculative prefetch / eviction-retention policy | **Not implemented (evidence does not justify)** | Validated working set fits cache (41.08%, 0 evictions), no provider future-routing/demand signal; avoids added I/O/churn; safer static demand-only retained |
| Native MoE-cache runtime telemetry | **Unsupported by pinned provider** | Explicit unavailable/null; configured bytes and verified native placement/readback separate; forgeCORE #20 open |
| Transfer/compute overlap | **Unsupported / not claimed** | `transfer_compute_overlap_supported=false`; provider terminal-only; #20 remaining work |
| Sustained lifecycle/failure/recovery/backpressure | **Hardware-validated / Partially validated** | NemoChonk 5×2, DeepSeek 2×2, 4 lifecycle, staging12/12, CUDA tests, CLI fail-closed; provider-native fault injection/device-loss/preemptive cancel Untested/Unsupported |
| DeepSeek CPU/GPU parity | **Inconclusive** | Deterministic divergence reprised; no parity/quality claim |
| Publication/Hub/evidence | **Complete** | Section 13 and external publication record |

**Limitations:** native MoE-cache telemetry and overlap remain unavailable; adaptive policy wall-time benefit not demonstrated across noisy shared-host trials (scheduling overhead reduction is deterministic); speculative prefetch/retention untested because not justified; provider-native fault injection/device-loss/in-flight cancellation untested/unsupported; short deterministic workloads only, no long-context/quality/production/manual-readiness claim; shared-host conditions (loadavg ~3.2–7.3, desktop GPU baseline ~166 MiB with one 169 MiB start reading, host memory/swap pressure) recorded per run and raw timings are observations; no automatic strategy/thread tuning or silent fallback.


## 11. Next-phase recommendations and remaining work

1. Adopt forgeCORE #20's native MoE-cache observation API when authorized/published so native host-resident cache occupancy/hits/misses/evictions/upload/direct-I/O become factual rather than unavailable, and reconcile it with RAMforge's observed working-set/reuse facts.
2. Only after a provider transfer progress/overlap/readiness contract exists (including failure/cancellation and shutdown semantics) evaluate true transfer/compute overlap; keep bounded queue scheduling and provider `wait()` proof until then.
3. Re-evaluate adaptive pending depth or memory-pressure-aware policy with more host-memory observability and repeated paired external runs on quiet hosts; retain static default until wall-time/robustness benefit is reproducible beyond scheduling overhead reduction.
4. If a workload exhibits eviction churn (working set exceeds cache capacity), test bounded reuse-aware retention/prefetch with explicit opt-in and cancellation/cleanup; current validated working set fits with zero evictions, so speculative prefetch remains unjustified.
5. Extend generic validation to additional MoE architectures/layout groups, longer sustained decode and multi-session workloads under separately authorized scope; retain fail-closed provider ownership and manual validation as a separate gate.


## 12. Mission success criteria and deliverables checklist

| Mission criterion | Status / evidence |
|---|---|
| 1. Meaningful evidence-backed residency intelligence or bounded adaptive behavior | Implemented: observed working-set/peak/pressure fields + opt-in bounded adaptive pending-depth policy; section 5/6 |
| 2. Demonstrated efficiency/robustness improvement vs N3.7 or conclusive limiting factor | Demonstrated controlled dense-fixture performance gain (-47.9% Performance request, -82.1% decode observation, +98.4% throughput with native/preflight flat); adaptive scheduling polls -71.7%/bounded staging, wall-time Inconclusive; section 4/6/8 |
| 3. Generic, admission/resource/native-ownership respecting | Geometry/admission/observed-facts only; no model names; static default; explicit bounds/ceilings; provider/native read-only unchanged |
| 4. Asynchronous execution bounded/safe/accurately represented | Provider `query()`/`wait()` proof, fail-closed cleanup, clean residual, no overlap claim; section 7/8 |
| 5. Sustained lifecycle/failure behavior correct | 5×2 NemoChonk, 2×2 DeepSeek, 4 lifecycle, staging12/12, callback/progress/adaptive/external CUDA tests, workspace 1,393/0/159 |
| 6. Representative fixtures/hardware validated | Dense/MoE fixtures + tiny-qwen2moe + NemoChonk RTX 3050 + DeepSeek CPU/GPU auto default; matrix section 9 |
| 7. Reproducible performance claims separated from host effects | Interleaved paired A/B with conditions and isolated provider/preflight/pipeline terms; NemoChonk wall time reported as shared-host/Inconclusive; section 4/6 |
| 8. Documentation/evidence/Hub/publication complete | Report/tracked+external evidence, docs index/roadmap, commits, RAMforge #53/#6 status, forgeCORE #20/#19 open, publication record; section 13/14 |

| Mission section | Where addressed |
|---|---|
| 1 Baseline | Sections 1, 3 |
| 2 Residency-aware intelligence | Sections 5, 6 |
| 3 Bounded adaptive policy | Section 6 |
| 4 Performance engineering | Sections 3, 4 |
| 5 Async evolution | Section 7 |
| 6 Reliability sustained | Section 8 |
| 7 General validation | Sections 8, 9 |
| 8 Architecture/boundaries | Sections 1, 5, 7, 9 |
| 9 Engineering/publication | Sections 10–14 |


## 13. Verification, integrity and publication

Final implementation commit `6f046a4481a153566e8e5dae40be30fccd5e48e1`, base public `a3e8121bf7cd8c98f68ecdd25db27147fcc34ab1`, official binary SHA-256 `c939dab3c343a9f675cb1ceffc4beb8d11c82818f2f1c0b2571df30edf164caf` (`target/debug/ramforge` matches; official run configs verify this hash; N3.7 baseline binary `516b006e...` used only for paired comparison; fixture test binaries hashes in `verification/fixture-test-binaries.sha256`). Public `main` stayed `a3e8121` through evidence collection; no rebase was required.

- **Workspace tests (final tree):** `FORGE_LLAMA_DIR=<canonical native> FORGE_LLAMA_BUILD_DIR=build LD_LIBRARY_PATH=<native/build/bin> env -u FORGE_TEST_MODEL bash scripts/test.sh --workspace --offline --locked` → **1,393 passed / 0 failed / 159 ignored across 48 suites**, exit 0 (`verification/workspace-tests.txt`). Relative to published N3.7 (`1,389 passed / 0 failed / 158 ignored`), the FC-ASYNC-11 base added one passing `gpu_execution` layout-group test (`1,390/0/158`), and N3.8 adds three passing unit tests (working-set observation, adaptive pending decision, adaptive policy validation; logits edge-case assertions extend an existing equivalence test) plus one ignored adaptive hardware test, yielding `1,393/0/159` across 48 suites.
- **Fixture tests:** session fixture `execution_session_fixture*` **7/7 passed** (matrix test skipped for separate 3-trial run; includes sustained workload matrix); bounded fixture **3/3 passed**; paired sustained A/B 3 pairs all exit 0, identical tokens/text/checksums and reset success; matrix 3 trials exit 0, 18 full/fresh vs 12 safety/0 full/12 mapping skips, 0 unavailable breaches.
- **Hardware suites (final tree, GPU baseline 166 MiB, no competing compute app):** staging **12/12**; callback failure injection **1/1**; provider async progress drain **1/1** (27/27 jobs, max pending2, polls19/reaped19, blocking0, clean residual); adaptive drain **1/1** (39/39 jobs, 6 windows, bounds1..=4, effective2→4, grow1/shrink0, polls17/reaped17, blocking0, clean residual); external async regression **6/6**; full ignored cuda_dynamic_expert_real file **3 passed / 1 failed** (existing callback failure injection, existing static progress drain and new adaptive drain passed; single pre-existing unregistered-`qwen2moe` service gate failure unchanged from N3.6/3.7; not acceptance).
- **NemoChonk/DeepSeek/lifecycle:** 10 NemoChonk + 4 DeepSeek + 4 lifecycle runs all exit 0/no breach/clean unload; adaptive external lifecycle grew once (effective4→8) with clean residual; conditions recorded per run (loadavg ~3.2–7.3; GPU baseline 166 MiB except one DeepSeek start reading 169 MiB; no guard breaches); all 18 official run configs match the official binary SHA-256 (`verification/official-run-binary-verification.txt`); N3.8 external adaptive vs static scheduling counters deterministic (polls 608→172; max pending 4→16; staging peak 6,684,672→26,738,688 B within 67,108,864 B; 760/760 jobs).
- **CLI/API fail-closed:** `--gpu-adaptive-residency` without GPU expert flags fails before load; adaptive with default host-resident strategy fails policy validation; adaptive external load-only smoke exits 0 with adaptive enabled/effective4/static limit4 (`verification/cli-fail-closed.log`).
- **Clippy:** `cargo clippy --workspace --all-targets --offline --locked` exit 0, **180 warning lines / 175 located** (`verification/clippy.txt`; same total as N3.7 baseline, no errors, no new warning classes; one pre-existing `too many arguments` warning in `ramforge-cli/src/main.rs` increased 19→20 due to the additive adaptive policy parameter, and the N3.8-introduced clamp-like warning was fixed before commit).
- **Formatting:** repo-wide `cargo fmt --all -- --check` exit 1 with pre-existing drift (`verification/fmt.txt`); all N3.8-changed files are clean under `rustfmt --config skip_children=true` except `crates/ramforge-cli/src/main.rs`, `crates/ramforge-runtime/src/expert_cache.rs` and `crates/ramforge-runtime/src/lib.rs`, whose formatting checks were verified to fail identically on the pre-N3.8 `a3e8121` versions (pre-existing drift/module ordering; no N3.8-introduced formatting drift); `git diff --check` clean.
- **Native/provider/artifacts:** `scripts/verify-native-r124.sh --skip-cuda` exit 0 (`verification/native-verify.txt`); artifacts sizes/mtimes/SHA-256 unchanged; provider pin/Cargo.lock unchanged; `provider-boundary-record-n38.md` explains no new handoff.
- **Excluded/exploratory:** `exploratory-dev/` contains development A/B logs superseded by final-tree runs; excluded and never used for acceptance. No contended official hardware run is counted (all official runs exit0/no breach; shared-host load conditions are recorded, not assumed quiet).
- **Publication record:** final commits, local/origin/public HEADs, RAMforge #53 and Project #6 item status, forgeCORE #20/#19 status, binary/artifact hashes, native verifier, clean worktree and zero leftover RAMforge processes are recorded externally in `n3-8-evidence/verification/publication.txt`; pre-publication snapshot tracked as `post-integrity-n3-8.txt`.


## 14. Evidence manifest

External root `/home/neon/Documents/CODE LOCAL/forge/n3-8-evidence/` (`bin/ramforge-n3.8`, `bin/ramforge-n3.7-baseline`, fixture test binaries; baseline/rebase/verification artifacts; `diagnosis/`, `fixture/`, `gpu/official/`, `gpu/deepseek-official/`, `lifecycle/`, `verification/`, `exploratory-dev/`). Tracked compact evidence under `evidence/`: root records `baseline-n3-8.txt`, `baseline-rebase-n3-8.txt`, `official-binary.sha256`, `n3.7-reference-binary.sha256`, `n3.6-reference-binary.sha256`, `n3.5-reference-binary.sha256`, `provider-boundary-record-n38.md`, `post-integrity-n3-8.txt`; `plans/n38-adaptive-residency.json`; `requests/requests-n38-{sustained,deepseek,lifecycle,load-only}.jsonl`; `tools/` (adapted guarded GPU/lifecycle/sustained runners and analyzers, paired fixture A/B runner/analyzer, matrix runner/analyzer, integrity/package scripts); `diagnosis/fixture_n37_vs_n38.json` and `.log`; `fixture/fixture-comparison-summary.json` and `fixture/sustained-ab-analysis.json`; `gpu/nemochonk-analysis.json` and `.log`, `gpu/deepseek-analysis.json` and `.log`; `lifecycle/*-analysis.json` (4 strategies); `verification/` containing `workspace-tests.txt`, `clippy.txt`, `fmt.txt`, `fmt-changed-files.txt`, `git-diff-check.txt`, `session-fixture-tests.log`, `bounded-fixture-tests.log`, `staging-fixture-tests.log`, CUDA callback/progress/adaptive/full and external-regression logs, `fixture-trial-conditions.json`, `sustained-ab-trial-conditions.json`, `native-verify.txt`, `cli-fail-closed.log`, `fixture-test-binaries.sha256`, and `official-run-binary-verification.txt`. Raw stdout/stderr/wrapper/config logs remain external by convention; all official N3.8 evidence was produced on final tree `6f046a4` with binary `c939dab...`.
