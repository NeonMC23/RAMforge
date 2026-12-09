# R10.5 — Predictive Intelligence, Quality-Gated Optimization & Safe Replanning

Date: 2026-12-09
Campaign baseline: RAMforge `9b717c0`
Native pin: `7fe450e19305b828c199d602c23a8337aaa1f03b`
Native diff hash: `d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`

## 1. Executive summary

R10.5 closes the loop from continuous execution to prediction, comparison,
quality-gated candidate evaluation, persistence and subsequent planning.

Implemented:

- continuous workload identity scoped through the existing performance
  identity (`context_key`), not a parallel identity system;
- real prediction-versus-observation comparison for aggregate throughput and
  time to first token;
- bounded optimization experiments with a baseline and one candidate;
- reuse of R6.1 quality validation, including a real rejection of a faster but
  output-changing candidate;
- a real promotion of a candidate that improved throughput and TTFT while
  preserving exact greedy outputs;
- bounded event/replan records at safe boundaries, with committed native work
  explicitly unchanged;
- persisted optimization history and a promoted continuous configuration that a
  later `schedule continuous --use-promoted` run actually applied;
- extended continuous soak and process-level R9-C coexistence testing.

Completed feedback cycle (real, release build, SmolLM2-135M):

```text
predict baseline throughput/TTFT
  -> execute baseline (3 trials)
  -> persist valid baseline evidence
  -> generate one bounded candidate (prefill 16 -> 128)
  -> execute candidate (3 trials)
  -> compare performance and quality
  -> promote (exact quality, faster throughput/TTFT)
  -> persist promotion
  -> later continuous run uses the promoted config
```

A second, deliberately faster candidate (multi-request long prompt, +14.6%
throughput) was **rejected** because greedy outputs changed beyond the quality
gate (6/9 exact; token agreement 79.16%). This is a required honest outcome.

Verdict: **complete with limitations**. The optimization is narrow (prefill
budget), prediction is empirical and can be systematically biased for a new
candidate, GEP replanning is not re-arbitrated per event, and rollback of a
promoted config is not implemented.

## 2. Baseline and repository state

| Repository | Initial | State |
| --- | --- | --- |
| root `forge` | `1ff9cdac…` | dirty (pre-existing work preserved) |
| `forgeCORE` | `a58f8d73…` | clean |
| `RAMforge` | `9b717c0` | clean |

Native pin and protected hash were re-verified before and after the campaign
and are unchanged. No native file was modified.

## 3. Architecture audit

Reused existing systems:

- `profiling::PerformanceIdentity` / `PerformanceRecord` /
  `PerformanceProfileStore` — evidence storage and compatibility.
- `intelligence::predict::Predictor` — empirical predictions, intervals,
  confidence, compatibility tiers, abstention.
- `intelligence::identity::assess_compatibility` — exact / same-configuration /
  same-model-hardware tiers.
- `intelligence::quality` — `evaluate_quality_groups`, token agreement, edit
  similarity, determinism.
- `runtime_intel::continuous` — real continuous sessions and observations.
- `runtime_intel::controller` — session lifecycle and audit.
- `runtime_intel::events` — new bounded event/replan records.

No second performance identity, predictor, quality gate or global planner was
introduced.

## 4. Research and source dossier

Primary sources inspected:

- RAMforge `profiling.rs`, `intelligence/predict.rs`,
  `intelligence/identity.rs`, `intelligence/quality.rs`;
- continuous session/controller/event code;
- existing R2/R3.1/R6.1 handoffs and the canonical roadmap.

Design choices:

- use the existing `context_key` for continuous scheduling dimensions so old
  stores remain compatible and incompatible workloads cannot share evidence;
- reuse existing quality comparison rather than a new metric;
- use deterministic bounded rules (minimum trials, improvement threshold,
  p95 latency bound) instead of an opaque optimizer;
- record every event and decision with provenance;
- do not claim GEP re-arbitration or rollback that is not implemented.

No third-party implementation code was copied.

## 5. Workload identity model

Continuous identity appends to the existing performance identity:

```text
continuous|active=2|batch=512|prefill=128|policy=balanced|
arrival=scheduled|max_tokens=8|prompt_tokens=...
```

This key is stored in `PerformanceIdentity.context_key` and therefore
participates in the existing exact/same-configuration compatibility assessment.
Single-request and multi-request workloads, different prefill budgets and
different arrival patterns do not share exact evidence.

Evidence scoping was verified by inspecting the persisted records: the
promotion workload and rejection workload produced different `context_key`
values.

## 6. Prediction and confidence model

Predictions use the existing `Predictor` for:

- `generation.throughput`;
- `time-to-first-token`.

Each prediction exposes estimate, lower/upper interval, confidence, evidence
count, similarity, extrapolation and abstention. With no compatible evidence the
predictor abstains; a unit test asserts that abstention survives the
`PredictionComparison` conversion instead of becoming a numeric guess.

Real prediction results (candidate prediction made from baseline evidence):

| Cycle | Metric | Predicted | Observed | Error | Confidence | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Promotion, cycle 1 | throughput | 10.621 tok/s | 12.428 tok/s | 14.53% | 5500 | 1 |
| Promotion, cycle 1 | TTFT | 682.64 ms | 574.75 ms | 18.77% | 5500 | 1 |
| Promotion, cycle 2 | throughput | 10.819 tok/s | 12.878 tok/s | 15.98% | 7800 | 3 |
| Promotion, cycle 2 | TTFT | 668.27 ms | 552.15 ms | 21.03% | 7800 | 3 |
| Rejection | throughput | 37.779 tok/s | 43.276 tok/s | 12.70% | 5500 | 1 |
| Rejection | TTFT | 51.52 ms | 227.62 ms | 77.36% | 5500 | 1 |

Important: more evidence raised confidence from 5500 to 7800, but did **not**
reduce candidate throughput error in this comparison. The candidate changes a
scheduling dimension that the empirical predictor does not model directly. This
limitation is recorded rather than hidden.

## 7. Observation and evidence pipeline

```text
continuous session
  -> per-request/per-iteration observations
  -> ContinuousRunSummary (median throughput, TTFT, p95, peaks, trials)
  -> PerformanceRecord (continuous context_key, raw trial values)
  -> PerformanceProfileStore
  -> Predictor for the next candidate
```

Only successful baseline/candidate trials are summarized. Failed or rejected
candidates are not promoted into performance evidence. Quality evidence is
attached to the candidate record. The optimization experiment records the
prediction comparisons, quality result, decision, rationale, thresholds and
overhead.

## 8. Candidate generation and evaluation

Bounded candidate dimension: `max_prefill_tokens_per_iteration`.

- one candidate per experiment;
- maximum active/batch/policy are held fixed in the CLI experiment;
- baseline and candidate use the same model, prompts, sampling, context,
  backend, device and trial count;
- each side runs three measured trials after a warmup;
- the decision uses median throughput, p95 completion latency, completed work,
  quality and minimum trial count.

The system does not search a combinatorial configuration space.

## 9. Quality gates

R6.1 quality comparison is used unchanged:

- token identity;
- token agreement;
- token edit similarity;
- text similarity when available;
- stop reason;
- length delta;
- repeated-run determinism.

Real rejection:

```text
candidate throughput 43.276 vs baseline 37.779 tok/s (+14.6%)
quality: 6/9 exact, token agreement 79.16%, edit similarity 91.66%
decision: reject (quality gate)
```

Real promotion:

```text
candidate throughput 12.428 vs baseline 10.621 tok/s (+17.0%)
TTFT 574.75 vs 682.64 ms
p95 completion 643.63 vs 753.15 ms
quality: 3/3 exact, deterministic
decision: promote
```

## 10. Promotion and rollback lifecycle

Promotion requires:

1. supported candidate dimensions;
2. comparable baseline;
3. at least the configured trial count;
4. quality acceptable;
5. median throughput improvement >= threshold (default 5%);
6. p95 completion latency regression <= threshold (default 10%).

A promotion writes `PromotedContinuousConfig` with experiment id, config,
quality status and timestamp. `schedule continuous --use-promoted` loads and
applies it; a real run confirmed prefill 16 was overridden by promoted 128.

Rollback is **not implemented**. A later promotion replaces the previous one;
there is no automatic restore of the prior configuration. This is a known
limitation, not a claimed capability.

## 11. Event model and safe-boundary replanning

New bounded `RuntimeEventQueue`:

- typed events (arrival, admission, completion, cancellation, queue pressure,
  memory pressure, performance deviation, confidence degradation, adaptation,
  reservation release);
- stable identity, session/request/plan ids, source, provenance, observed
  values and confidence;
- deduplication/coalescing within a minimum interval;
- hard capacity with explicit dropped count;
- `ReplanRecord` with boundary, action, rationale and
  `committed_operations_unchanged = true`.

Real continuous session: 6 events (arrival/admission/completion), 4 replan
records, all `committed_operations_unchanged`. Actions were admission at the
next boundary and reservation release.

Limitation: the GEP is not re-run on every event. The current loop performs
admission/adaptation at safe boundaries and records the decision; the GEP gate
remains a session/workload-level plan.

## 12. Continuous workload experiments

Central arrival-during-decode scenario remains valid:

```text
request 1 admitted iteration 0, decoding
request 2 admitted iteration 2 while request 1 decoding
request 2 completed iteration 9
request 1 completed iteration 15
quality/sibling outputs unchanged
ledger 0, sequences remaining 0
```

Soak (SmolLM2, release, 64 requests, 3 repeated sessions):

| Run | Completed | Failed | Iterations | Active peak | Queue peak | Ledger | Sequences |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 64 | 0 | 205 | 4 | 32 | 0 | 0 |
| 2 | 64 | 0 | 205 | 4 | 32 | 0 | 0 |
| 3 | 64 | 0 | 199 | 4 | 31 | 0 | 0 |

Adaptations per run: 12. Queue wait median ~527-551 ms; max ~1.54-1.60 s.
Event queue retained 128, dropped 76 by the explicit 128-event bound.

## 13. Fairness and long-running validation

The continuous runtime retains priority/aging and fair-share prefill. The soak
shows bounded queue growth and no reservation/sequence leaks across repeated
sessions. It does not prove formal starvation freedom or multi-hour stability;
only a 64-request repeated workload was run.

## 14. R9-C coexistence evidence

Process-level coexistence test: the 1.5B overlap benchmark ran while a separate
continuous SmolLM2 session was active.

Idle medians: serial 374.45 ms, overlapped 332.34 ms, overlap 218.99 ms,
93.03% temporal overlap.

Under continuous load medians: serial 1141.74 ms, overlapped 1008.51 ms,
overlap 482.88 ms, 93.78% temporal overlap. All hidden states matched.

Conclusion: overlap remains correct and temporally effective under CPU
contention, but wall time roughly triples. This is process-level coexistence,
not shared-context scheduler integration; no general read/compute overlap or
GPU claim is made.

## 15. Benchmarks and raw results

Release build, SmolLM2-135M, same model/prompts/sampling/context.

Promotion cycle:

| Config | Median throughput | TTFT | p95 completion |
| --- | --- | --- | --- |
| Baseline prefill 16 | 10.621 tok/s | 682.64 ms | 753.15 ms |
| Candidate prefill 128 | 12.428 tok/s | 574.75 ms | 643.63 ms |

Decision overhead: 0.073 ms; measured execution wall: baseline/candidate
session medians. The optimization overhead is negligible relative to execution
for this experiment.

Rejection cycle:

| Config | Median throughput | TTFT | p95 completion |
| --- | --- | --- | --- |
| Baseline prefill 16 | 37.779 tok/s | 51.52 ms | 960.35 ms |
| Candidate prefill 128 | 43.276 tok/s | 227.62 ms | 699.98 ms |

Decision rejected on quality; decision overhead 0.304 ms.

Raw data: `docs/handoff/R10_5_BENCHMARKS_2026-12-09.json`.

## 16. Failure and recovery semantics

Covered:

- insufficient trials -> abstain;
- no meaningful improvement -> reject;
- quality regression -> reject even when faster;
- p95 latency regression -> reject;
- missing evidence -> predictor abstains;
- candidate execution failure -> cycle fails, no promotion;
- event queue overflow -> bounded drop count;
- unsafe event boundary -> abstain;
- continuous native-step/cancellation/reservation failures from R10.4 remain
  covered.

Not implemented: recovery of a promoted configuration after a later failure
(rollback), native context recovery after process death.

## 17. Native and forgeCORE limitations

- native arbitrary interruption remains unavailable;
- physical KV reclamation is not observable;
- no GPU/multi-device continuous validation;
- no native predictor or quality oracle;
- no fabric engine for integrated overlap inside one continuous context.

## 18. Remaining objectives and next dependencies

1. Extend candidate dimensions beyond prefill (batch limit, active cap, policy)
   with explicit comparability.
2. Add prediction-driven decision thresholds and candidate-specific correction
   when evidence shows systematic bias.
3. Add promotion rollback and experiment cooldowns/rate limits.
4. Re-run GEP on declared event classes at safe boundaries, with measured
   planning overhead.
5. Add weighted cost fairness and longer multi-hour soak coverage.
6. Integrate or explicitly reject R9-C overlap inside the continuous scheduler;
   process-level coexistence is not integration.
7. GPU continuous batching only after a safe device batch/KV contract exists.
