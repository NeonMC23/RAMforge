# R3.1 Final Report — User-Controlled Model Validation & Calibration

## 1. Executive summary

R3.1 makes onboarding, quality testing and performance calibration independent
and user-controlled.

- Default onboarding is inspect-only: no prompt, no benchmark, no performance
  record.
- Four modes exist: `none`, `quality-only`, `calibration-only`, `full`.
- Manual prompts, prompt files, named scenarios, automatic scenarios and suites
  are supported.
- Built-in scenarios are versioned and size/task-aware.
- Immediate EOS is classified as prompt-incompatibility, not model failure.
- Automatic fallback is bounded and preserves both attempts.
- Quality evidence uses the R2 evaluator and is scoped, persisted and separate
  from performance records.
- Quick and multi-context extended calibration are independent of quality.
- Failed calibration is persisted separately and never creates an invalid
  measurement.
- Shard-aware fast identity includes every shard and never claims cryptographic
  verification.
- `evidence` and `run --evidence` expose existing evidence without implicit
  tests or calibration.

## 2. Repository and commit state

Initial R3.1 state:

| Repository | HEAD | Status |
|---|---|---|
| Root `forge` | `1ff9cda` | RAMforge path changes intentionally uncommitted |
| RAMforge | `a022365` | clean |
| forgeCORE | `a58f8d7` | clean |
| Native | `7fe450e…` | 12 protected modified files unchanged |

Final commits are listed in the delivery response. Only RAMforge is committed and
pushed. No root/forgeCORE changes, force-push, history rewrite, branch deletion or
native modification occurred.

## 3. Architecture changes

New `validation` module:

- `mode.rs` — four explicit modes;
- `generation.rs` — outcome classifier;
- `scenario.rs` — built-ins, manual scenarios, selection;
- `quality_run.rs` — attempts/results/run evidence;
- `runner.rs` — bounded suite and fallback;
- `registry.rs` — scenarios, suites, quality runs.

Extended:

- `PerformanceProfileStore.validation` typed domain;
- onboarding budget carries `mode` and report carries quality status;
- `ArtifactIdentity` verification enum and shard-aware fingerprint;
- CLI `test`, `evidence`, `scenarios`, `run --evidence`, and mode-aware `onboard`.

## 4. New domain types and APIs

- `ValidationMode`;
- `GenerationOutcome`, `GenerationResult`;
- `Scenario`, `ScenarioSource`, `ExpectedCheck`, `Difficulty`, `ModelSizeBand`;
- `ScenarioSuite`;
- `QualityEvidenceStatus`, `ScenarioAttempt`, `ScenarioResult`, `QualityRunRecord`;
- `TestBudget`, `TestSuiteRequest`, `QualityExecutor`;
- `ValidationRegistry`;
- `ArtifactVerification`;
- `inspect_model_set`.

## 5. CLI commands and examples

```sh
ramforge onboard MODEL.gguf                    # default none
ramforge onboard MODEL.gguf --mode quality-only
ramforge onboard MODEL.gguf --mode calibration-only --level quick
ramforge onboard MODEL.gguf --mode full
ramforge test MODEL.gguf --prompt "..." --expected Paris
ramforge test MODEL.gguf --prompt-file prompt.txt
ramforge test MODEL.gguf --scenario builtin.factual.capital.v1
ramforge test MODEL.gguf --suite builtin.basic.v1
ramforge test MODEL.gguf --automatic
ramforge evidence MODEL.gguf --performance-profile profiles.json
ramforge scenarios list|show|add|add-suite|show-suite|remove
ramforge run MODEL.gguf ... --evidence --performance-profile profiles.json
```

## 6. Default onboarding behavior

`onboard` default mode is `none`.

Measured: 0.157 s, no model load/generation/benchmark, zero performance records,
quality `not-requested`. The model and hardware profiles are registered and
existing evidence is reported.

Evidence: implemented, integration-tested with mock executor, and demonstrated
with Qwen2.5-1.5B.

## 7. Manual test demonstration

Prompt: "What is the capital of France? Answer with the city name only."
Expected: `Paris`. 16 tokens. Result: passed objective contains check; no
calibration; no performance record; ~1.6 s.

No-expected manual prompt: successful generation, status `inconclusive`, with an
explicit limited-smoke limitation.

Evidence: demonstrated with a real model.

## 8. Automatic test demonstration

Qwen2.5-1.5B (Small) automatic selected smoke + capital; both passed.

SmolLM2-135M (Tiny) selected smoke + echo; smoke passed and echo failed its
expected check; aggregate failed with per-scenario results preserved.

Whisper and phonon abstained with explicit reasons; no prompt executed.

Evidence: demonstrated with real models.

## 9. No-test workflow demonstration

Default onboarding on Qwen2.5-1.5B created no quality run and no performance
record; only model/hardware/calibration-skip history was registered.

Evidence: real demonstration.

## 10. Quality-only demonstration

`--mode quality-only` on a fresh store: 2 built-in scenarios passed; 0
performance records; 1 quality run; 0 quality-claimed performance records.

Evidence: real demonstration.

## 11. Calibration-only demonstration

Fresh store, smoke level: 1 performance record; quality `not-requested`; 0
quality runs.

Evidence: real demonstration.

## 12. Full-mode demonstration

Fresh store, smoke: 1 performance record + 1 quality run; quality passed; both
modes recorded independently.

Evidence: real demonstration.

## 13. EOS regression results

SmolLM2 manual capital prompt: 0 tokens, stop `eos`, outcome `immediate-eos`,
status `prompt-incompatible`, exact prompt preserved, no retry, no performance
change.

Automatic fallback is unit-tested: original failure and fallback attempt both
preserved; fallback success yields an inconclusive scenario, not a pass.

Evidence: real + unit.

## 14. Scenario-selection behavior

Size bands: Tiny/Small/Medium/Large/VeryLarge/Unknown.
Selection requires text-generation, text modality, runtime support and parameter
count. Unsupported or unknown tasks abstain. Built-ins and suites are versioned.

Evidence: unit-tested size bands + real Small/Tiny/unsupported cases.

## 15. Persistence and migration results

- `PerformanceProfileStore` gains typed `validation` domain with default.
- Old R3 store loaded with empty validation.
- Earlier R3.1 quality runs missing new scope fields loaded via `serde(default)`.
- Scenario/suite conflicts are explicit.
- Import/export/prune are bounded; quality runs are pruned by count.
- Records, quality runs and calibration history remain distinct.

Evidence: integration-tested and real old-store load.

## 16. Model identity and shard findings

Qwen2.5-7B is 2 shards; new fingerprint includes both shard headers and total
size (`shards=2:size=4683073632`). Verification is `fast-unverified`, not a
cryptographic claim. Missing shard test marks `incomplete`. Old single-shard
identity does not match the new identity; old records remain readable and exact
reuse is refused.

Evidence: real 7B inspection + unit tests.

## 17. Normal-run integration

`run --evidence --performance-profile PATH` prints model tasks/shards,
performance compatibility, quality status and recommendations, then proceeds with
ordinary execution. It never tests or calibrates. Without the flag, run is
unchanged.

Evidence: real demonstration.

## 18. Real-model measurements

| Operation | Model | Result | Time |
|---|---|---|---:|
| Default onboarding | Qwen2.5-1.5B | no execution | 0.157 s |
| Evidence | Qwen2.5-1.5B | no execution | 0.155 s |
| Manual test | Qwen2.5-1.5B | passed (expected Paris) | ~1.6 s |
| Prompt-file test | Qwen2.5-1.5B | passed (expected 4) | ~1.1–1.6 s |
| Automatic quality | Qwen2.5-1.5B | passed (2 scenarios) | ~2.8 s |
| Calibration-only | Qwen2.5-1.5B | calibrated | ~1.1–1.4 s |
| Full | Qwen2.5-1.5B | both | ~3.9 s |
| Extended calibration | Qwen2.5-1.5B | 2 contexts | ~11.0 s |
| Manual EOS | SmolLM2-135M | prompt-incompatible | — |
| Automatic | SmolLM2-135M | smoke pass, echo fail | — |
| Unsupported | Whisper | abstained | — |
| Unknown | phonon | abstained | — |

## 19. Workspace test counts

Final command:

```sh
FORGE_LLAMA_DIR=/var/tmp/forge-native \
LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin \
cargo test --workspace --no-fail-fast
```

Result: **844 passed, 0 failed, 51 ignored**. No existing test removed or weakened.

## 20. Performance overhead

Default onboarding 0.157 s and evidence 0.155 s; scenario listing 0.009 s. Quality
and calibration costs are explicit and bounded. No full artifact hashing on
ordinary launch.

## 21. Known limitations

- timeout metadata is not preemptively enforced;
- lexical checks are not semantic validation;
- instruction-tuning detection is heuristic;
- non-text adapters are not executable;
- extended calibration is context-focused, not a full configuration sweep;
- complete cryptographic identity is not implemented;
- automatic run-integrated calibration is not enabled;
- no semantic/task metric.

## 22. Deferred work

Complete artifact hashing/cache/revalidation; semantic/task evaluation; audio/
image adapters; preemptive timeouts; seeded stochastic tests; automatic
value-of-information calibration; confirmation-driven normal-run onboarding.

## 23. Documentation index

`docs/research/R3_1_USER_CONTROLLED_VALIDATION/`:

`README`, `ARCHITECTURE`, `USER_CONTROL`, `SCENARIOS`,
`AUTOMATIC_SELECTION`, `MANUAL_TESTING`, `EOS_HANDLING`, `QUALITY_EVIDENCE`,
`CALIBRATION`, `PERSISTENCE`, `IDENTITY_AND_SHARDS`, `CLI`, `TESTING`,
`REAL_VALIDATION`, `PERFORMANCE`, `LIMITATIONS`, this report.

Also updated: `docs/handoff/ONBOARDING_2026-12-05.md` (to be checked for R3.1
mode semantics) and R3 docs banner.

## 24. Commit hashes and push status

- `87669cd` — user-controlled validation implementation, tests, CLI,
  persistence and handoff updates;
- this R3.1 research dossier — committed separately;
- final pushed HEAD is reported in the delivery response.
