# Known Limitations and Deferred Work

## Implemented but with limits

- **Timeouts.** Scenario timeout is stored and validated, but synchronous
  generation is not preempted when it exceeds the timeout. The limitation is
  recorded in quality-run metadata.
- **Quality semantics.** Contains/exact checks are lexical. Passing does not
  prove factual or semantic correctness. No semantic evaluator is used.
- **Instruction tuning detection.** Automatic selection does not reliably know
  whether a model is instruction-tuned. Simple prompts plus explicit
  prompt-incompatibility handling are used instead.
- **Extended calibration.** It sweeps contexts, not the full thread/GPU/batch/KV
  space. It is bounded and not claimed optimal.
- **Model identity.** Fast fingerprint is non-cryptographic and samples headers.
  Complete artifact hashing/cache is not implemented.
- **Shard completeness.** Shard-aware fingerprint covers available shard headers
  and sizes; it is not a full content hash.
- **Non-text adapters.** Speech/image/embedding execution adapters are not
  implemented. They abstain/skip explicitly.
- **Quality store growth.** Quality runs are bounded but not age-pruned by
  default; `profiles --prune` prunes by count.
- **Normal run.** `--evidence` prints information but does not implement
  confirmation-driven automatic testing/calibration. Automatic operation remains
  out of scope.

## Deferred

- semantic/task quality metrics;
- multi-prompt category suites beyond user-defined suites;
- audio/image fixtures and execution;
- enforced preemptive timeouts;
- complete cryptographic artifact hash with cache and revalidation;
- seeded stochastic evaluation;
- automatic value-of-information calibration;
- normal-run confirmation workflow for automatic onboarding;
- production serving integration.

## Unsupported

- treating a text-generation prompt as a test for image/audio/embedding models;
- treating immediate EOS as a model-wide failure;
- treating a fast fingerprint as verified complete identity;
- treating smoke execution as comprehensive quality;
- treating calibration as quality evidence;
- executing arbitrary user scripts as scenarios;
- unbounded retries or Cartesian calibration.
