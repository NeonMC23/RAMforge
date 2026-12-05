# R3.1 — User-Controlled Model Validation & Calibration

## Mission

R3.1 makes validation and calibration explicit, independent and opt-in.

A model can be inspected, registered and executed without any synthetic prompt
or benchmark. Quality testing and performance calibration are separate
operations with separate evidence, budgets and failure semantics.

## Status

Implemented and demonstrated:

- four validation modes: `none` (default), `quality-only`,
  `calibration-only`, `full`;
- default onboarding performs no generation and no benchmark;
- manual prompts, prompt files, named scenarios, built-in scenarios and suites;
- user-defined scenario and suite persistence;
- built-in, versioned scenario library with size-aware selection;
- explicit abstention for unsupported/unknown tasks;
- generation-result classification, including immediate EOS and
  prompt-incompatibility;
- bounded automatic fallback that preserves both attempts;
- R2 quality evaluator integration with scoped quality evidence;
- independent quick and multi-context extended calibration;
- calibration failures persisted without invalid performance records;
- quality and performance evidence kept as separate domains in the existing
  versioned store;
- shard-aware fast identity and explicit `fast-unverified` / `incomplete`
  verification states;
- normal-run `--evidence` inspection without implicit tests or calibration;
- extensive unit, integration and real-model validation.

Not implemented:

- non-text execution adapters;
- semantic/task quality metrics;
- enforced per-scenario timeout preemption;
- complete cryptographic artifact hashing/cache;
- automatic unconfirmed plan application.

## Navigation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Domain boundaries and data flow |
| [USER_CONTROL.md](USER_CONTROL.md) | Modes, defaults, policy |
| [SCENARIOS.md](SCENARIOS.md) | Scenario format, built-ins, suites, user scenarios |
| [AUTOMATIC_SELECTION.md](AUTOMATIC_SELECTION.md) | Size/task-aware selection and abstention |
| [MANUAL_TESTING.md](MANUAL_TESTING.md) | Inline prompts, prompt files, expected checks |
| [EOS_HANDLING.md](EOS_HANDLING.md) | Immediate EOS, fallback, prompt incompatibility |
| [QUALITY_EVIDENCE.md](QUALITY_EVIDENCE.md) | R2 integration, statuses, scoping |
| [CALIBRATION.md](CALIBRATION.md) | Quick, extended, independent calibration |
| [PERSISTENCE.md](PERSISTENCE.md) | Store schema, migration, conflicts, bounds |
| [IDENTITY_AND_SHARDS.md](IDENTITY_AND_SHARDS.md) | Fingerprints, shards, verification limits |
| [CLI.md](CLI.md) | Commands and examples |
| [TESTING.md](TESTING.md) | Test strategy and counts |
| [REAL_VALIDATION.md](REAL_VALIDATION.md) | Real models and measured behavior |
| [PERFORMANCE.md](PERFORMANCE.md) | Measured overhead |
| [LIMITATIONS.md](LIMITATIONS.md) | Unsupported and deferred work |
| [R3_1_FINAL_REPORT.md](R3_1_FINAL_REPORT.md) | Completion report |

## Quick start

```sh
# Default: inspect and register only. No prompt, no benchmark.
ramforge onboard MODEL.gguf --performance-profile profiles.json

# Quality only: built-in scenarios, no calibration.
ramforge onboard MODEL.gguf --mode quality-only --performance-profile profiles.json

# Manual test: one user prompt, optional expected substring.
ramforge test MODEL.gguf --prompt "Explain RAM versus VRAM." --performance-profile profiles.json

# Automatic test: built-in scenarios selected for the model.
ramforge test MODEL.gguf --automatic --performance-profile profiles.json

# Calibration only: no quality prompt.
ramforge onboard MODEL.gguf --mode calibration-only --level quick \
  --performance-profile profiles.json

# Extended calibration across bounded contexts.
ramforge onboard MODEL.gguf --mode calibration-only --level extended \
  --max-contexts 2 --performance-profile profiles.json

# Both, independently.
ramforge onboard MODEL.gguf --mode full --performance-profile profiles.json

# Inspect evidence and manage scenarios.
ramforge evidence MODEL.gguf --performance-profile profiles.json
ramforge scenarios list --performance-profile profiles.json
ramforge scenarios add --id user.hello.v1 --name Hello \
  --prompt "Reply with the single word: hello." --expected hello \
  --performance-profile profiles.json
```

A smoke check is not comprehensive quality validation. A performance
calibration is not quality evidence. A fast fingerprint is not verified complete
artifact identity.
