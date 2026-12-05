# Performance and Overhead

Measured on the validation machine with Qwen2.5-1.5B Q4_0 and the local store.
Times include process start, machine/model inspection and registry work where
applicable.

| Operation | Time | Notes |
|---|---:|---|
| Default `onboard` (mode none) | 0.157 s | no model load/generation/benchmark |
| `evidence` | 0.155 s | no execution |
| `scenarios list` | 0.009 s | registry read |
| Manual test (16 tokens) | ~1.6 s | includes model load/context |
| Automatic quality suite (2 scenarios) | ~2.8 s | includes load; two prompts |
| Calibration-only smoke | ~1.1–1.4 s | includes load; one run |
| Full mode (smoke + 2 scenarios) | ~3.9 s | independent quality and calibration |
| Extended calibration, 2 contexts | ~11.0 s | two loads/benchmarks incl. 32 tokens |

## Interpretation

- Default onboarding overhead is inspection and registry work, not inference.
- Quality and calibration costs are explicit user requests.
- Exact profile reuse avoids model load entirely (~0.15 s).
- No full model hashing occurs on ordinary launch.
- Fingerprinting reads a bounded 64 KiB header per shard.
- Test suites are bounded by token/scenario/run budgets; extended calibration is
  bounded by context and minute budgets.

These are wall-clock observations on one machine, not a performance guarantee.
