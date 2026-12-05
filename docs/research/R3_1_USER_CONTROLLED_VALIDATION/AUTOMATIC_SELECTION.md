# Automatic Scenario Selection

## Preconditions

Automatic text testing requires:

- task contains `text-generation`;
- modality contains `text`;
- the current forgeCORE registry supports the architecture;
- parameter count is available for size-aware selection.

If any precondition fails, selection **abstains** with a reason. No unrelated
prompt is substituted.

## Size bands

| Band | Parameters |
|---|---:|
| Tiny | below 1B |
| Small | 1B to below 4B |
| Medium | 4B to below 14B |
| Large | 14B to below 34B |
| Very Large | 34B and above |
| Unknown | parameter count unavailable |

Parameter count is a difficulty and budget signal, not a quality measurement.

## Selection policy

Initial policy:

- Tiny: smoke + echo;
- Small: smoke + factual capital;
- Medium/Large/Very Large: smoke + capital + arithmetic;
- requested `max_scenarios` truncates;
- token budget filters scenarios;
- fallback is the echo scenario when enabled.

The policy is deterministic. It is a `ScenarioSelectionPolicy`, so it can evolve
without changing the execution engine.

## Abstention examples

| Model | Result |
|---|---|
| Qwen2.5-1.5B | Small → smoke + capital |
| Qwen2.5-7B | Medium → smoke + capital + math (bounded by `--max-scenarios`) |
| SmolLM2-135M | Tiny → smoke + echo |
| Whisper | abstains: speech recognition, audio modality |
| Idol | abstains: image generation |
| phonon | abstains: unknown task/modality |
| Unsupported runtime | abstains: architecture not executable |

Observed automatic selections and results are in `REAL_VALIDATION.md`.

## Non-claims

- No general intelligence score.
- No claim that a Tiny model is worse than a Small model.
- No claim that passing a built-in scenario proves instruction following.
- No automatic test for a task without an implemented strategy.
