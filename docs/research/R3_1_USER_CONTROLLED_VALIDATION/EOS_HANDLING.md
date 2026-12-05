# EOS and Prompt-Incompatibility Handling

## Generation outcomes

`GenerationOutcome` distinguishes:

- `successful-generation`;
- `empty-generation`;
- `immediate-eos`;
- `timeout`;
- `runtime-error`;
- `model-load-error`;
- `unsupported-model`;
- `prompt-incompatible`;
- `inconclusive`.

Classification uses generated token count, stop reason and error text. A load
error is not a prompt failure; immediate EOS is not proof of a broken model.

## Manual prompts

An immediate EOS for a user prompt becomes `prompt-incompatible`. The exact
prompt and result are preserved. There is no automatic fallback and no silent
rewrite. The user can explicitly choose another prompt.

## Automatic tests

Fallback is bounded:

1. execute the selected scenario up to its run count;
2. record every attempt;
3. if the first attempt is prompt-incompatible and a fallback exists, execute
   the fallback once;
4. preserve both attempts;
5. the original scenario remains prompt-incompatible; fallback success produces
   an `inconclusive` aggregate for that scenario with an explicit reason;
6. no more than `max_attempts_per_scenario` and the suite budget are used.

There is no loop that mutates prompts until one succeeds.

## Historical SmolLM2 case

Real result on the local SmolLM2-135M Q4_K_M:

- manual prompt "What is the capital of France? Answer with the city name only."
  produced **0 tokens**, stop reason `eos`;
- result status: `prompt-incompatible`;
- no fallback, no prompt rewrite;
- the model remained registered and usable;
- existing performance evidence was not invalidated.

Automatic Tiny selection used different prompts; the smoke scenario passed while
the echo scenario failed its expected check. This is reported per scenario, not
as a model-wide failure.

## Failure isolation

A prompt-incompatible quality result:

- does not write a performance record;
- does not delete or alter performance records;
- does not mark the model unsupported;
- does not mark the backend broken;
- does not contaminate other model profiles.
