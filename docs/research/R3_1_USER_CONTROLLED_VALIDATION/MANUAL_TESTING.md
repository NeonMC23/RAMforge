# Manual Testing

## Inline prompt

```sh
ramforge test MODEL.gguf \
  --prompt "What is the capital of France? Answer with the city name only." \
  --expected Paris --max-tokens 16 \
  --performance-profile profiles.json
```

Without `--expected`, the result is a smoke check: execution, non-emptiness and
length are checked, but the status is `inconclusive` and the report says that
semantic correctness is not established.

## Prompt file

```sh
ramforge test MODEL.gguf --prompt-file prompt.txt \
  --performance-profile profiles.json
```

The file is read as UTF-8, bounded to 32 KiB, and treated as prompt data. It is
never executed.

## Named scenario

```sh
ramforge test MODEL.gguf --scenario builtin.factual.capital.v1 \
  --performance-profile profiles.json
```

User scenarios are resolved from the persistent validation registry. Built-ins
are always available.

## Named suite

```sh
ramforge test MODEL.gguf --suite builtin.basic.v1 \
  --performance-profile profiles.json
```

Every scenario result is retained. Aggregate status does not hide failures.

## Evaluation

- Exact text / contains use normalised alphanumeric comparison.
- Token-id checks are exact sequence comparisons.
- Length bounds are objective.
- Repeated runs are compared with the R2 quality evaluator; non-determinism
  makes the result inconclusive unless an objective check already failed.
- Stop reason and output metadata are recorded.

A lexical check is not semantic equivalence. A passed manual test is scoped to
that prompt, model, runtime, token budget and context.

## Immediate EOS

A manual prompt that returns immediate EOS:

- preserves the exact prompt;
- is classified `prompt-incompatible`;
- is not rewritten or retried;
- does not mark the model or runtime as broken.

The user can explicitly try another prompt.
