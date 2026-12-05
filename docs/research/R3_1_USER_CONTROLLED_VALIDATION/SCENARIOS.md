# Scenarios and Suites

## Scenario definition

A scenario is data, not code:

- stable id and version;
- name and description;
- task and modalities;
- prompt;
- expected check (`exact text`, `contains`, `token ids`, or none);
- minimum/maximum output characters;
- token budget;
- timeout metadata;
- repeated greedy runs (1–3);
- difficulty, purpose, limitations, tags;
- source: built-in, user, imported;
- creation/update timestamps.

Validation rejects empty prompts, prompts over 32 KiB, token budgets outside
1–512, timeouts outside 1–600 s, more than three runs, non-greedy temperature,
invalid length ranges, and unreasonable output limits.

## Built-in library (version 1)

| ID | Purpose | Check | Tokens |
|---|---|---|---:|
| `builtin.smoke.ready.v1` | single-word execution | contains `ready` | 8 |
| `builtin.echo.ready.v1` | short echo/repetition | contains `RAMforge ready` | 16 |
| `builtin.factual.capital.v1` | simple factual answer | contains `Paris` | 16 |
| `builtin.math.add.v1` | simple arithmetic | contains `4` | 8 |
| `builtin.instruction.list.v1` | instruction following | no expected answer; smoke/length only | 32 |

Built-ins are deterministic and versioned. Changing meaning requires a new id or
version.

## Built-in suites

- `builtin.smoke.v1`: smoke + echo.
- `builtin.basic.v1`: smoke + capital + math.

## User scenarios

Create from flags:

```sh
ramforge scenarios add \
  --id user.hello.v1 --name "Hello" \
  --prompt "Reply with the single word: hello." \
  --expected hello --max-tokens 8 \
  --performance-profile profiles.json
```

Create from JSON:

```sh
ramforge scenarios add --file my-scenario.json \
  --performance-profile profiles.json
```

The JSON file uses the same `Scenario` schema. Imported file source is forced to
user; the file cannot insert a built-in duplicate into the user domain.

Inspect and remove:

```sh
ramforge scenarios list --performance-profile profiles.json
ramforge scenarios show user.hello.v1 --performance-profile profiles.json
ramforge scenarios remove user.hello.v1 --performance-profile profiles.json
```

A user scenario with an existing id/version requires `--replace`; it is never
silently overwritten.

## User suites

Create from JSON with `scenarios add-suite --file suite.json
--performance-profile ...`. A suite references 1–32 scenario ids and has a
stable id/version/source. `scenarios show-suite` displays it. A conflicting
definition is rejected.

## Suites and independent results

A quality run stores every scenario result and every attempt. Aggregate status:

- any failed scenario → failed;
- all unsupported → unsupported;
- all passed → passed;
- otherwise → inconclusive.

One passing scenario never hides a failing one. A fallback success is recorded
separately and does not convert the original scenario into a pass.

## Scope

Each quality result is scoped to:

- model fingerprint;
- hardware/runtime key and context;
- scenario id/version and prompt;
- expected check;
- token budget, run count and temperature;
- stop reason and output metadata;
- evaluation method and known limitations.

It is not a certification of every prompt, context or task.
