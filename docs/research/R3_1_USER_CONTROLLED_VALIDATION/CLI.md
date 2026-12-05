# CLI

## Onboard

```text
ramforge onboard MODEL [--mode none|quality-only|calibration-only|full]
  [--level smoke|quick|microbenchmark|extended]
  [--max-contexts N] [--device ...] [--gpu-layers N]
  [--context N] [--threads N] [--performance-profile PATH] [--json]
```

Default mode: `none`. Default level only matters when calibration is requested.

## Test

```text
ramforge test MODEL [--prompt TEXT | --prompt-file PATH | --scenario ID | --suite ID | --automatic]
  [--expected TEXT] [--max-tokens N] [--max-scenarios N]
  [--device ...] [--gpu-layers N] [--context N] [--threads N]
  [--performance-profile PATH] [--json]
```

Without a selection flag, automatic selection is used. A manual prompt never
falls back or rewrites silently.

## Evidence

```text
ramforge evidence MODEL --performance-profile PATH ...
```

Reports model tasks/modalities/shards, performance compatibility, calibration
history and latest quality status. It never generates or benchmarks.

## Run integration

```text
ramforge run MODEL --ram 8G --prompt "..." \
  --evidence --performance-profile profiles.json
```

`--evidence` prints existing evidence before the ordinary run; it does not test or
calibrate. Without `--evidence`, run behavior is unchanged.

## Scenarios

```text
ramforge scenarios list [--performance-profile PATH] [--json]
ramforge scenarios show ID [--performance-profile PATH] [--json]
ramforge scenarios add --file FILE | --id ID --name NAME --prompt TEXT [options]
ramforge scenarios add-suite --file FILE --performance-profile PATH
ramforge scenarios show-suite ID [--performance-profile PATH]
ramforge scenarios remove ID --performance-profile PATH
```

## Profiles

```text
ramforge profiles --performance-profile PATH
  [--prune] [--max-age-days N] [--max-records N]
  [--import PATH] [--export PATH] [--json]
```

Import includes validation scenarios/suites/quality runs and rejects conflicting
definitions.

## Exit behavior

- Invalid flags/files: non-zero with an error.
- Automatic selection abstains: prints the reason and returns success because
  abstention is a valid outcome.
- Manual quality regression: the command reports the status; it does not crash.
- Unsupported task: explicit `unsupported`/abstention, no execution.
- Calibration failure: reported; existing evidence preserved.

## Help

`--help` states the default `none` mode and the optional nature of testing and
calibration.
