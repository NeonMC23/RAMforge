# Preflight and Constraints

## Checks

- model fingerprint present;
- architecture supported by the current registry;
- context/batch/microbatch ordering;
- context within model metadata maximum;
- GPU executable when GPU layers requested;
- free VRAM vs estimated VRAM + headroom;
- available host RAM vs estimated host + headroom;
- thread count nonzero;
- memory pressure state;
- quality status when required.

Each check is `Passed`, `Failed`, `Warning`, `Unknown` or `Unsupported`.

`strict_ok` is false for any Failed, Unknown or Unsupported, and (with strict
policy) also for warnings. `permissive_ok` is false only for Failed/Unsupported.

## Policy

`PreflightPolicy`:

- strict;
- allow_unknown;
- require_quality;
- minimum headroom.

Strict policy refuses unknown free memory or unknown pressure. Permissive policy
can authorize warnings, but only with explicit confirmation and a recorded
reason.

## Observed results

- CPU warm apply: all checks passed, strict_ok true.
- CUDA warm apply: host/VRAM checks passed, strict_ok true.
- CUDA plan under a CPU-only process with best-effort/fallback: GPU check
  Unsupported, fallback CPU passed.
- `--max-vram 1G` planning excludes the GPU candidate; no invalid plan is
  produced.

## Non-guarantees

Preflight is not an allocation guarantee. It uses point-in-time free memory,
estimates, and conservative headroom. A load can still fail due to fragmentation,
other processes, or native limits. Such a failure is recorded as a failed
session, not a validated execution.
