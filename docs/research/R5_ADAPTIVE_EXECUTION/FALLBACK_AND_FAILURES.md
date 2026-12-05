# Fallback and Failures

## Bounded fallback

Fallback is allowed only when:

- policy is `best-effort`;
- user passed `--allow-fallback`;
- primary preflight is not permissively OK;
- at most two alternatives from the compiled plan are tried.

It never silently reduces context, output tokens, KV precision, quality
requirements or batch dimensions. Alternatives are compiled configurations from
the same plan.

## Observed fallback

A CUDA-full plan was applied by a CPU-only process:

- primary GPU preflight: Unsupported (no executable GPU);
- GPU half alternative: Unsupported;
- CPU alternative: Passed;
- session `fallback_reason` = "primary configuration failed preflight; fallback to
  0 GPU layers";
- config id changed to the CPU config;
- predictions were recomputed for the CPU identity before comparison;
- CPU execution completed and promoted valid evidence.

Without `--allow-fallback`, the primary would be Rejected.

## Terminal failures

- missing confirmation → Rejected;
- unsupported primary without allowed fallback → Rejected;
- load/context failure → Failed (error persisted);
- quality failure → execution completes, promotion Rejected;
- cold/no-warmup → execution completes, promotion Rejected;
- output-budget mismatch with plan → error before execution;
- no candidate satisfies memory constraints → planning error.

## Retry budget

No unbounded retry loop. Fallback is capped at two alternatives. Each attempt is
represented in the session/notes and preserves the original failure.
