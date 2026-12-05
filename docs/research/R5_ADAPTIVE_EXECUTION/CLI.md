# CLI

## Plan

```text
ramforge execution plan MODEL [--objective throughput|ttft|memory|context|balanced|constrained]
  [--context N] [--threads N] [--device ...] [--gpu-layers N]
  [--max-ram SIZE] [--max-vram SIZE] [--max-tokens N]
  [--performance-profile PATH] [--json]
```

Compiles a plan; no model load, no application.

## Apply

```text
ramforge execution apply PLAN_ID --performance-profile PATH --confirm
  [--policy confirm|strict|best-effort] [--prompt TEXT]
  [--max-tokens N] [--runs N] [--warmup N]
  [--quality-expected TEXT] [--require-quality]
  [--allow-fallback] [--json]
```

Requires explicit confirmation. Output budget must match the compiled plan;
otherwise the command refuses rather than producing incomparable evidence.

## Inspect / history / compare

```text
ramforge execution inspect SESSION_ID --performance-profile PATH [--json]
ramforge execution history --performance-profile PATH [--limit N] [--json]
ramforge execution compare SESSION_A SESSION_B --performance-profile PATH [--json]
```

## Example session output

```text
Execution session: state=execution-completed quality=passed
authorization: policy=require-confirmation confirmed=true approved=true
preflight: overall=passed
observation: load=... ttft=... decode=...
reconciliation: overall=Partial
prediction decode.throughput predicted=... actual=... rel_error_bps=... inside=true
promotion: Promoted
transitions: ...
```

## Distinctions

- `plan` is not `apply`.
- `--confirm` controls a real authorization boundary.
- `--policy strict` can refuse unknown settings.
- `--policy best-effort` still requires confirmation and explicit fallback.
- A plan with no measured evidence is labelled memory/feasibility based.
