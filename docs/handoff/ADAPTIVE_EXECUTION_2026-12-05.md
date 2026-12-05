# Adaptive execution and plan application (R5)

```sh
ramforge execution plan MODEL --objective balanced --max-tokens 16 \
  --performance-profile profiles.json
ramforge execution apply PLAN_ID --performance-profile profiles.json \
  --confirm --policy confirm --prompt "The capital of France is" \
  --max-tokens 16 --runs 2 --warmup 1 --quality-expected Paris
ramforge execution inspect SESSION_ID --performance-profile profiles.json
ramforge execution history --performance-profile profiles.json
ramforge execution compare SESSION_A SESSION_B --performance-profile profiles.json
```

`plan` compiles a versioned executable configuration from model/hardware/memory
and R2 prediction evidence; it does not load the model. `apply` runs preflight,
requires explicit confirmation, loads and executes through the existing
forgeCORE-backed runtime, reconciles requested versus effective settings,
compares predictions, evaluates optional quality, and promotes evidence only if
the measurement is valid and warm.

Rejected/cold/quality-failed sessions are preserved and cannot contaminate
positive performance evidence. Dynamic weight/KV/expert movement remains
unsupported. See `docs/research/R5_ADAPTIVE_EXECUTION/`.
