# Known Limitations

## Implemented but unobservable

- KV dtype effective value.
- Flash-attention effective mode.
- Load mode/repack effective behavior.
- KQV/op offload effective behavior.

These fields are forwarded or requested but not proven by a native getter. They
remain `Unverifiable`/`Unknown` after reconciliation.

## Approximate

- Preflight uses estimates and point-in-time free memory; it is not an allocation
  guarantee.
- Load transitions are coarse (derived from a successful benchmark call), not
  per-phase native callbacks.
- Peak RAM/VRAM predictions are ~10% conservative in tested cases.
- Fallback is limited to compiled alternatives; no arbitrary search.
- Context/output overrides are refused rather than re-predicted.

## Unsupported

- Dynamic weight/layer movement.
- Dynamic KV relocation.
- Expert-granular movement.
- Automatic unreviewed application.
- Semantic quality validation.
- Guaranteed allocation from preflight.

## Not validated

- Multi-GPU adaptive application.
- Vulkan adaptive apply in this campaign (CUDA and CPU were exercised).
- Real MoE adaptive execution.
- Multi-machine evidence transfer.
- Long-context adaptive plans beyond 256 tokens.
- Load failure/context failure paths with real hardware.

## Deferred

- Apply plans by restarting an already running engine.
- Automatic failover after a native load failure.
- Richer per-phase native lifecycle callbacks.
- Continuous pressure-driven adaptation.
- Learned predictor beyond the deterministic R2 empirical model.
