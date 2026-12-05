# Unified memory and residency intelligence (R4)

New CLI surface:

```sh
ramforge memory estimate MODEL --context 256
ramforge memory inspect MODEL --context 256 --performance-profile profiles.json
ramforge memory calibrate MODEL --mode quick|extended --max-contexts 2 \
  --performance-profile profiles.json
ramforge memory plan MODEL --objective throughput --max-vram 1G \
  --performance-profile profiles.json
ramforge memory pressure
ramforge memory transfer-bench --device cuda --bytes 67108864
ramforge memory capabilities
ramforge memory explain PLAN_ID --performance-profile profiles.json
ramforge moe inspect MOE_MODEL
ramforge moe profile MOE_MODEL --routing-report report.json --capacity 256
```

`memory inspect`/`calibrate` explicitly load the model and record model-loaded
and steady-state snapshots. `memory estimate`/`plan` do not load the model.
Plans are advisory and are not applied.

Real supported operations: GPU-layer placement at load, KV offload at context
creation, page prefetch/release, host-pinned staging, bounded tensor
upload/download. Dynamic weight, KV and expert-granular movement are unsupported
at the pinned native revision and are reported as such.

Memory snapshots, plans, calibration runs, MoE profiles and transfer
measurements persist in the existing profile store. See
`docs/research/R4_UNIFIED_MEMORY_RESIDENCY/`.
