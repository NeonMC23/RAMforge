# R9/R10 Campaign Results

These files are raw outputs from the 2026-12-07 implementation campaign.

## Shadow plans

Commands used the local Qwen2.5 models and the debug/release RAMforge binary.
Shadow plans make no native calls and apply nothing.

| File | Model | Budget | Result |
|---|---|---|---|
| `shadow_15b_512m.json` | Qwen2.5-1.5B Q4_0 | 512 MiB | feasible candidate selected |
| `shadow_7b_2g.json` | Qwen2.5-7B Q4_K_M | 2 GiB | feasible candidate selected |
| `shadow_7b_512m_strict.json` | Qwen2.5-7B Q4_K_M | 512 MiB | abstained; host peak exceeds budget |

Example:

```bash
ramforge orchestrate shadow MODEL \
  --ram 2GiB --vram 4GiB --context 512 --sequences 2 \
  --max-tokens 8 --backend legacy --json
```

## R9 evidence

`r9_evidence_15b_512m_schema2.json` is a real legacy CPU out-of-core run:

```text
model_bytes=1,060,276,736
ram_budget_bytes=536,870,912
managed_peak_bytes=527,567,920
logical_bytes=physical_bytes=3,879,232,000
out_of_core=true
```

The evidence schema is 2. It records artifact identity, hardware fingerprint,
device, measurement method, conditions, read accounting and evidence class.

## Interpretation limits

- A selected shadow candidate is not an executed configuration.
- Host/device sizes are analytical estimates, not native guarantees.
- The 7B 2 GiB shadow plan does not reproduce the R9 1.99 GiB managed peak; it
  is a planning estimate and must not be cited as a measured peak.
- R9's measured peak remains the authoritative execution evidence.
- No reservation, authorization, placement, KV change or native operation was
  applied by the shadow planner.
