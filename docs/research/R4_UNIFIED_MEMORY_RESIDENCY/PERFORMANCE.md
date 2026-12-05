# Performance and Overhead

| Operation | Time | Notes |
|---|---:|---|
| `memory estimate` | 0.174 s | metadata + machine profile; no model load |
| `memory plan` | 0.153 s | estimates + registry; no model load |
| `memory pressure` | 0.082 s | machine profile; no model load |
| `moe inspect` | 0.164 s | GGUF metadata only |
| `memory inspect` 1.5B CPU | ~1.5 s | explicit model load + context |
| `memory inspect` 7B CPU | ~4.1 s | explicit load; 7.29 GB PSS |
| `memory calibrate` extended, 2 contexts | ~1.7 s | two loads, 4 snapshots |
| CUDA inspect | model-load bound (~2–3 s) | context + snapshot |
| transfer bench 64 MiB, 5 iterations | device dependent | includes allocation/warmup/readback |

The non-executing planning path is inexpensive relative to model load or
inference. Memory inspection is explicit and opt-in; default onboarding does not
trigger it.

No full model hashing is performed. Transfer measurements are bounded to
1 MiB–256 MiB and at most 10 iterations.
