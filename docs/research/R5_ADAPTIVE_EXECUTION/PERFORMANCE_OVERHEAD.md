# Orchestration Overhead

| Operation | Time |
|---|---:|
| `execution plan` | 0.148 s |
| `execution history` | 0.007 s |
| CPU adaptive apply (warmup 1, 2 runs) | 2.9 s total |
| CUDA adaptive apply (warmup 1, 2 runs) | 2.35 s total |
| CPU cold apply (warmup 0, 1 run) | 1.48 s |
| Fallback CPU apply from CUDA plan | ~3.4 s |

The planning path is cheap relative to model load and generation. Apply time is
dominated by native model load and the bounded benchmark workload, not by plan
compilation, reconciliation or persistence.

No background service is used. Reports are written once per session with the
existing atomic store save.
