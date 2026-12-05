# MoE, Storage and Memory Pressure

## MoE

R4 reuses `moe_routing`:

- `expert_layout` derives per-layer expert bytes from GGUF tensor names/bytes;
- `aggregate_routing` computes frequency, locality, reuse distance and
  simulations;
- `plan_expert_residency` computes hot experts and hit-rate estimates.

`memory_intel::analyze_moe` adds:

- per-layer memory summary;
- per-expert min/max bytes;
- active expert fraction;
- capacity-based working-set bytes;
- hot experts;
- explicit `executable = false` and blocker.

Real structural result for DeepSeek-Coder-V2-Lite Q4_K_M:

- 64 experts, 6 used per token;
- 27 layers;
- 9,527,361,536 routed-expert bytes;
- 270,876,672 shared-expert bytes;
- per-expert bytes 0..6,307,840;
- active fraction 937 bps (6/64);
- no data moved.

A synthetic routing fixture was used only to exercise the working-set path; it
is not presented as a real routing measurement. Physical expert movement remains
unsupported: native page operations are tensor-granular and routing is known
after top-k.

## Storage

`memory estimate` includes model bytes, mmap/file-backed weights and storage
capacity in hardware snapshots, but does not claim streaming performance.

Findings:

- a mapped model is not resident;
- mapped resident pages are reported separately and overlap process RSS;
- storage read throughput is not assumed;
- out-of-core inference is not claimed to be usable merely because mmap works;
- the historical USB2/HDD environment is not assumed current;
- no destructive disk test or large temporary file was created.

## Memory pressure

`classify_pressure` uses:

- host used/available;
- best executable device used/available;
- optional swap.

States:

- normal (<70% used),
- elevated (70–85%),
- high (85–95%),
- critical (≥95% or <256 MiB available),
- unknown.

The worst known dimension wins. Unknown values are not treated as zero. The
classification is point-in-time and does not infer fragmentation.

Observed:

- CPU process: host used ~40%, device unknown, state normal;
- CUDA process: host ~46%, device ~5%, state normal.

## Adaptive actions

R4 implements classification and recommendations only. It does not silently:

- evict model weights;
- reduce context;
- change KV precision;
- stop prefetch;
- change GPU layers;
- alter user-requested settings.

Such actions require an explicit policy and are deferred.
