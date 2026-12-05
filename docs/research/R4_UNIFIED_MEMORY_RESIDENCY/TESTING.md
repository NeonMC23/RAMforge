# Testing

## Command

```sh
FORGE_LLAMA_DIR=/var/tmp/forge-native \
LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin \
cargo test --workspace --no-fail-fast
```

Final R4 result: **868 passed, 0 failed, 51 ignored**.

R3.1 baseline was 844 passed. No existing test removed, weakened or skipped.

## New coverage

### Memory model/accounting

- distinct tiers/components;
- measured vs estimated/allocation/mapped;
- overlap exclusion;
- unaccounted derivation;
- snapshot validation;
- process total not double-counted.

### Estimation

- full GPU weight placement;
- hybrid split;
- sequence scaling;
- estimate validation;
- repack overhead;
- KV formulas (unit + real measurements).

### Residency/plan

- minimum-memory selection;
- budget rejection;
- unsupported dynamic operations;
- no-evidence plan is not a speed claim;
- capability matrix.

### Transfer

- bounded size rejection;
- real CPU and CUDA transfer measurements (manual/real).

### MoE

- structural layout;
- expert byte arithmetic;
- hot-expert working set from a routing aggregate;
- advisory/non-executable status.

### Pressure

- normal;
- high/critical;
- unknown values.

### Persistence

- snapshot/plan round-trip;
- calibration history separate from records/snapshots;
- legacy store without memory domain;
- pruning;
- import/export merge.

### CLI

- root help lists `memory` and `moe`;
- memory subcommands listed;
- MoE inspect/profile listed.

### Regression

- R2 prediction;
- R3 onboarding;
- R3.1 validation modes;
- quality/calibration independence;
- legacy stores;
- CPU/CUDA execution.
