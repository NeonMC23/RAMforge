# Testing

## Command

```sh
FORGE_LLAMA_DIR=/var/tmp/forge-native \
LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin \
cargo test --workspace --no-fail-fast
```

Final R5: **876 passed, 0 failed, 51 ignored**.

R4 baseline: 868 passed. No existing test removed or weakened.

## New tests

### Configuration

- deterministic identity;
- identity changes with execution fields;
- validation and batch/context ordering;
- field capability/status.

### Preflight

- CPU passing checks;
- VRAM constraint failure;
- pressure unknown handling;
- quality requirement classification.

### Lifecycle

- strict policy rejects warnings/unknowns;
- authorization state transition to Rejected;
- registry validation.

### Reconciliation

- exact vs runtime override;
- unavailable effective values.

### Persistence/regression

- legacy store without execution domain;
- R2/R3/R3.1/R4 stores remain readable;
- benchmark schema 23 memory observation.

### CLI

- root help lists `execution`;
- plan/apply/inspect/history/compare listed;
- apply help shows confirmation, policy and quality flags.

## Real integration checks

- CPU adaptive plan → preflight → confirm → load → generate → reconcile →
  compare → promote.
- CUDA adaptive plan → real GPU run → promote.
- Quality regression blocks promotion.
- No confirmation blocks execution.
- Cold run blocks promotion.
- Fallback CPU execution from CUDA plan.
- Output-budget mismatch refuses execution.
- `--max-vram 1G` planning rejects GPU candidate.

## Manual real commands

See `REAL_BENCHMARKS.md` and `CLI.md`.
