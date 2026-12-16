# R10.17-C4 soak manual validation

This document is the operator procedure for validating a duration-targeted
soak experiment. It reflects the fix for premature finite-workload termination:
the soak child now receives `--duration-seconds`, replenishes requests from the
workload JSON template pool with unique request ids while keeping a bounded
in-flight window, and stops replenishment at the target before draining accepted
work.

## What changed

- `schedule continuous --duration-seconds N` sets a genuine wall-clock target on
  the continuous session (`target_duration_ms` in the report).
- While the target has not been reached, the session maintains at most
  `max_active` requests in flight by cycling the supplied workload templates
  (first pass keeps the original request ids; later passes use fresh ids and
  perturbed seeds). It does not terminate when the initial 256 requests finish.
- When the target is reached, replenishment stops, no new pending arrivals are
  accepted, queued/active work drains to completion, all sequences and logical
  reservations are released, and the session exits with `duration_reached=true`
  and `drained=true`.
- The soak harness passes `--duration-seconds` and a high `--max-iterations`
  bound to the child, uses atomic manifest/verify writes, records report summary
  fields when the child exits, and runs a watchdog only after
  `target_seconds + drain_grace_seconds` (default grace 300 s) so a stuck child
  cannot run forever.
- `soak verify` measures duration from the report's own monotonic
  `totals.wall_ns`, not from launcher timestamps or verification thresholds. It
  requires `report_duration_seconds >= target_seconds`,
  `target_duration_ms == target_seconds * 1000`, `duration_reached=true`,
  `drained=true`, `state=completed`, no session error, all requests completed
  with zero failed/rejected/cancelled, and zero ledger active bytes / remaining
  sequences. It writes `verify.json` into the experiment directory and reports
  explicit failure reasons (for example `duration_shortfall`,
  `workload_not_drained`, `workload_target_not_enforced`,
  `report_missing_or_empty`) with nonzero exit status when any check fails.
- Monitor checkpoints (`checkpoints.jsonl`) and manifests are persisted
  atomically; the monitor records report summary fields when the child exits.
  The monitor does not terminate the child at the target; the child owns
  graceful shutdown and the monitor watchdog is only a late safety bound.

## Build

```bash
cd "<RAMforge>"
export LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin
cargo build --release -p ramforge-cli
```

## Automated regression tests

```bash
export LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin
cargo test -p ramforge-runtime --lib duration_target
cargo test -p ramforge-cli --test soak_verify
# Real-model duration-mode test (local GGUF):
FORGE_TEST_MODEL="/mnt/ssd-2tb/models/qwen2.5-1.5b-instruct-q4_0/qwen2.5-1.5b-instruct-q4_0.gguf" \
  cargo test -p ramforge-cli --test runtime_real continuous_duration_mode -- --ignored --nocapture
```

## Manual 90-minute validation

Use the existing workload and Qwen2.5-1.5B Q4_0. The default launcher/CLI target
is now 5,400 seconds (90 minutes), the mandatory R10-E-33 acceptance duration:

```bash
cd "<RAMforge>"
export LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin
./scripts/run_overnight_soak.sh start
```

For optional 2-hour extended validation (not a mandatory blocker), set
`SOAK_TARGET_SECONDS=7200` before `start`.

Keep the machine powered and otherwise idle. The launcher prints the experiment
ID and paths and detaches both workload and monitor with `setsid`; the terminal
may be closed.

Next-morning inspection:

```bash
./scripts/run_overnight_soak.sh list
./scripts/run_overnight_soak.sh status <experiment-id>
./scripts/run_overnight_soak.sh verify <experiment-id>
```

Successful verification must show all of:

```text
passed=true
duration_ok=true
integrity_ok=true
report_duration_seconds >= 5400   (monotonic session wall time)
drained=true
duration_reached=true
target_duration_ms=5400000
completed == submitted
failed=0 rejected=0 cancelled=0
ledger_active_bytes=0 sequences_remaining=0
reasons=[]
```

The verifier persists `artifacts/soak/<experiment-id>/verify.json` alongside
`manifest.json`, `checkpoints.jsonl`, `report.json`, `stderr.log`, and monitor
logs. Do not edit timestamps, thresholds, or report totals to pass verification,
and do not aggregate shorter runs. On success preserve the manifest, checkpoint
log, report, and verify JSON under `docs/handoff/` (or keep the full experiment
directory intact) and record the verified duration. On failure preserve the
artifacts and keep the objective incomplete.

## Failure diagnostics

- `duration_shortfall`: the child exited before the requested duration; the
  JSON includes `report_duration_seconds` and `duration_shortfall_seconds`.
- `report_missing_or_empty` / `report_invalid_json`: the child was terminated
  before writing a complete report (for example a killed or watchdog-stopped
  child).
- `workload_not_drained`: the session did not reach a drained shutdown state.
- `workload_target_not_enforced` / `workload_target_mismatch`: the report does
  not prove the requested `--duration-seconds` was passed to the workload.
- `ledger_not_zero` / `sequences_remaining`: reservations or sequences leaked.
- `workload_failures` / `workload_rejections` / `workload_cancellations` /
  `incomplete_requests`: request accounting did not complete cleanly.
- `session_not_completed` / `session_error_present` / `watchdog_terminated_child`:
  the session itself failed or a stuck child was stopped by the watchdog.
