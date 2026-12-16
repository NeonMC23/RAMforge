# M1 — Safe Supervisor Operational Lifecycle

Date: 2026-12-16  
Baseline: RAMforge `fd9053e4ed0090cd500a800e3b246c6e5e0b2b8a`  
Implementation commit: `ce343a656096debaa47740a6e436dc39cb8e2990`  
Verdict: **COMPLETE**

Scope: RAMforge only. Root forge, forgeCORE and native llama.cpp were not modified.

## 1. Truthful graceful drain and shutdown

- Added `ShutdownOptions`, `ShutdownReport`, `ChildProcessSummary` and
  `WorkloadExecutor::execute_for_shutdown` / `child_process_cleanup` in the
  runtime supervisor.
- `RuntimeSupervisor::shutdown_with_options_and_hook` drains admitted workload
  work through the existing intent/journal/operation lifecycle at safe
  workload boundaries with an explicit positive timeout; queued admitted work
  can opt out via `--no-drain-workloads` and is requeued as registered.
- Running workloads without a durable terminal record are classified
  `recovery_required` with an explicit unknown-outcome reason and are never
  replayed. Running workloads with a terminal journal record are reconciled
  from that durable record without replay.
- `clean_shutdown=true` requires: stopped state, no pending recovery, no active
  unresolved workloads, zero observed ledger/sequence residue with complete
  observation, all owned children reaped, healthy journal, no deadline miss,
  and no failure reasons. `SupervisorSnapshot::validate` rejects persisted
  clean-shutdown snapshots that contain pending recovery, unresolved active
  workloads, or resource residue.
- Repeated shutdown calls are idempotent: when already stopped, no new journal
  record or terminal update is appended.
- The CLI supervisor executor enforces drain deadlines, kills and waits on the
  child process, reports owned/reaped/outstanding counts, and records timeout
  as recovery-required rather than clean shutdown.

## 2. Automatic startup reconciliation

Added `runtime_intel::reconciliation` reusing the existing `ConfigStore`,
`DurableJournal`, `GlobalOperationRegistry`, adaptation baseline context and
global operation lifecycle; no parallel registry or repair journal was added.

`RuntimeSupervisor::start_with_config` (also reached from `supervisor run`
using `--config`, or `--runtime-config` fallback, and persisted snapshot config
path) automatically:

- inspects configuration version/effective content against durable operation
  records and pending adaptation transactions;
- safely rolls back interrupted adaptation transactions to the durable
  baseline, persisting repair proposed→arbitrated→authorized before mutation
  and completing/failing the repair and original operations durably;
- reconciles configuration versions lacking durable operation records with
  durable repair operations;
- resumes interrupted reconciliation repair operations idempotently from their
  persisted authorization state;
- fails closed to `RecoveryRequired` or `Degraded` with persisted actionable
  reasons for degraded journals, corrupt/inconsistent operation records,
  unsupported incomplete operations, unreadable config, snapshot/config
  version mismatch or undecodable baselines;
- preserves completed workloads and existing recovery-required workloads
  without replay; recovery authorization remains mandatory.

Manual `supervisor reconcile [--repair --confirm]` uses the same runtime
reconciliation path, preserving its existing output fields plus explicit
failure/repair reporting. `--fault-at` supports deterministic child-process
crash injection at repair phases for diagnostics and tests.

## 3. Observable status

`supervisor runtime-status` JSON/human now report:
- startup reconciliation consistency, repairs performed, operation IDs, reasons;
- shutdown cleanliness and reasons;
- drain state, timeout, deadline outcome, drained/requeued/recovery workloads;
- unresolved workloads, pending recovery;
- observed ledger/sequence residue and observation completeness;
- child-process cleanup state/counts;
- degraded/unsupported states remain explicit; existing live-metric
  unsupported/null semantics are unchanged.

`supervisor shutdown` JSON retains snapshot fields and adds
`shutdown_report`, unresolved workload, pending recovery, resource and child
process summaries. Human output reports the same drain/shutdown/cleanup facts.

## 4. Validation

- `cargo test --workspace`: **1142 passed; 0 failed; 90 ignored**.
- `cargo clippy -p ramforge-runtime -p ramforge-cli --all-targets`: exit 0,
  pre-existing warnings only, no warnings in the new/updated M1 files.
- Focused new tests: 30 supervisor runtime unit tests (including 13 new M1
  cases), 7 CLI operational lifecycle integration tests, and 2 ignored
  real-model shutdown tests.
- Short real Qwen2.5-1.5B Q4_0 CPU/forgeCORE validation:
  - Graceful drain (`supervisor_shutdown_drains_real_qwen_workload_with_bounded_latency`):
    shutdown latency **2741 ms**, clean shutdown true, drain state `drained`,
    workload completed, ledger/sequence zero, child cleanup
    `all-owned-reaped` owned=1 reaped=1 outstanding=0, exactly one
    `WorkloadCompleted` and one `SupervisorShutdown` record, no lingering
    child process, repeated shutdown idempotent.
  - Timeout (`supervisor_shutdown_timeout_kills_reaps_real_child_and_reports_recovery_required`):
    50 ms deadline, shutdown latency **69 ms**, clean shutdown false,
    deadline_exceeded true, workload recovery-required with pending recovery,
    child cleanup `all-owned-reaped` owned=1 reaped=1 outstanding=0, no
    lingering child process.
- Existing focused real tests re-run successfully: configuration repair,
  combined config/registry reconciliation, optimization fault phases, combined
  supervisor/session/adaptation/registry recovery, registry tail replay,
  supervisor recovery and supervisor transition pause-crash recovery.
- No multi-hour endurance campaign was launched.

## 5. Remaining limitations

- No native abort/cancellation binding was added; generic in-process executors
  must implement `execute_for_shutdown` to interrupt an in-flight call. The CLI
  executor enforces deadlines by killing and reaping its child process.
- A pre-existing persisted `Running` workload without a terminal journal record
  remains conservatively recovery-required and is never replayed or guessed.
- Automatic config repair requires an attached config path (`--config`,
  `--runtime-config`, or persisted `snapshot.config_path`); without it pending
  adaptation repair fails closed explicitly.
- Unsupported live telemetry, native context/KV migration, live in-session
  config mutation, CUDA/native changes and detached endurance lifecycle remain
  out of scope.
