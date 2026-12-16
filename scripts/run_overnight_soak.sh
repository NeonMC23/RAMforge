#!/usr/bin/env bash
# R10.17 independent overnight soak workflow.
#
# Usage:
#   scripts/run_overnight_soak.sh start
#   scripts/run_overnight_soak.sh status [experiment]
#   scripts/run_overnight_soak.sh list
#   scripts/run_overnight_soak.sh resume <experiment>
#   scripts/run_overnight_soak.sh stop <experiment>
#   scripts/run_overnight_soak.sh verify <experiment>
#   scripts/run_overnight_soak.sh report <experiment>
#
# Examples:
#   ./scripts/run_overnight_soak.sh start                          # default 5400 s (90 min)
#   SOAK_TARGET_SECONDS=7200 ./scripts/run_overnight_soak.sh start # optional 2-hour extended validation
#
# The workload runs a duration-targeted continuous session with controlled
# request replenishment: the workload JSON is a template pool, accepted work is
# drained at the target, and `soak verify` checks the report's own monotonic
# `totals.wall_ns`, target enforcement, drained state, request totals, and zero
# ledger/sequence residuals.
#
# The start command detaches the workload and monitor via `setsid` inside the
# Rust soak harness; the terminal may be closed immediately after it prints the
# experiment ID and commands.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${SOAK_BIN:-$ROOT/target/release/ramforge}"
WORKLOAD="${SOAK_WORKLOAD:-$ROOT/docs/handoff/R10_17C4_SOAK_WORKLOAD.json}"
SOAK_DIR="${SOAK_DIR:-$ROOT/artifacts/soak}"
TARGET_SECONDS="${SOAK_TARGET_SECONDS:-5400}"
HOST_BUDGET="${SOAK_HOST_BUDGET:-768MiB}"
MAX_ACTIVE="${SOAK_MAX_ACTIVE:-4}"
CONTEXT="${SOAK_CONTEXT:-1024}"
BATCH="${SOAK_BATCH:-512}"
UBATCH="${SOAK_UBATCH:-512}"
MAX_TOKENS="${SOAK_MAX_TOKENS:-512}"

if [[ -z "${LD_LIBRARY_PATH:-}" ]]; then
  if [[ -d /var/tmp/forge-native/build/bin ]]; then
    export LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin
  elif [[ -d "$ROOT/../native/build/bin" ]]; then
    export LD_LIBRARY_PATH="$ROOT/../native/build/bin"
  fi
fi

if [[ ! -x "$BIN" ]]; then
  echo "error: ramforge release binary not found: $BIN" >&2
  echo "build it with: (cd \"$ROOT\" && cargo build --release -p ramforge-cli)" >&2
  exit 2
fi

find_model() {
  local candidates=(
    "${SOAK_MODEL:-}"
    "/mnt/ssd-2tb/models/qwen2.5-1.5b-instruct-q4_0/qwen2.5-1.5b-instruct-q4_0.gguf"
    "$HOME/Documents/CODE LOCAL/forge/models/qwen2.5-1.5b-instruct-q4_0/qwen2.5-1.5b-instruct-q4_0.gguf"
    "$HOME/Documents/CODE LOCAL/forge/models/SmolLM2-135M-Instruct-Q4_K_M/SmolLM2-135M-Instruct-Q4_K_M.gguf"
  )
  for candidate in "${candidates[@]}"; do
    if [[ -n "$candidate" && -f "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

resolve_experiment() {
  local value="${1:?experiment path or id required}"
  if [[ -d "$value" ]]; then
    printf '%s\n' "$value"
  elif [[ -d "$SOAK_DIR/$value" ]]; then
    printf '%s\n' "$SOAK_DIR/$value"
  else
    echo "error: experiment not found: $value" >&2
    exit 2
  fi
}

command="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi

case "$command" in
  start)
    if [[ ! -f "$WORKLOAD" ]]; then
      echo "error: workload not found: $WORKLOAD" >&2
      exit 2
    fi
    model="$(find_model)" || {
      echo "error: no local soak model found; set SOAK_MODEL to a GGUF path" >&2
      exit 2
    }
    mkdir -p "$SOAK_DIR"
    output="$("$BIN" soak start "$model" \
      --requests-json "$WORKLOAD" \
      --host-budget "$HOST_BUDGET" \
      --max-active "$MAX_ACTIVE" \
      --context "$CONTEXT" \
      --batch "$BATCH" \
      --ubatch "$UBATCH" \
      --max-tokens "$MAX_TOKENS" \
      --target-seconds "$TARGET_SECONDS" \
      --dir "$SOAK_DIR" \
      --confirm --json)"
    printf '%s\n' "$output"
    path="$(printf '%s' "$output" | python3 -c 'import json,sys; print(json.load(sys.stdin)["path"])')"
    id="$(printf '%s' "$output" | python3 -c 'import json,sys; print(json.load(sys.stdin)["experiment"])')"
    echo
    echo "experiment: $id"
    echo "directory:  $path"
    echo "status:     $ROOT/scripts/run_overnight_soak.sh status $id"
    echo "verify:     $ROOT/scripts/run_overnight_soak.sh verify $id"
    echo "resume:     $ROOT/scripts/run_overnight_soak.sh resume $id"
    echo "stop:       $ROOT/scripts/run_overnight_soak.sh stop $id"
    echo "You may close this terminal. The workload and monitor are detached."
    ;;
  status)
    if [[ $# -gt 0 ]]; then exp="$(resolve_experiment "$1")"; "$BIN" soak status "$exp" --json; else "$BIN" soak list --dir "$SOAK_DIR" --json; fi
    ;;
  list)
    "$BIN" soak list --dir "$SOAK_DIR" --json
    ;;
  resume)
    exp="$(resolve_experiment "${1:?experiment required}")"
    "$BIN" soak resume-monitor "$exp" --json
    ;;
  stop)
    exp="$(resolve_experiment "${1:?experiment required}")"
    "$BIN" soak stop "$exp" --confirm
    ;;
  verify)
    exp="$(resolve_experiment "${1:?experiment required}")"
    "$BIN" soak verify "$exp" --json
    ;;
  report)
    exp="$(resolve_experiment "${1:?experiment required}")"
    python3 - "$exp" <<'PY'
import json, pathlib, sys
exp = pathlib.Path(sys.argv[1])
manifest = json.loads((exp / "manifest.json").read_text())
report_path = exp / "report.json"
report = json.loads(report_path.read_text()) if report_path.exists() and report_path.stat().st_size else None
lines = [
    f"# Soak report: {manifest['experiment_id']}",
    "",
    f"- status: {manifest['status']}",
    f"- started_unix_ms: {manifest['started_unix_ms']}",
    f"- stopped_unix_ms: {manifest.get('stopped_unix_ms')}",
    f"- target_seconds: {manifest['target_seconds']}",
    f"- model: {manifest['model']}",
    f"- workload: {manifest['requests_json']}",
    f"- pid: {manifest['pid']} monitor_pid: {manifest.get('monitor_pid')}",
]
if report:
    totals = report.get("totals", {})
    recon = report.get("reconciliation", {})
    wall_seconds = (totals.get("wall_ns") or 0) / 1_000_000_000
    lines += ["", "## Workload", "", f"- state: {report.get('state')}", f"- drained: {report.get('drained')}", f"- duration_reached: {report.get('duration_reached')}", f"- report_duration_seconds: {wall_seconds:.3f}", f"- replenished_requests: {report.get('replenished_requests')}", f"- submitted: {totals.get('submitted')}", f"- completed: {totals.get('completed')}", f"- failed: {totals.get('failed')}", f"- rejected: {totals.get('rejected')}", f"- cancelled: {totals.get('cancelled')}", f"- generated_tokens: {totals.get('generated_tokens')}", f"- ledger_active_bytes: {recon.get('ledger_active_bytes')}", f"- sequences_remaining: {recon.get('sequences_remaining')}"]
out = exp / "report.md"
out.write_text("\n".join(lines) + "\n")
print(out)
PY
    ;;
  *)
    echo "usage: $0 {start|status|list|stop|verify|report} [experiment]" >&2
    exit 2
    ;;
esac
