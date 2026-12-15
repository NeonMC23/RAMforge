#!/usr/bin/env bash
# Reproducible chronological stage-cost calibration measurements.
# Usage: FORGE_TEST_MODEL=/path/model.gguf scripts/calibrate_stage_costs.sh [iterations] [output.json]
# Requires the built ramforge binary at target/debug/ramforge or RAMFORGE_BIN.
set -euo pipefail
MODEL="${FORGE_TEST_MODEL:?FORGE_TEST_MODEL must point to a local GGUF}"
ITERATIONS="${1:-24}"
OUTPUT="${2:-stage_calibration_records.json}"
BIN="${RAMFORGE_BIN:-./target/debug/ramforge}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/ramforge-calibration.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
python3 - "$WORK" <<'PY'
import json, sys
work = sys.argv[1]
configs = {
    1: {"max_active": 2, "max_prefill_tokens": 64},
    2: {"max_active": 2, "max_prefill_tokens": 128},
    3: {"max_active": 4, "max_prefill_tokens": 128},
    4: {"max_active": 4, "max_prefill_tokens": 256},
}
for version, values in configs.items():
    json.dump({
        "schema_version": 1,
        "version": version,
        "config": {
            "max_active": values["max_active"],
            "max_batch_tokens": 512,
            "max_prefill_tokens": values["max_prefill_tokens"],
            "policy": "balanced",
        },
        "updated_at_unix_ms": 0,
    }, open(f"{work}/cfg{version}.json", "w"))
short = [{"prompt": f"The capital of France is {i}", "max_tokens": 8, "seed": i + 1} for i in range(4)]
long = [{"prompt": "The quick brown fox jumps over the lazy dog. " * 12 + str(i), "max_tokens": 16, "seed": i + 10} for i in range(4)]
json.dump(short, open(f"{work}/short.json", "w"))
json.dump(long, open(f"{work}/long.json", "w"))
PY
for i in $(seq 1 "$ITERATIONS"); do
  version=$(( (i - 1) % 4 + 1 ))
  if [ $((i % 2)) -eq 0 ]; then req="$WORK/long.json"; else req="$WORK/short.json"; fi
  "$BIN" schedule continuous "$MODEL" \
    --context 512 --batch 512 --ubatch 512 \
    --runtime-config "$WORK/cfg${version}.json" \
    --max-tokens 16 --host-budget 512MiB --headroom 32MiB \
    --requests-json "$req" --confirm --json > "$WORK/run_${i}.json" 2> "$WORK/run_${i}.err" || {
      cat "$WORK/run_${i}.err" >&2
      exit 1
    }
done
python3 - "$WORK" "$ITERATIONS" "$OUTPUT" <<'PY'
import json, sys
work, iterations, output = sys.argv[1], int(sys.argv[2]), sys.argv[3]
runs = [json.load(open(f"{work}/run_{i}.json")) for i in range(1, iterations + 1)]
records = []
for previous, current in zip(runs, runs[1:]):
    predicted = previous["observation"]["stage_cost"]
    observed = current["observation"]["stage_cost"]
    for stage in ("prefill", "decode"):
        records.append({
            "stage": stage,
            "scope": "smollm2-varied-runs",
            "predicted_ns": float(predicted[f"{stage}_median_ns_per_token"]),
            "observed_ns": float(observed[f"{stage}_median_ns_per_token"]),
            "interval_low_ns": float(predicted[f"{stage}_interval_low_ns"]),
            "interval_high_ns": float(predicted[f"{stage}_interval_high_ns"]),
        })
json.dump(records, open(output, "w"), indent=2)
print(f"wrote {len(records)} chronological records from {len(runs)} runs to {output}")
PY
