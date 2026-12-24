#!/usr/bin/env bash
set -euo pipefail
EV="/home/neon/Documents/CODE LOCAL/forge/n3-6-evidence"
REPO="/home/neon/Documents/CODE LOCAL/forge/RAMforge"
REPORT="N3_6_END_TO_END_HYBRID_EXECUTION_PIPELINE_AND_EXPERT_RESIDENCY_ORCHESTRATION_2026-12-24"
DST="$REPO/docs/research/$REPORT/evidence"
mkdir -p "$DST/plans" "$DST/requests" "$DST/tools" "$DST/fixture" "$DST/cpu" "$DST/gpu" "$DST/lifecycle" "$DST/verification"
for f in baseline-n3-6.txt baseline-rebase-n3-6.txt post-integrity-n3-6.txt official-binary.sha256 n3.5-reference-binary.sha256 provider-handoff-cache-transfer-telemetry.md; do
  [ -f "$EV/$f" ] && cp "$EV/$f" "$DST/"
done
[ -f "$EV/fixture/fixture-comparison-summary.json" ] && cp "$EV/fixture/fixture-comparison-summary.json" "$DST/fixture/"
cp "$EV"/plans/n36-*.json "$DST/plans/" 2>/dev/null || true
cp "$EV"/requests/requests-n36-main.jsonl "$EV"/requests/requests-n36-deepseek.jsonl "$EV"/requests/requests-n36-lifecycle.jsonl "$DST/requests/" 2>/dev/null || true
cp "$EV"/tools/*.py "$EV"/tools/*.sh "$DST/tools/" 2>/dev/null || true
[ -f "$EV/cpu/official/cpu-target-summary.json" ] && cp "$EV/cpu/official/cpu-target-summary.json" "$DST/cpu/"
for f in "$EV"/gpu/official/summary.json "$EV"/gpu/official/analysis.json; do
  [ -f "$f" ] && cp "$f" "$DST/gpu/nemochonk-$(basename "$f")"
done
for f in "$EV"/gpu/deepseek-official/summary.json "$EV"/gpu/deepseek-official/analysis.json; do
  [ -f "$f" ] && cp "$f" "$DST/gpu/deepseek-$(basename "$f")"
done
for d in "$EV"/lifecycle/*/analysis.json; do
  [ -f "$d" ] && cp "$d" "$DST/lifecycle/$(basename "$(dirname "$d")")-analysis.json"
done
for f in workspace-tests.txt clippy.txt fmt.txt fmt-changed-files.txt session-fixture-tests.log bounded-fixture-tests.log staging-fixture-tests.log cuda-dynamic-expert-real.log cuda-dynamic-expert-real-full.log cuda-dynamic-expert-callback-real.log cuda-external-experts-real.log fixture-trial-conditions.json native-verify.txt; do
  [ -f "$EV/verification/$f" ] && cp "$EV/verification/$f" "$DST/verification/"
done
echo "packaged into $DST"
