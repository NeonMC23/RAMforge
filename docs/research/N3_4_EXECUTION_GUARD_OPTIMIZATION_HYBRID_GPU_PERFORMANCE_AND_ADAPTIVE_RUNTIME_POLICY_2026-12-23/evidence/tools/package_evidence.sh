#!/usr/bin/env bash
set -euo pipefail
EV="/home/neon/Documents/CODE LOCAL/forge/n3-4-evidence"
REPO="/home/neon/Documents/CODE LOCAL/forge/RAMforge"
DST="$REPO/docs/research/N3_4_EXECUTION_GUARD_OPTIMIZATION_HYBRID_GPU_PERFORMANCE_AND_ADAPTIVE_RUNTIME_POLICY_2026-12-23/evidence"
mkdir -p "$DST/plans" "$DST/requests" "$DST/tools" "$DST/fixture" "$DST/cpu" "$DST/gpu" "$DST/verification"
for f in baseline-n3-4.txt post-integrity-n3-4.txt cpu-binary.sha256 cuda-binary.sha256 n3.3-binary.sha256 official-binary.sha256 provider-handoff-timing-contract.md exploratory-notes.txt; do
  [ -f "$EV/$f" ] && cp "$EV/$f" "$DST/"
done
[ -f "$EV/fixture/fixture-comparison-summary.json" ] && cp "$EV/fixture/fixture-comparison-summary.json" "$DST/fixture/"
cp "$EV"/plans/n34-*.json "$DST/plans/" 2>/dev/null || true
cp "$EV"/requests/requests-n34-main.jsonl "$EV"/requests/requests-n34-deepseek.jsonl "$DST/requests/" 2>/dev/null || true
rm -f "$DST/requests/requests-n34-deepseek-v1.jsonl" "$DST/requests/requests-n34-main-4tok-exploratory.jsonl" "$DST/requests/requests-n34-main-8tok-exploratory.jsonl"
cp "$EV"/tools/*.py "$EV"/tools/*.sh "$DST/tools/" 2>/dev/null || true
for f in "$EV"/cpu/official/cpu-target-summary.json; do
  [ -f "$f" ] && cp "$f" "$DST/cpu/"
done
for f in "$EV"/gpu/official/summary.json "$EV"/gpu/official/analysis.json; do
  [ -f "$f" ] && cp "$f" "$DST/gpu/nemochonk-$(basename "$f")"
done
for f in "$EV"/gpu/deepseek-official/summary.json "$EV"/gpu/deepseek-official/analysis.json; do
  [ -f "$f" ] && cp "$f" "$DST/gpu/deepseek-$(basename "$f")"
done
for f in workspace-tests.txt clippy.txt session-fixture-tests.log bounded-fixture-tests.log native-verify.txt publication.txt; do
  [ -f "$EV/verification/$f" ] && cp "$EV/verification/$f" "$DST/verification/"
done
echo "packaged into $DST"
