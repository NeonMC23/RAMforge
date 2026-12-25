#!/usr/bin/env bash
set -euo pipefail
EV="/home/neon/Documents/CODE LOCAL/forge/n3-8-evidence"
REPO="/home/neon/Documents/CODE LOCAL/forge/RAMforge"
REPORT="N3_8_EVIDENCE_DRIVEN_ADAPTIVE_EXECUTION_AND_RESIDENCY_OPTIMIZATION_2026-12-25"
DST="$REPO/docs/research/$REPORT/evidence"
mkdir -p "$DST/plans" "$DST/requests" "$DST/tools" "$DST/fixture" "$DST/gpu" "$DST/lifecycle" "$DST/verification" "$DST/diagnosis"
for f in baseline-n3-8.txt baseline-rebase-n3-8.txt post-integrity-n3-8.txt official-binary.sha256 n3.7-reference-binary.sha256 n3.6-reference-binary.sha256 n3.5-reference-binary.sha256 provider-boundary-record-n38.md; do
  [ -f "$EV/$f" ] && cp "$EV/$f" "$DST/"
done
cp "$EV"/plans/n38-*.json "$DST/plans/" 2>/dev/null || true
cp "$EV"/requests/requests-n38-*.jsonl "$DST/requests/"
cp "$EV"/tools/*.py "$EV"/tools/*.sh "$DST/tools/" 2>/dev/null || true
cp "$EV"/diagnosis/* "$DST/diagnosis/" 2>/dev/null || true
cp "$EV"/fixture/fixture-comparison-summary.json "$DST/fixture/" 2>/dev/null || true
cp "$EV"/fixture/sustained-ab-analysis.json "$DST/fixture/" 2>/dev/null || true
cp "$EV"/gpu/official/analysis.json "$DST/gpu/nemochonk-analysis.json" 2>/dev/null || true
cp "$EV"/gpu/official/analysis.log "$DST/gpu/nemochonk-analysis.log" 2>/dev/null || true
cp "$EV"/gpu/deepseek-official/analysis.json "$DST/gpu/deepseek-analysis.json" 2>/dev/null || true
cp "$EV"/gpu/deepseek-official/analysis.log "$DST/gpu/deepseek-analysis.log" 2>/dev/null || true
for d in "$EV"/lifecycle/*/analysis.json; do
  [ -f "$d" ] && cp "$d" "$DST/lifecycle/$(basename "$(dirname "$d")")-analysis.json"
done
for f in workspace-tests.txt clippy.txt fmt.txt fmt-changed-files.txt git-diff-check.txt session-fixture-tests.log bounded-fixture-tests.log staging-fixture-tests.log cuda-dynamic-expert-real-full.log cuda-dynamic-expert-callback-real.log cuda-dynamic-expert-progress-real.log cuda-dynamic-expert-adaptive-real.log cuda-external-experts-real.log fixture-trial-conditions.json sustained-ab-trial-conditions.json sustained-ab-analysis.json sustained-fixture-analysis.json sustained-fixture-analysis.log native-verify.txt contended-evidence-index.txt cli-fail-closed.log official-run-binary-verification.txt fixture-test-binaries.sha256; do
  [ -f "$EV/verification/$f" ] && cp "$EV/verification/$f" "$DST/verification/"
done
echo "packaged into $DST"
