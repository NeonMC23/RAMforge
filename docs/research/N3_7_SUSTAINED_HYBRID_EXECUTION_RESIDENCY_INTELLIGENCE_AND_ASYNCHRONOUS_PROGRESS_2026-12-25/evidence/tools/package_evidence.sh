#!/usr/bin/env bash
set -euo pipefail
EV="/home/neon/Documents/CODE LOCAL/forge/n3-7-evidence"
REPO="/home/neon/Documents/CODE LOCAL/forge/RAMforge"
REPORT="N3_7_SUSTAINED_HYBRID_EXECUTION_RESIDENCY_INTELLIGENCE_AND_ASYNCHRONOUS_PROGRESS_2026-12-25"
DST="$REPO/docs/research/$REPORT/evidence"
mkdir -p "$DST/plans" "$DST/requests" "$DST/tools" "$DST/fixture" "$DST/gpu" "$DST/lifecycle" "$DST/verification" "$DST/diagnosis"
for f in baseline-n3-7.txt baseline-rebase-n3-7.txt post-integrity-n3-7.txt official-binary.sha256 n3.6-reference-binary.sha256 n3.5-reference-binary.sha256 provider-handoff-n37-refinement.md; do
  [ -f "$EV/$f" ] && cp "$EV/$f" "$DST/"
done
cp "$EV"/plans/n37-*.json "$DST/plans/" 2>/dev/null || true
cp "$EV"/requests/requests-n37-*.jsonl "$DST/requests/"
cp "$EV"/tools/*.py "$EV"/tools/*.sh "$DST/tools/" 2>/dev/null || true
cp "$EV"/diagnosis/n36_fixture_decomposition.json "$EV"/diagnosis/fixture_n36_vs_n37.json "$EV"/diagnosis/fixture_n36_vs_n37.log "$DST/diagnosis/" 2>/dev/null || true
cp "$EV"/fixture/fixture-comparison-summary.json "$DST/fixture/" 2>/dev/null || true
cp "$EV"/gpu/official/analysis.json "$DST/gpu/nemochonk-analysis.json"
cp "$EV"/gpu/official/analysis.log "$DST/gpu/nemochonk-analysis.log"
cp "$EV"/gpu/deepseek-official/analysis.json "$DST/gpu/deepseek-analysis.json"
cp "$EV"/gpu/deepseek-official/analysis.log "$DST/gpu/deepseek-analysis.log"
for d in "$EV"/lifecycle/*/analysis.json; do
  [ -f "$d" ] && cp "$d" "$DST/lifecycle/$(basename "$(dirname "$d")")-analysis.json"
done
for f in workspace-tests.txt clippy.txt fmt.txt fmt-changed-files.txt git-diff-check.txt session-fixture-tests.log bounded-fixture-tests.log staging-fixture-tests.log cuda-dynamic-expert-real-full.log cuda-dynamic-expert-callback-real.log cuda-dynamic-expert-progress-real.log cuda-external-experts-real.log fixture-trial-conditions.json sustained-fixture-trial-conditions.json sustained-fixture-analysis.json sustained-fixture-analysis.log native-verify.txt contended-evidence-index.txt; do
  [ -f "$EV/verification/$f" ] && cp "$EV/verification/$f" "$DST/verification/"
done
echo "packaged into $DST"
