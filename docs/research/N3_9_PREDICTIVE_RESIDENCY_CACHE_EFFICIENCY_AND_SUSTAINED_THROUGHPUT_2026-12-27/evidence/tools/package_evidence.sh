#!/usr/bin/env bash
set -euo pipefail
EV="/home/neon/Documents/CODE LOCAL/forge/n3-9-evidence"
REPO="/home/neon/Documents/CODE LOCAL/forge/RAMforge"
REPORT="N3_9_PREDICTIVE_RESIDENCY_CACHE_EFFICIENCY_AND_SUSTAINED_THROUGHPUT_2026-12-27"
DST="$REPO/docs/research/$REPORT/evidence"
mkdir -p "$DST/plans" "$DST/requests" "$DST/tools" "$DST/observations" "$DST/verification" "$DST/fixture"
for f in baseline-n3-9.txt baseline-rebase-n3-9.txt post-integrity-n3-9.txt official-binary.sha256 baseline-binary.sha256 n3.8-reference-binary.sha256 provider-boundary-record-n39.md; do
  [ -f "$EV/$f" ] && cp "$EV/$f" "$DST/"
done
cp "$EV"/plans/n39-*.json "$DST/plans/"
cp "$EV"/requests/requests_*.jsonl "$DST/requests/"
cp "$EV"/tools/*.py "$EV"/tools/*.sh "$DST/tools/"
for f in n38_external_cache_profile.json fc12_native_cache_characterization.json moe_prefetch_analysis.json moe_prefetch_analysis.log fixture_n39_matrix_summary.json; do
  [ -f "$EV/observations/$f" ] && cp "$EV/observations/$f" "$DST/observations/"
done
for d in "$EV"/fixture/fixture-n39-trial*.log; do
  [ -f "$d" ] && cp "$d" "$DST/fixture/"
done
for f in workspace-tests.txt clippy.txt fmt.txt fmt-changed-files.txt git-diff-check.txt native-verify.txt actual-nemo-metadata-policy.log cli-priority-failclosed.log session-fixture-tests.log bounded-fixture-tests.log fixture-trial-conditions.json fixture-test-binaries.sha256 gpu-validation-deferred.txt; do
  [ -f "$EV/verification/$f" ] && cp "$EV/verification/$f" "$DST/verification/"
done
echo "packaged into $DST"
