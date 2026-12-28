#!/usr/bin/env bash
# Recreate all seven face tables, then use that exact run for construction.
set -euo pipefail
cd "$(dirname "$0")"
export JOBS="${JOBS:-4}"
log="$(mktemp "${TMPDIR:-/tmp}/q7-coverage.XXXXXXXX")"
echo "Count log $log"
bash Q7/replay.sh regenerate | tee "$log"
work="$(sed -n '1s/^Working directory //p' "$log")"
[[ -n "$work" && -f "$work/private/q6-130.bin" ]]
cmp "$work/private/q6-132.bin" Q7/Corner/seeds.bin
cmp "$work/private/q6-132.bin" CornerPlus/Q6.bin
bash Audit/rerun.sh construct "$work"
echo "PASS coverage and construction using the same regenerated tables"
