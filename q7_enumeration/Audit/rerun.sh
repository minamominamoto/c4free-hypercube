#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
src="$PWD"
work="$(mktemp -d "${TMPDIR:-/tmp}/Q7-audit.XXXXXXXX")"
echo "Scratch directory $work"
jobs="${JOBS:-4}"
[[ $jobs =~ ^[1-8]$ ]] || exit 2
py="${PYTHON:-python3}"
case "${1:-construct}" in
  read) cp Audit/completions.csv "$work/completions.csv" ;;
  construct)
    "${CXX:-c++}" -std=c++17 -O3 -pthread -include algorithm -include numeric -include functional -include tuple -include utility -include cstdlib Audit/Construct.cpp -o "$work/construct"
    # Optional path to the fresh directory printed by Q7/replay.sh regenerate.
    input="${2:-$src/Q7}"
    ( cd "$input"; "$work/construct" "$jobs" ) > "$work/completions.csv"
    cmp "$work/completions.csv" Audit/completions.csv ;;
  *) echo 'Choose read or construct'; exit 2 ;;
esac
"$py" -B Audit/reconcile.py "$work/completions.csv" "$work/maps" | tee "$work/reconciliation.txt"
diff -r "$work/maps" Audit/maps
diff -u "$work/reconciliation.txt" Audit/reconciliation.txt
"$py" -B Audit/verify.py > "$work/rows.csv" 2> "$work/summary.txt" || { cat "$work/summary.txt"; exit 1; }
diff -u "$work/rows.csv" Audit/rows.csv
diff -u "$work/summary.txt" Audit/summary.txt
cat "$work/summary.txt"
"$py" -B Audit/check_maps.py | tee "$work/map-check.txt"
diff -u "$work/map-check.txt" Audit/map-check.txt
echo 'PASS construction ledger, explicit cube maps, mass and abstract graph tests'
