#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out="$(mktemp -d "${TMPDIR:-/tmp}/q7corner.XXXXXXXX")"
echo "New files in $out"
shasum -a 256 -c INPUTS.sha256
python3 -B geometry.py >"$out/geometry.txt"
cmp geometry.txt "$out/geometry.txt"
python3 -B incidence.py >"$out/incidence.txt"
cmp incidence.txt "$out/incidence.txt"
"${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra -pedantic Corner.cpp -o "$out/Corner"
"$out/Corner" Q6.bin Q7.txt >"$out/corner.txt"
cmp corner.txt "$out/corner.txt"
for m in Coverage Sharp; do
  lean -o "$out/$m.olean" "$m.lean"
  LEAN_PATH="$out" "$(lean --print-prefix)/bin/leanchecker" -v "$m"
done
echo "PASS geometry, corner exclusion, controls, incidence and Lean"
