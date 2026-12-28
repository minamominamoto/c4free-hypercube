#!/usr/bin/env bash
# Run from an extracted package. All generated files remain in a fresh directory.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
kind="${1:-regenerate}"
jobs="${JOBS:-4}"
[[ "$jobs" =~ ^[1-8]$ ]] || { echo "Choose JOBS from 1 to 8"; exit 2; }
case "$kind" in check|count|regenerate) ;; *) echo "Choose check, count or regenerate"; exit 2;; esac
out="$(mktemp -d "$root/replay.XXXXXXXX")"
echo "Working directory $out"
cd "$out"
mkdir private
compile(){
  "${CXX:-c++}" -std=c++17 -O3 -pthread -include algorithm -include numeric -include functional -include tuple -include utility -include cstdlib "$root/$1.cpp" -o "private/$2"
}
compile Test test
private/test
compile verify verify
private/verify "$root/census.csv" | tee representatives.txt
grep -Fq 'Total 1422 orbits, 265245120 labelled solutions' representatives.txt
py="${PYTHON:-python3}"
"$py" "$root/Saturate.py" "$root/census.csv"
compile Moves moves
private/moves "$root/census.csv" > moves.txt
"$py" "$root/Pivots.py" "$root/census.csv" moves.txt
"$py" "$root/lower/Tiny.py"
names=(first.csv check41.csv balanced.csv unequal.csv last.csv)
if [ "$kind" = check ]; then
  for f in "${names[@]}"; do cp "$root/$f" .; done
else
  if [ "$kind" = regenerate ]; then
    compile generation/base/Small SmallBase
    compile generation/base/Six SixBase
    for f in Five53 Six AuditFaces; do compile "generation/$f" "$f"; done
    private/SmallBase 54
    private/SixBase 131
    private/AuditFaces
    private/Five53
    private/AuditFaces 53
    private/Six 130
    private/AuditFaces 130
  else
    cp "$root"/private/q5-*.bin private/
    for k in 130 131 132; do cp "$root/private/q6-$k.bin" private/; done
  fi
  if command -v shasum >/dev/null; then shasum -a 256 -c "$root/faces.sha256"; else sha256sum -c "$root/faces.sha256"; fi
  compile lower/Ledger ledger
  compile lower/Count counter
  private/ledger private > represented.txt
  private/counter test private 1
  private/counter 5 private "$jobs" > counted5.txt
  private/counter 6 private "$jobs" > counted6.txt
  "$py" "$root/lower/Compare.py"
  compile CornerAudit direct
  private/direct "$root/census.csv" | tee corner.txt
  compile Ends ends
  compile Seams seams
  private/ends 43 | tee special.txt
  grep -Fxq 'triples 5886 shape 4416 pair 1176 interiors 420302 four_lists 26544 possible 0' special.txt
  private/ends 40 > first.csv
  private/seams 132 131 "$jobs" > check41.csv
  private/seams 131 131 "$jobs" > balanced.csv
  private/seams 132 130 "$jobs" > unequal.csv
  private/seams 131 130 "$jobs" > last.csv
  for f in "${names[@]}"; do cmp "$f" "$root/$f"; done
fi
"${PYTHON:-python3}" "$root/Markers.py" "${names[@]}" | tee comparison.txt
echo "PASS $kind"
