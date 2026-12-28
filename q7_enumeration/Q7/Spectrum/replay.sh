#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build=$(mktemp -d "${TMPDIR:-/tmp}/cube-returns.XXXXXXXX")
"${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra -pedantic Walks.cpp -o "$build/walks"
"$build/walks" ../census.csv > "$build/reference.txt"
"${PYTHON:-python3}" -B Check.py ../census.csv "$build/reference.txt" | tee "$build/result.txt"
diff -u output.txt "$build/result.txt"
echo 'Both calculations agree at every vertex through length 20.'
"${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra -pedantic ThreePaths.cpp -o "$build/paths"
"$build/paths" > "$build/paths.txt"
"${PYTHON:-python3}" -B Routes.py "$build/paths.txt" | tee "$build/routes.txt"
diff -u routes.txt "$build/routes.txt"
echo 'All 1555 three-path counts agree between implementations.'
"${PYTHON:-python3}" -B Limits.py
