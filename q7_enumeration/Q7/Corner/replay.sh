#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
build=$(mktemp -d "${TMPDIR:-/tmp}/cube-corner.XXXXXXXX")
flags=(-std=c++20 -O3 -Wall -Wextra -pedantic)
"${CXX:-c++}" "${flags[@]}" Main.cpp -o "$build/main"
"${CXX:-c++}" "${flags[@]}" Alternate.cpp -o "$build/alternate"
"$build/main" > "$build/result"
"$build/alternate" >> "$build/result"
python3 -B examples.py "$build/result" >> "$build/result"
diff -u output.txt "$build/result"
cat "$build/result"
