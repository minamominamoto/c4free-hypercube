# How many square-free seven-cubes are there?

**Gregory Fairweather · Regis University · 27 December 2026**  
Computer-assisted result prepared for independent review

Choose 304 of the 448 edges of the seven-dimensional cube. Keep no complete square. Consider two choices equivalent if permuting coordinates or flipping individual bits carries one to the other.

The count is **1,422 symmetry classes**, comprising **265,245,120 labelled graphs**. In every class, precisely **32 vertices have degree four and 96 have degree five**. This answers the two finite enumeration questions in [Minamo Minamoto, Open Problems 3 and 4, p. 50](https://arxiv.org/pdf/2603.29127v5#page=50), subject to verification of the exhaustive computation. Minamoto reports 180 classes among 19,866 released graphs, leaving **1,242 classes outside that catalogue**. The graph extremum of 304 is prior work. No general asymptotic result is claimed.

The idea is to count the same objects twice. One route counts ways to mark each graph on a proposed list. The other joins three overlapping faces without consulting that list, counting the possible last edges. Once every possible graph has at least one mark, an omitted class must raise the second total. Both methods give **1,050,094,080 marked labelled graphs**, agreeing separately in 27 categories. The [proof](PROOF.md) explains why one exceptional kind of graph needs a separate check.

[How this fits Erdős problem 86](SCOPE.md) gives a two-line incidence calculation and a short bound in all dimensions from eight onward. At most 9/16 of seven-faces have at least 303 edges. [Faces.lean](Faces.lean) checks the counting implications using the stated geometric identities and prior edge bounds.

## What can be checked separately

* **Are these graphs genuinely different?** [One walk count](Spectrum/README.md) distinguishes all 1,422, even under arbitrary vertex relabeling. Two implementations agree. This lower bound on the number of classes survives any subsequent discovery of an omitted graph.
* **Could a graph escape the marking rule?** The [four-face calculation](Corner/README.md) gives a second way to exclude the exceptional case. Its six-cube input is byte-identical to the 132-edge list checked in the main count.
* **Is the list complete?** The proof needs both the marking argument and the full recount. The walk count alone cannot establish coverage. The asymptotic density in Erdős problem 86 is a further question.

## The nearest pairs

Minamoto found pairs differing in six edges in the released sample. Across the proposed full set, every closest pair changes **one vertex**. Keep one of the four incident edges and exchange the other three for the three unused directions. The [local test and exhaustive search](NEIGHBOURS.md) find **1,023,805,440 unordered labelled pairs** at distance six and none closer. Exactly 33 symmetry classes admit no such move. The [smaller-cube check](lower/PROOF.md) explains why the input lists for the count can themselves be checked without trusting their generators.

## Reproduce the result

From this directory use Bash, Python 3.10 or later with assertions enabled, a C++17 compiler with GCC or Clang built-ins and threads, and shasum or sha256sum. The checks need no network or additional Python packages. Each run creates a new `replay.XXXXXXXX` directory.

| Command | What it establishes |
|---|---|
| `bash replay.sh check` | Checks representatives, stabilizers, degrees, nearest moves and the arithmetic against saved results. A fresh count is needed for coverage. |
| `JOBS=4 bash replay.sh regenerate` | Generates the seven input tables, checks their digests, recounts all 50 smaller-cube and 27 seven-cube categories, and runs both exceptional-case solvers. |
| `JOBS=4 bash ../reproduce.sh` | Runs regeneration and the separate construction on the same fresh tables. |

Use 1 to 8 threads. Set `CXX` or `PYTHON` to an executable path as needed. The optional mode `count` expects precomputed tables in `private/`. Use `regenerate` for this source edition. Check the distribution with `shasum -a 256 -c SHA256SUMS` or `sha256sum -c SHA256SUMS`.

## What to review first

1. Read [the marking argument and exceptional case](PROOF.md). The key question is whether every omitted class would change the total.
2. Inspect `Seams.cpp`, especially `run`, the handling of equal layer sizes, and the size of the stabilizer of the chosen face. `Ends.cpp` treats the two end cases. `CornerAudit.cpp` verifies the difficult corner directly using the square constraints.
3. Check [the lower-dimensional argument](lower/PROOF.md). The direct counts in each dimension use only smaller cubes. The two original seven-cube corner checks share a partial-frame generator. An additional [four-face proof](Corner/README.md) constructs the frames separately and checks a stronger bound.
4. `verify.cpp` with `orbits.cpp` checks the representatives under all 645,120 cube symmetries. `Markers.py` counts their marks and checks degrees. `Test.cpp` checks the completion rule on smaller inputs. `replay-report.txt` records the clean run.

## Additional checks

Run `bash Spectrum/replay.sh` to check both walk statistics and their explicit counterexamples. Run `bash Corner/replay.sh` for the separate exceptional-case analysis, which also needs a C++20 compiler. Both checks use the same underlying graph data as the main enumeration.

## Data and scope

In `census.csv` the 112 hexadecimal characters in `canonical` encode seven blocks of 64 bits, most significant bit first. In direction d from 0 to 6, visit vertices in increasing integer order with bit d zero. A set bit retains that forward edge. `stabilizer` is the size of the subgroup fixing the graph. The legacy columns `parent` and `type` play no role in the count. The generated `private/` subdirectory holds seven mathematical input tables, one byte of incident-direction flags per vertex, 32 bytes per five-cube and 64 per six-cube.

The five result CSVs are keyed by the first direction count, the size of its larger face, the second count and the size of the marked face. Only the last column counts labelled graphs with marks. Intermediate work counters are diagnostics.

## Sources and credit

* [Minamo Minamoto, C₄-Free Subgraphs of the Hypercubes Q₆, Q₇, and Q₈, v5](https://arxiv.org/abs/2603.29127v5) and the [released catalogue](https://github.com/minamominamoto/c4free-hypercube) supplied the questions and the comparison set.
* [Zhou, Ma, Yang, Ren, Yang and Li, Theorem 1.1 and Table 1](https://arxiv.org/pdf/2611.27284v3#page=2) supply the extremal context and numerical bounds used here.
* [Fairweather, earlier public witness and lower bound](https://github.com/dcb4hjc2ww-hue/measurement-and-recovery/tree/main/combinatorics/q7-square-free-orbits) establishes a narrower claim. This review package adds an exact count with a coverage check and a classification of nearest pairs.

Gregory Fairweather directed the investigation, including its emphasis on reflections, folding and testing which information survives comparison of partial views. Here those ideas led to comparing overlapping cube faces and checking their missing edges jointly. AI assistance contributed to derivation, implementation, testing and writing. The numerical proof rests on the stated arguments and executable checks. This is a research draft awaiting outside replication. The full enumeration has not been formalized in Lean. No institutional endorsement or claim of priority is implied.
