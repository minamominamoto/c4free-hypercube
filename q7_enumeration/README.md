# The 304-edge square-free graphs of the seven-cube

**Gregory Fairweather · Regis University**  
Computer-assisted enumeration for independent review · 28 December 2026

A seven-bit address names each of the 128 vertices of Q₇. Two vertices are joined when they differ in one bit. How many ways can we keep 304 of its 448 edges while leaving at least one edge missing from every square?

**Theorem.** There are **1,422** classes up to permuting the seven bits and independently reversing their values. There are **265,245,120** graphs on the fixed addresses. In every one, **32 vertices have degree four and 96 have degree five**. Even if every address is erased, the 1,422 graphs remain pairwise nonisomorphic.

This gives a computational answer to [Minamo Minamoto, Open Problems 3 and 4, p. 50](https://arxiv.org/pdf/2603.29127v5#page=50). The upper bound in [Zhou et al., Theorem 1.1 and Table 1](https://arxiv.org/pdf/2611.27284v3#page=2) makes 304 optimal. Consequently every graph here is maximal under adding an edge. The search never requires a particular degree sequence, symmetry or square parity. The finite result leaves the asymptotic [Erdős problem 86](https://www.erdosproblems.com/86) open.

## Census

The first column gives the number of retained edges along the least used coordinate. A square is odd if it has one or three retained edges. The last two columns are subsets of the classes column and may overlap.

| Minimum | Classes | Labelled graphs | In Minamoto's sample | All 672 squares odd |
|---:|---:|---:|---:|---:|
| 40 | 282 | 36,227,520 | 42 | 42 |
| 41 | 461 | 97,735,680 | 78 | 0 |
| 42 | 660 | 128,056,320 | 57 | 33 |
| 43 | 19 | 3,225,600 | 3 | 0 |
| **Total** | **1,422** | **265,245,120** | **180** | **75** |

All 180 released representatives match distinct classes here. Six satisfy the odd-square test. Outside that sample lie 1,242 classes accounting for 231,017,920 labelled graphs. The 75 odd classes account for 17,158,400 labelled graphs. Exactly 28 of all the classes have trivial stabilizer. In 60 classes the stabilizer order is prime to three, so a search requiring an order-three symmetry would miss at least those 60.

**Why the two zeros are forced.** For any two coordinates, their 32 parallel squares partition the edges in those two directions. If every square is odd, the sum of the two direction counts is even. All seven counts therefore have the same parity. Their sum is 304, forcing every count to be even. The minimum lies between 40 and 43, leaving just 40 and 42.

[The parity reader](Audit/check_maps.py) also checks a second description. On each edge in direction d, put the parity of the address bits below d. Each square has odd sum in this fixed pattern. A graph has all squares odd precisely when its difference from the pattern is the sum modulo two of a vertex label at each end of every edge. Indeed the difference then has zero sum on squares. Its path sum from the origin is well-defined because swapping adjacent distinct bit flips crosses a square and cancelling repeated flips removes a backtrack. These operations reduce every path to sorted distinct flips. The converse follows by summing the labels around a square.

## Why the count is exhaustive

1. **Place a mark.** Let t and s be the smallest two direction counts, with repetition. Since a Q₆ contains at most 132 retained edges, t ≥ 304 − 2·132 = 40. Averaging gives t ≤ 43. Choose distinct ordered directions i, j with counts t, s, keeping every eligible tie. Both sides perpendicular to i must have at least 130 edges. Mark a side H perpendicular to j with at least 131 edges, or 130 when s = 44.
2. **Close the exception.** A side H always exists by averaging. Only t = 43 could leave no suitable i. Then at least four directions would each have 43 edges and a 132-edge side, with the opposite side containing 129. The [four-face check](Q7/Corner/README.md) excludes this. Its 5,886 compatible frames leave just 44 undecided edges apiece. With four such directions even 304 is impossible. The sharp maximum is 303 without a lower bound on the other directions and 301 when each of them has at least 43 edges.
3. **Construct the marked graphs.** Fix H, then attach the two i-sides along its opposite five-dimensional faces. Only 32 potential crossing edges remain. Exclude choices conflicting with fixed edges. Two surviving choices conflict exactly when their endpoints form an edge in both opposite layers. Enumerating independent sets of the required size therefore enumerates every completion. The [lower-dimensional count](Q7/lower/PROOF.md) checks the input catalogues, starting with all 4,096 edge subsets of Q₃.
4. **Count again from the list.** An unlabelled representative G with m(G) marks contributes 645,120·m(G)/|Stab(G)| marked labelled graphs, because the cube group has order 2⁷·7!. The construction and the list both give **1,050,094,080**, with equality separately in all 27 categories. Every omitted orbit would contribute a positive amount. The list is valid and pairwise distinct, so equality rules out omissions.

The [full proof](Q7/PROOF.md) specifies all thresholds, identifications and multiplicities. The [recount log](Recount.txt) records the fresh regeneration, corner controls and verification runs.

## Rebuilding without the answer list

The [constructive pass](Audit/Construct.cpp) uses the same six-face data, frame index and coordinate routines as the marked count. It assembles actual graphs in H's own coordinates and checks direction counts directly. It produced **5,917** distinct anchored completions from **202** contributing anchors. [Reconciliation](Audit/reconcile.py) writes the 1,422 classes and their maps before opening either comparison list. It verifies marked weights separately for all 1,844 nonzero combinations of a class and a category.

A separate [map reader](Audit/check_maps.py) compares the image of every edge with the claimed target, across 5,917 completions, 1,422 earlier representatives and 180 sample representatives. All **7,519** transformations pass. This is a check of the arithmetic and the implementation. Shared frame routines remain a dependency, and an independent external reconstruction would be valuable.

## Recovering the cube after forgetting the coordinates

This additional certificate addresses a possible ambiguity between isomorphisms of graphs and symmetries of the surrounding cube. It works for embeddings that take edges to edges and are injective on vertices. Missing edges may be sent to cube edges.

Suppose four distinct neighbors of u start three-edge paths to v, where u and v are distinct and nonadjacent. Their images are at Hamming distance one or three. At distance three, every such path is shortest and has only three possible first steps. Injectivity excludes the fourth. Thus uv must be a cube edge in every embedding. Add all such forced pairs simultaneously and repeat to stability.

In the resulting graph, identify opposite edges of every square and take the transitive closure. Each resulting edge class must be parallel to one coordinate. [The graph-only check](Audit/verify.py) finds, in **each** representative, exactly seven classes with more than 32 edges each whose union is connected and spans all 128 vertices. The connected union uses at most seven coordinates, and 128 distinct images require at least seven. Hence these classes use distinct coordinates. Fixing their names and one origin fixes every address by following paths. Every embedding lies on a seven-face and is unique up to cube symmetry.

As a second distinction test, [the histogram](Audit/rows.csv) of the 128 diagonal entries of the eighth power of the adjacency matrix, reduced modulo 11, differs for every pair of classes. It counts length-eight walks that return to their starting point. The [three-path test](Q7/Spectrum/README.md) supplies a different invariant. The [three-path test](Q7/Spectrum/README.md) supplies a different invariant. Neither fingerprinting nor recovery alone would show the list is complete.

## Reading the data

* [classes.csv](Audit/maps/classes.csv) gives one edge word per class, the two smallest direction counts, stabilizer order, orbit size and odd-square flag. IDs start at 1.
* Read the 112 hexadecimal digits as 448 bits, most significant first. Visit axes 0 through 6, with axis 0 the least significant address bit. Within each axis visit lower endpoints in increasing order with that bit clear. A set bit keeps the corresponding edge.
* [manifest.csv](Audit/maps/manifest.csv) maps the one-based data rows of [completions.csv](Audit/completions.csv) to class IDs. [census.csv](Audit/maps/census.csv) uses one-based rows of [the earlier census](Q7/census.csv). [reference.csv](Audit/maps/reference.csv) uses the original zero-based [sample indices](Audit/reference.csv).
* Every map sends the origin to `flip`. For each set bit d of an input vertex, XOR the output with the unit bit indexed by digit d of `axes`. Keep all seven digits, including any leading zero. The map goes from the source row to the generated class.
* [rows.csv](Audit/rows.csv) records direction sizes, stabilizers, marks, recovery rounds and walk histograms in **earlier census order**. Use the census map to join it to the generated classes.

## Reproduction

Use a writable copy, Bash, Python 3.10 or newer with assertions enabled, a C++17 compiler with GCC or Clang built-ins and threads, and shasum or sha256sum. No additional Python packages are needed. Start in the directory containing this file.

**Quick check.** Verify the distribution and then the 7,519 explicit maps and the two tests for odd squares.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B Audit/check_maps.py
```

**Replay the saved results.** Run `bash Audit/rerun.sh read` to reconstruct the classes from the saved completions and check the graph invariants and marked totals. This step alone cannot certify that no completion was missed.

**Rebuild the count and the list.** Run the following command from the same directory.

```sh
JOBS=4 bash reproduce.sh
```

Choose 1 to 8 threads. This source edition regenerates the seven large intermediate tables locally and checks their digests against [faces.sha256](Q7/faces.sha256). The script counts the smaller cubes and the seven-cube, checks both copies of the 132-edge seeds, then builds the completions from the regenerated tables. It stops on a failed check. The [individual modes](Q7/README.md) can also be run separately.

**Additional checks.** Run `bash Q7/Corner/replay.sh` for the separate C++20 corner check, `bash Q7/Spectrum/replay.sh` for walk statistics, and `bash CornerPlus/check.sh` for the incidence and witness checks with Lean 4.33.1 and leanchecker.

[Coverage.lean](CornerPlus/Coverage.lean) checks the marking dichotomy and the positive-remainder argument under explicit hypotheses. [Sharp.lean](CornerPlus/Sharp.lean) checks a witness. [Faces.lean](Q7/Faces.lean) concerns separate incidence implications. **The exhaustive search is a computer-assisted proof using C++ and Python. It has no end-to-end Lean certificate.**

## Provenance and scope

Minamoto posed the enumeration and degree questions and released the comparison sample. The 180 rows are transcribed in the [earlier public data](https://github.com/dcb4hjc2ww-hue/measurement-and-recovery/tree/7e707c662dcff536f570fcaf4272a6a20fe75f61/combinatorics/q7-square-free-orbits/one-move) from [Minamoto's repository](https://github.com/minamominamoto/c4free-hypercube/tree/b94577fd5e06e62e1c6895b7e4d2b0abeaea411b). The [upstream license](Audit/UPSTREAM-LICENSE.txt) is included. Prior extremal bounds are credited above.

Gregory Fairweather directed the project and proposed using changes of viewpoint, folding and repeated measurements to expose missing distinctions. The precise operations here are coordinate symmetries, marked faces and graph recovery. His earlier research files already contained the proposed census and the marked recount. The present work regenerates that count, builds explicit completions before comparison, reconciles both reference lists and checks recovery from adjacency alone. AI tools assisted implementation and review. The evidence is the argument and reproducible computations. No claim of first publication, independent peer verification or institutional endorsement is made.
