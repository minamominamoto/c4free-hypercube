# A four-face obstruction in the seven-cube

**Gregory Fairweather · Regis University · 27 December 2026**  
Computer-assisted proof for independent review

## Two sharp bounds

A direction of Q₇ is one of the seven coordinate bits. A side perpendicular to it fixes that bit to zero or one, leaving a six-cube. Count only internal edges in each side. For a subgraph with no complete square, suppose **four distinct directions each contain exactly 43 edges, and each has a side with 132 edges**. Then the following maxima are attained.

| Further restrictions on the three remaining directions | Maximum total edges |
|---|---:|
| None | **303** |
| At least 43 in each | **301** |

In the second case every direction has exactly 43 edges. The lower examples have direction counts (43,41,43,43,43,47,43) and (43,43,43,43,43,43,43). They are written explicitly in [output.txt](output.txt).

**Consequence for the proposed census.** Every 304-edge square-free seven-cube has at most three directions of size 43 with a 132-edge side. If its smallest direction has size 43 then at least four directions have that size, since 3 × 43 + 4 × 44 = 305. Each pair of opposite sides on such an axis totals 261 edges. Each side has at most 132. At least one direction must therefore split as **131 + 130**. This rules out the exception in the marked-face counting argument without assuming the proposed census.

[Minamo Minamoto, Open Problems 3 and 4, p. 50](https://arxiv.org/pdf/2603.29127v5#page=50) asks for the number of symmetry classes and whether the observed degree sequence is necessary. This package checks one obstruction in a proposed answer. The full classification needs the separate marked count and orbit checks. [Zhou et al., Table 1 and Theorem 1.1](https://arxiv.org/pdf/2611.27284v3#page=2) gives the relevant extremal context, including the six-cube bound 132. The unconditional seven-cube maximum is 304.

## Exhaustive argument

1. **Generate six-cubes without input graphs.** For Q₄ choose incident edges independently at each even vertex, rejecting configurations as soon as two opposite even corners close a square. Keep all cases of size at least 20. For a graph with e edges in dimension n a smallest direction has t ≤ floor(e/n) crossings. Its two sides have at least e − floor(e/n) edges together. For Q₅ with 54, 55 or 56 edges this sum is at least 44, so the larger Q₄ side has at least 22 and the smaller at least 20. For Q₆ with 132 edges the sum is at least 110, giving side sizes 55+55, 56+54, 56+55 or 56+56. These ranges use the known bounds 24 and 56. For two fixed sides the crossing vertices must form an independent set in the graph of edges common to both sides. This condition accounts for precisely the new squares. A matching of size k forces at least k omissions.

2. **Remove symmetry without losing any choices.** Fix the larger side up to translations and coordinate permutations. Try every labelled smaller side, either directly or by taking all relative placements of each representative. To normalize, place a minimum-degree vertex at the origin, order axes by direction total, incidence at the origin and adjacent degree, and try all ties and roots. The least byte array is invariant, and any equality exhibits an isomorphism. This gives 39,747, 546 and 11 five-cube classes at the three sizes and 122 six-cube classes at size 132.

3. **Glue four sides.** Take the first 132-edge side to be bit 6 zero and fix its representative. Choose three of the other six axes and all eight choices of their fixed bits. For each further side enumerate all labelings of the 122 graphs and retain those agreeing on their common five-cube with the first. A stored extension contains the opposite part and all links to the common face. Enforce agreement on each remaining overlap. The result is 5,886 frames. Equivalent frames may recur, which does not affect a maximum.

4. **Solve the remaining corner.** The only uncovered edges touch the opposite three-cube. There are 12 internal edges and 32 outward edges, or spokes. In each of the four selected directions i choose exactly 43 minus its already fixed count out of eight spokes. A pair of spokes at one vertex is forbidden when the two far sides of their square are present. For two parallel selected spokes, remove an internal edge from consideration if its opposite edge is present. Every remaining possible square is internal. These cases exhaust squares by the number of their directions among the four selected axes.

5. **Maximize over the internal choices.** Precompute for each of the 4,096 allowed internal-edge sets the largest square-free subset meeting the required direction minima. For each direction the deficit ranges from zero to four, with larger deficits infeasible. An eligible mask wins outright. Otherwise take the best result from deleting one of its edges. This exhausts its proper subsets by induction. When spokes are added, the allowed set only shrinks. Its best value therefore gives a safe pruning bound. The exhaustive maxima are 303 and 301.

## Independent check and controls

[Main.cpp](Main.cpp) with [Rebuild.hpp](Rebuild.hpp) implements the proof above. It reads no graph files. [Alternate.cpp](Alternate.cpp) starts with the earlier project’s 122 six-cubes in [seeds.bin](seeds.bin), each encoded in 64 bytes. It aligns five-cube overlaps by a separate coordinate search. It then represents the 44 unknown edges directly, tests all 672 squares and branches on individual edges subject to interval constraints on totals. The two implementations share the mathematical hypotheses. They do not share a frame generator or a corner optimizer.

| Threshold | Feasible frames without further restrictions | Threshold with minimum 43 | Feasible frames |
|---:|---:|---:|---:|
| 304 | 0 | 302 | 0 |
| 303 | 6 | 301 | 5 |

These are counts of frames admitting a completion, not counts of graphs or symmetry classes. [examples.py](examples.py) checks the two attaining graphs by counting common neighbors and the four face sizes, and rejects a changed bit in each. In the output, i=s means bit i is fixed to s. Byte x of a graph has bit j set exactly when x is joined to x XOR 2ʲ, with vertices and directions indexed from zero.

## Replay

Run from this folder with a C++20 compiler and Python 3.10 or newer.

    shasum -a 256 -c SHA256SUMS
    bash replay.sh

For just the two witnesses run `python3 -B examples.py`. Assertions are mandatory. This is a finite computational proof. Independent external replication and a priority check remain outstanding. No complete Lean verification of this enumeration is claimed.

Gregory Fairweather directed the investigation into folding, partial views and joint recovery. The decisive test here requires the overlaps and missing corner to agree simultaneously. AI assistance contributed to the proof design, implementations, tests and exposition. The second checker adapts the project’s earlier Seams and CornerAudit programs. No institutional endorsement is implied.
