# Checking the smaller cubes without assuming the input lists are complete

The seven-cube argument needs every square-free six-cube with 130, 131 or 132 edges, up to cube symmetry. The regenerated tables are candidate lists. We check them from below by listing distinct orbits and from above by counting marked, labelled graphs directly. A second independent implementation by another researcher would still be valuable.

## 1. Mark the least direction

Take a square-free subgraph of Qₙ with e edges. Mark a coordinate used by the minimum number t of edges. Also mark one of the two faces perpendicular to that coordinate with the smaller number of internal edges. In a tie either face may be marked. Let a ≥ b be the two sizes. If U bounds the previous dimension, then

    e − 2U ≤ t ≤ floor(e/n),     a + b = e − t,     a ≤ U.

These are all cells we need. Every graph has a mark. Missing even one orbit loses a positive number of marked labelled graphs.

`Ledger.cpp` reads each list, checks edge consistency and square-freeness, and finds a canonical image. Move a minimum-degree vertex to zero. Order the axes by directional count, whether the edge from that vertex is present, and degree of its neighbour. Try every minimum-degree vertex and every permutation within ties. These rules commute with cube symmetries, so the least image is canonical. The frames attaining it form a coset of the stabilizer. If their number is s, the orbit has 2ⁿ n! / s labelled copies. Distinct canonical images rule out repeats. For each minimum direction the weight is the orbit size, doubled exactly when a = b.

## 2. Count directly from dimension n − 1

Fix the marked coordinate and its selected side B. Call the other face A. Both are labelled on the same Qₙ₋₁. Retain only pairs with sizes a and b for which each other direction has at least t edges in total. A choice of t crossing edges corresponds to t vertices of Qₙ₋₁. It is legal precisely when that set is independent in A ∩ B. Two adjacent selected vertices there would complete a square spanning the faces, and every new square must have that form.

For the chosen coordinate and side, sum this independent-set count over all compatible labelled pairs. Multiply by **2n**. This counts the marks exactly. Ties in direction were intentional and two choices of side in an equal split are distinct marks. There is no tie divisor.

`Count.cpp` can hold the smaller face B fixed up to symmetry and multiply by its orbit size. Transporting B by a symmetry merely permutes the full list of A and the crossing sets. The larger face is always traversed in all its distinct labellings, including in equal splits. The count never consults the candidate list at the dimension being tested.

For independent sets, index each bipartition by the lower d−1 bits of Q_d. Parity determines the remaining bit. Flipping a direction then toggles its index bit, or leaves the index unchanged for the top direction. The recursion omits one active row vertex or includes it and removes all its neighbours. An edgeless remainder contributes a binomial coefficient. A matching of size m forces at least m omissions, so a branch with fewer omissions left is impossible. No optimal matching is required. The per-face subtotal is bounded by 10,300,000 × binom(32,16), below 2⁶⁴. Weighted sums use 128 bits and check the output range.

## 3. Start from the three-cube

Direct enumeration of 4,096 subsets gives 2,902 legal labelled three-cubes. Gluing every ordered pair across a fixed direction with every legal crossing mask gives all four-cubes of interest with no symmetry factor. Only sizes 19 and above are needed because 53 − floor(53/5) − 24 = 19 and the lower bound increases with e. No four-cube above 24 occurs. The counts at 19 through 24 are 8,558,976, 1,553,936, 158,144, 7,552, 192 and 8.

Apply §2 with U = 24 to sizes 53 through 56 of Q₅. At 56 every representative is saturated, so a graph with more edges would contradict saturation of one of its 56-edge subgraphs. Thus U = 56 is justified for Q₆. For 130 through 132 edges in Q₆ the smaller face has at least 130 − floor(130/6) − 56 = 53 edges and the larger at least 55. The same saturation check works at 132.

| Cube | Edges | Orbits | Labelled | Marks by either method |
|---|---:|---:|---:|---:|
| Q₅ | 53 | 1,831,607 | 7,021,399,040 | 12,835,346,560 |
| Q₅ | 54 | 39,747 | 150,437,760 | 289,390,080 |
| Q₅ | 55 | 546 | 1,908,352 | 3,512,320 |
| Q₅ | 56 | 11 | 10,160 | 20,320 |
| Q₆ | 130 | 1,311,829 | 60,176,851,200 | 126,828,076,032 |
| Q₆ | 131 | 12,114 | 543,928,320 | 1,238,837,760 |
| Q₆ | 132 | 122 | 3,375,360 | 14,376,960 |

`Compare.py` checks all 36 five-cube and 14 six-cube cells, including four zero cells. `Tiny.py` independently checks both kinds of ties on Q₃, obtaining 5,682 marks in 23 cells. A direct sum over row subsets also tests the independent-set recursion on 560 small graphs for every target size. See the [main proof](../PROOF.md) for how the resulting tables enter the seven-cube count.
