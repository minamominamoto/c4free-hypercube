# Three walks with the same endpoints

**Gregory Fairweather · Regis University · 27 December 2026**  
Finite computational result submitted here for reproducibility and review

Among these optimal square-free cube graphs, one integer identifies every graph within each dimension. The observation grew out of Gregory Fairweather’s proposal to compare local echoes and vary where a probe finishes. The implementations and mathematical write-up were developed with AI assistance. The affiliation is for identification. External replication and priority review remain open.

## Statement and argument

Let A be a graph’s adjacency matrix. For each ordered pair of vertices x,y count the walks of length k from x to y. Cube that count and add over all pairs.

    T_k(G) = sum over x,y of ((A^k)[x,y])^3.

This counts ordered triples of walks with common start and common finish. Repetition, overlap and x = y are allowed. For k at least two it counts homomorphisms from a graph consisting of three length-k paths joined at their endpoints. Relabeling vertices permutes the summands. Unequal totals therefore certify nonisomorphism even if arbitrary vertex permutations are allowed.

**Finite result.** For each supplied list in dimensions n = 5, 6, 7, the numbers T_n are pairwise distinct. At each shorter positive length k, even the full histogram of entries of A^k has a tie. This minimality concerns one length and this particular histogram. Combining several lengths is a different test.

| Dimension | Edges | Graphs | Distinct T_k in order from k = 1 to n |
|---|---:|---:|---|
| 5 | 56 | 11 | 1, 1, 10, 9, 11 |
| 6 | 132 | 122 | 1, 3, 53, 118, 121, 122 |
| 7 | 304 | 1,422 | 1, 1, 318, 973, 1,375, 1,420, 1,422 |

The finite calculation proves a property of these lists. In particular it gives 1,422 different abstract graphs in dimension seven without a completeness assumption. The assertion that the lists exhaust all cube orbits uses a separate enumeration argument. If exhaustive, they show that any two optimal graphs in the same dimension on these lists are abstractly isomorphic exactly when they are equivalent under a cube symmetry. This need not extend a specified isomorphism to the cube.

## Why three walks and why two endpoints?

With two walks the total is the trace of A^(2k), since A is symmetric. Graphs with identical spectra therefore tie at every length. In dimension seven there are 1,402 spectra, including 20 pairs of graphs with identical spectra. Keeping the per-vertex counts of eight-step returns already distinguishes all 1,422 graphs, even after reducing each count modulo 11 and retaining multiplicities. Every smaller modulus from 2 to 10 has a tie. At six steps even the combined return histories through that length tie on rows 1 and 2.

In dimension five, graphs 9, 10 and 11 agree on the multiset of per-vertex return histories at **every length**. Their histories through 32 steps agree, so their traces through 32 agree. Newton’s identities give the same characteristic polynomial. By Cayley–Hamilton, the same recurrence continues each matched history forever. Yet 48, 30 and 24 unordered pairs, respectively, have exactly one three-step walk between them. Allowing the two endpoints to differ recovers information that returns alone lose.

## Where the rule fails

At 55 edges in dimension five, two examples have the same abstract graph and occupy different cube orbits. The file Limits.py gives the vertex permutation and tests all 3,840 cube symmetries. At 54 edges two graphs with different degree sequences both have T_5 = 21,619,670. These are explicit limits on generalizing beyond the optimal lists. No all-dimension claim follows.

## Replay

From the Q7 directory run `bash Spectrum/replay.sh` with Python 3.10 or later, Bash and a C++17 compiler supporting the Clang or GCC parity built-in. Keep assertions enabled. No network or extra packages are needed. The raw inputs are q5.txt, q6.txt and the canonical column in ../census.csv. Each line stores n blocks of 2^(n−1) bits in hexadecimal, most significant first. For direction d in increasing order starting at zero, visit vertices x in increasing order with bit d clear. A set bit selects the edge to x with bit d flipped. Data rows start at one.

* Routes.py validates sizes, edges and absence of squares, then counts walks by propagation using separate 32-bit digits. The bound n^n < 2^32 prevents carries. ThreePaths.cpp splits walks into two halves and takes dot products. Both compare all 1,555 final totals. Maximum degree is at most five, so the sum is bounded by 2^14 × 5^21 < 2^63.
* Check.py and Walks.cpp compare all return counts through 20 steps on 1,422 graphs. For graphs still tied on traces, Check.py continues through 128 steps with larger integer digits. Odd traces vanish by bipartiteness. Newton’s identities certify the spectral comparison exactly.
* The reference outputs are routes.txt and output.txt. Limits.py also checks both counterexamples. These are deterministic computational checks, with independent algorithms on shared inputs. They have not been formally verified in Lean.

## Context

[Minamoto’s Questions 3 and 4](https://arxiv.org/pdf/2603.29127v5#page=50) concern the seven-cube classification. [Zhou and coauthors](https://arxiv.org/pdf/2611.27284v3#page=2) give the extremal context. Related methods include [rooted walk counts](https://arxiv.org/abs/2409.03690) and [homomorphism counts](https://arxiv.org/abs/2601.18602). The proposed contribution here is the finite separation and its tested limits. Matrix powers and the counting methods are established tools.
