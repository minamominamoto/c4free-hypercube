# Why seven dimensions matter

**Gregory Fairweather · Regis University · computational research for review**

The questions fit inside one another. [Zhou and coauthors](https://arxiv.org/pdf/2611.27284v3#page=2) determined the maximum size in dimensions seven and eight. [Minamoto, Questions 3 and 4](https://arxiv.org/pdf/2603.29127v5#page=50) asks for the number of symmetry classes of seven-dimensional optimizers and whether their degrees are forced. The earlier [public note](https://github.com/dcb4hjc2ww-hue/measurement-and-recovery/tree/main/combinatorics/q7-square-free-orbits) already refuted completeness of a sample. The full calculation here proposes exact answers for independent replication.

## What changes with scale

Write p for the fraction of edges kept in a square-free subgraph of an n-cube, n at least seven. Pick a seven-dimensional face uniformly. Its expected number of retained edges is **448p**.

Every edge lies in exactly C(n−1,6) such faces. Every face has 448 edges. Counting incidences gives the same sampling weight to every edge of the large cube, proving the formula. Thus the seven-dimensional maximum alone gives p ≤ 304/448 = 19/28. Even if one rules out every 304-edge face, the resulting bound 303/448 is still far above one half. At the conjectured limiting density one half, a face averages **224 edges**. This is an average and imposes no equality on individual faces.

## A testable next question

A seven-face records how its edges meet six-faces. Two adjacent seven-faces that overlap in one six-face must specify the same edges there. For each of the 14 sides of a seven-cube, record the isomorphism type under six-cube symmetries, its edge count, and how often it occurs alongside other side types. Check which distributions actually extend to the eight-cube. Repeat for near-optimal faces and add constraints only when all allowed cases are covered.

A successful bound must control the average over all faces at once. A classification at the maximum alone misses most of that range. The next methodological test is to recover the known maximum 682 in dimension eight using fewer local measurements, before attempting a new bound. Whether such a simplification works is open here.

## A consequence for every dimension from eight onward

**Claim.** In any square-free subgraph of an n-dimensional binary cube with n ≥ 8, at most 9/16 of all seven-dimensional faces retain 303 or more edges. The ambient graph may be arbitrary subject to the square restriction. Count missing vertices as isolated. This consequence of known edge bounds requires no proposed classification or computer search here. Its sharpness and priority are undetermined.

**Proof.** In an eight-cube call a seven-face heavy when it retains at least 303 edges. The 16 faces form eight opposite pairs. Select two different pairs, normal to coordinates i and j. Sum their four edge counts. An edge in direction i or j contributes once. Every other edge contributes twice. The extra copy is precisely the contribution from the four six-cubes obtained by fixing both coordinates.

By the [bounds of 682 and 132 for dimensions eight and six](https://arxiv.org/pdf/2611.27284v3#page=2), this sum is at most

    682 + 4 × 132 = 1,210.

Four heavy faces would contribute at least 4 × 303 = 1,212. Thus at most one opposite pair can contain two heavy faces. The remaining seven pairs have at most one each, giving at most nine in total.

In dimension n, write N for the number of eight-faces, F for all seven-faces and H for the heavy ones. Each seven-face lies in exactly t = n − 7 eight-faces, one for each additional free coordinate. Counting incidences gives tF = 16N and tH ≤ 9N. Hence 16H ≤ 9F. ∎

**Scope.** This controls how often the very densest faces can appear. The simple arithmetic estimate from this restriction and the seven-cube maximum is (302 + 2 × 9/16)/448, much weaker than the known asymptotic estimate. It is a local constraint for studying overlaps, with no claim to improve the density record.

**Formal check.** Run `lean Faces.lean` with Lean 4.37.1. The file checks the local counting implication from the pairwise incidence identities and bounds, then the global arithmetic implication from the double count. The geometry of faces and the prior extremal results are inputs to this formalization. They are explained above. The full census is a separate computational proof.
