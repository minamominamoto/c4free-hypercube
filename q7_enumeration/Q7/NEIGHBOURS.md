# How close can two extremal graphs be?

**Gregory Fairweather · Regis University**  
Computer-assisted proposition for independent review · 27 December 2026

Fix the labels of the seven-cube. For distinct square-free 304-edge graphs G and H, measure distance by the number of edges in exactly one of them. This is Hamming distance on the 448 edge indicators. We include different labellings from the same symmetry class.

**Result.** The minimum distance is **six**. Every pair at distance six differs at a single vertex. Keep one of its four edges, remove its other three, and insert the three unused directions. There are **1,023,805,440 unordered labelled pairs** at this distance. This statement uses the [computational census](PROOF.md).

[Minamo Minamoto, v5, p. 9](https://arxiv.org/pdf/2603.29127v5#page=9) reports minimum distance six and 636 such pairs in the released set of 19,866 labelled examples. The question here is whether a closer pair exists outside the sample, and what all closest pairs look like. The observation of six in the sample belongs to Minamoto.

## A local test

At a vertex x, consider the seven directions as vertices of a new graph L. Connect i and j when the **two edges away from x** of the corresponding square are both present. This graph depends only on edges that do not touch x.

An assignment of spokes at x preserves square-freeness precisely when its selected directions are independent in L. Indeed, every new square would need two selected spokes and their two opposite edges.

For these extremal graphs, a vertex allows a distance-six change **if and only if L is a complete bipartite graph with three vertices on each side, plus one isolated vertex**. The two groups represent mutually incompatible triples. Keep the isolated direction and exchange the groups.

* Sufficiency is elementary. Each vertex has degree at least four by the census. The only independent sets of size at least four in this L are the isolated direction together with either triple. Exchanging them preserves all other edges and the total.
* Necessity uses the computation below. It is important to check that a closest change cannot spread across several centers.

## Exhaust all changes without assuming a common center

Write H = (G ∖ D) ∪ A, where D is deleted, A is added and |D| = |A| = k. The distance is 2k. For each absent edge f, list the three-edge paths in G that would close a square with f. The paths for a fixed f are edge-disjoint, since different squares through f meet only in f. Each insertion must hit every such path with a deletion.

`Saturate.py` counts the paths for each of the 144 absent edges in each representative. The counts below use each representative once.

| Paths per absent edge | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|
| Cases | 979 | 70,964 | 96,768 | 36,057 |

Thus one deletion never suffices. For k = 2,3, `Moves.cpp` enumerates all possible D by considering an inserted f. Skip f with more than k paths. Choose one edge on each path and fill any remaining deletion slot with an arbitrary present edge. Deduplicate D. For each D list all absent edges whose paths it hits, try every k-subset of those edges, and reject every square formed while adding them. The last test catches squares built by several additions together.

Every admissible change occurs because it contains at least one f. Distinct deletion and insertion sets determine distinct neighbours. The search finds zero neighbours at distance four. At distance six, one explicit witness starts at the first data row of `census.csv`. At vertex 0000000, retain direction 0, delete directions 1, 2, 3 and add 4, 5, 6. The zero-based edge indices removed are 64, 128, 192. The inserted indices are 256, 320, 384.

## Compare against the single-vertex calculation

`Pivots.py` constructs L directly from each representative. Only a degree-four center can have three unused directions. For each possible kept direction it tests that the new four are independent. Every such move is a genuine neighbour. Two different centers cannot produce the same six changed edges, and two legal choices of kept direction at one center would give two graphs at distance two.

The counts of these moves equal the unrestricted distance-six counts **separately for each of the 1,422 representatives**. Inclusion and equal finite cardinality give equality of the two neighbour sets. At each of the 11,847 successful centers across the representatives, all nine possible conflicts between the old triple and the new triple occur. Neither triple contains a conflict and the kept direction has none. This proves necessity of the stated L by exhaustion.

If p(G) counts successful centers, the number of unordered labelled pairs is

    ½ Σ_G (645120 / |Stab(G)|) p(G) = 2,047,610,880 / 2 = 1,023,805,440.

The sum ranges over orbit representatives. Reversing a change counts the same pair a second time. Exactly **33 classes**, representing **11,733,120 labelled graphs**, have no neighbour at distance six. So even the shortest possible moves cannot connect the entire set. This does not classify larger moves or the remaining connected components.

Run `bash replay.sh check` to test these conclusions on the supplied list and `bash replay.sh regenerate` for the coverage argument. Both implementations share the census. Independent replication of the full count remains desirable.
