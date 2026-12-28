# Counting by marked faces

**Gregory Fairweather · Regis University**  
Computational proof for review · 27 December 2026

## Proposition

There are exactly **1,422** orbits of 304-edge square-free spanning subgraphs of Q₇ under Aut(Q₇). Every one has degree multiset 4³² 5⁹⁶. Here square-free means containing no C₄. In a cube every such cycle is a coordinate square.

We use the upper bounds 24, 56, 132 and 304 for Q₄, Q₅, Q₆ and Q₇, respectively, as recorded in [Zhou et al., Table 1 and Theorem 1.1](https://arxiv.org/pdf/2611.27284v3#page=2). The last bound makes each 304-edge example maximal under edge addition. We impose no degree, frustration, or odd-square condition in the upper count.

## 1. Why a weighted count can certify completeness

Let L be the proposed list of representatives and let m(G) count allowed marks on a graph G. The marks are defined in §2. By equivariance they have constant count within each orbit. Each automorphism of Q₇ permutes the axes and optionally reverses each one, so the group order is 2⁷·7! = 645,120. Thus the list accounts for

    W(L) = Σ over G in L of (645120 / |Stab(G)|) · m(G)

labelled graphs with one mark. We can also construct marked labelled graphs directly. If the representatives are valid and inequivalent, the list contributes a subset of this second count. If every graph has at least one mark, even one omitted orbit contributes a strictly positive difference. Equality then proves completeness. It is unnecessary for the number of marks to be the same on different orbits.

`verify.cpp` checks the list for validity, canonical forms, distinctness and stabilizers, using all coordinate permutations and bit flips. `Markers.py` independently reads the edges and totals the marks and vertex degrees. This side of the comparison uses the proposed representatives. The marked construction in §§3–4 does not.

## 2. Which faces to mark

Write t and s for the two smallest direction counts, with multiplicity. The two faces perpendicular to an axis contain at most 264 edges together. The seven counts sum to 304, so

    40 ≤ t ≤ 43,        t ≤ s ≤ floor((304 − t)/6).

Mark an ordered pair of distinct axes (i,j) with counts (t,s). Denote the opposite faces normal to i by A and B. Require both to have at least 130 internal edges. Finally mark one side H normal to j with at least 131 edges, lowering this threshold to 130 if s = 44. Every eligible choice counts, including both sides when both qualify.

As the faces normal to j sum to 304 − s, an eligible H always exists. For t ≤ 42, the faces A and B sum to at least 262 so each automatically reaches 130. At t = 43 the only excluded split is 132 + 129. An unmarked graph would have to use that split in **every** direction of size 43. Section 5 excludes precisely this possibility.

Group marks by (t, max(|A|,|B|), s, |H|). There are 27 candidate categories including an impossible one with (40,132,40,131), where the opposite face of H would need 133 edges.

## 3. Catalogue inputs and identifications

For any target of e edges in Qₙ, splitting at a minimum direction gives a pair of opposite faces with at least e − floor(e/n) internal edges combined. With the two face graphs fixed, the crossing edges are indexed by their base vertices. A selection of crossings completes a square exactly when two selected vertices form an edge common to the face graphs. Hence we enumerate independent sets of the common graph of the required cardinality. A disjoint matching gives a safe upper bound on the cardinality.

This supplies a generation route from Q₄. Enumerate subsets of forward edges, discarding a branch when it closes a square or cannot reach the target. For Q₅ at e ≥ 53 the split sum is at least 43, so the larger side has at least 22 edges and the smaller at least 19. For Q₆ at e ≥ 130 the sum is at least 109, so the larger side has at least 55 edges and the smaller at least 53. Fix the larger face up to symmetry, range over the relative positions of the second, enforce the minimum direction, and deduplicate under cube symmetry.

| Dimension | Edges in descending order | Corresponding numbers of orbits |
|---|---|---|
| 5 | 56, 55, 54, 53 | 11, 546, 39,747, 1,831,607 |
| 6 | 132, 131, 130 | 122, 12,114, 1,311,829 |

Each six-face can be presented as a specified five-face with an opposite five-face and crossing bits attached. `Seams.cpp` uses a canonical frame for the specified face. Try all minimum-degree origins. Order the five coordinates by direction count, incidence at the origin and degree of the corresponding neighbour, enumerating ties. Keep all minimizing incidence strings. This rule commutes with every coordinate change, so all identifications of a face with its standard form are retained. Given any one such identification the others differ exactly by automorphisms of that face. Retain every distinct attached part in the resulting frame, deduplicating identical labelled extensions.

For a six-face H, try all twelve choices of specified side and the preceding frames. The number of encodings attaining the least full string is |Stab(H)|. In fact the minimizing frames form a free transitive set under the stabilizer, since two frames yielding the same complete encoding determine a unique symmetry of H.

## 4. Count the missing edges

Fix H in catalogue coordinates, then choose i among its six internal axes. H meets A and B in **different** five-faces. Attach the two six-faces there using the identifications above. Enumerate both assignments of unequal sizes to the two sides and use one assignment for equal sizes. For a fixed labelled H and i, each completed graph determines its attached parts uniquely. The direction counts check that j has count s and each of the other five axes has count at least s.

Only 32 possible i-edges outside H are left. Index these by the common Q₅ coordinates. Let M denote the indices of i-edges already present inside H. Let P and Q be the indices of j-edges in A and B. Let E be the intersection of the two five-face edge sets outside H. For a choice S of the missing i-edges the exact condition is

    |S| = t − |M|,      S ∩ M ∩ P ∩ Q = ∅,      S independent in E.

Indeed an (i,j)-square closes precisely at a position in all four sets. Any other new square uses two selected i-edges joined by a common edge of E. All remaining squares lie in a checked face. This also explains why two parallel edges alone are insufficient to reject a square.

To count the independent sets, delete a vertex v or take v and delete its closed neighbourhood, reducing the required size by one in the latter branch. For an edgeless remainder use the binomial coefficient. If a matching forces more omissions than the remaining budget, the branch is empty.

For each representative H, multiply the resulting count over its six possible i by

    7 · 2 · (2⁶ · 6!) / |Stab(H)| = 645120 / |Stab(H)|.

These factors choose j, the side of H and its labelling on that side. No extra factor for i is needed. At s = 44 the bound on s forces t = 40 and A, B both have 132 edges. `Ends.cpp` includes the possible 130-edge H in this case.

## 5. The zero-mark obstruction

Suppose t = 43 and no mark is possible. There are at least four axes of size 43, since 3·43 + 4·44 = 305. Choose four, with one 132-edge side on each. Fix one of these sides up to symmetry and attach the three others in all choices of directions and sides, keeping exactly agreeing overlaps. This leaves 5,886 partial frames, possibly repeating equivalent cases. Repetition is harmless for an emptiness test.

Their union determines every edge except those incident to a Q₃ in the opposite corner. There are 12 internal edges and 32 outward edges, eight in each of four directions. Call the latter spokes. In the corner at most nine internal edges are possible, since six squares require at least three omitted edges. The four axes must finish with 43 edges each and the other three must each finish with at least 43.

For each pair of spoke directions i and j let Bᵢⱼ be the corner vertices where the two opposite sides of the corresponding square are already present. At such a vertex both spokes cannot be taken. Thus if rᵢ is the required number of spokes, rᵢ + rⱼ ≤ 16 − |Bᵢⱼ|. This is only a preliminary filter.

| Stage | Surviving cases |
|---|---:|
| Compatible four-face frames | 5,886 |
| Frames passing size bounds | 4,416 |
| Frames passing the pair bounds | 1,176 |
| Frame and internal Q₃ choices passing internal tests | 420,302 |
| Choices with a nonempty spoke list for every single direction | 26,544 |
| Choices admitting a simultaneous selection | **0** |

For each admissible interior, enumerate the eight-bit spoke masks of each required size, removing masks that complete a square using an interior edge and its fixed parallel counterpart. Search the four lists for a simultaneous choice avoiding the forbidden pairs Bᵢⱼ. The zero occurs only at this **joint** step.

As a cross-check, `CornerAudit.cpp` uses the same underlying face index but tests the missing 44 edges directly against all 672 squares of Q₇. The remaining three totals sum to 132, so allocate three excess edges over the baseline of 43 in all ten ways. Branch with exact direction counts and reject completed squares. This check also finds zero completions among 5,886 frames. For positive controls it recovers a completion in 304 of 304 cases obtained by hiding the corner in 19 valid graphs in 16 positions each. These controls are separate from the negative test.

Hence every possible graph has at least one mark.

## 6. Results and limits

| t | Split along i | Categories | Classes meeting this split | Marked labelled graphs |
|---:|---:|---:|---:|---:|
| 40 | 132 + 132 | 11 | 282 | 191,761,920 |
| 41 | 132 + 131 | 6 | 461 | 220,631,040 |
| 42 | 131 + 131 | 4 | 433 | 301,271,040 |
| 42 | 132 + 130 | 4 | 362 | 307,399,680 |
| 43 | 131 + 130 | 2 | 19 | 29,030,400 |
| | Total | **27** | **1,422 distinct** | **1,050,094,080** |

Exactly 135 classes meet both rows at 42. Their union has size 433 + 362 − 135 = 660. Thus the distinct counts by t are 282, 461, 660 and 19. The two methods agree in each category. By §1 this proves completeness subject to the catalogue generation and computational checks. Summing orbit sizes without marks gives 265,245,120. The degree inspection gives 32 fours and 96 fives in every row, consistent with 32·4 + 96·5 = 608 = 2·304.

As local controls, `Test.cpp` compares the completion condition on all 4,096 subgraphs of Q₃, checks 9,437,184 independent-set queries against direct enumeration and checks 3,840 coordinate changes. Among the 2,902 legal Q₃ graphs, 527 have both designated parallel final edges. These checks test the implementation. The completeness argument still requires the exhaustive input tables and the full seven-dimensional counts.

The [smaller-cube verification](lower/PROOF.md) now checks coverage of the common input tables by a second count, beginning at Q₃. The [nearest-pair calculation](NEIGHBOURS.md) also verifies that every missing edge of each listed graph creates at least two squares. Given completeness, this implies saturation at 304 directly. The separate seven-cube corner checks share their partial-frame generator. This is one computational proof package, still awaiting external replication. See the [README](README.md) for instructions and credit.
