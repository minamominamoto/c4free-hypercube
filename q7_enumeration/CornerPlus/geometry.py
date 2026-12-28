"""Check the geometry of the hidden corner, independently of catalogue inputs."""
from collections import Counter
from itertools import combinations
V=range(128)
B=[1<<j for j in range(7)]
E=[(x,x^i) for x in V for i in B if not x&i]
assert len(E)==448
Q=[(x,x^i,x^j,x^i^j) for i,j in combinations(B,2) for x in V if not x&(i|j)]
assert len(Q)==672
checks=0
for selected in combinations(B,4):
    mask=sum(selected)
    for side in V:
        if side&~mask: continue
        corner={x for x in V if (x & mask)==side}
        assert len(corner)==8
        edges=Counter()
        for x,y in E:
            n=(x in corner)+(y in corner)
            exposed=any((x^side)&(y^side)&i for i in selected)
            assert exposed==(n==0)
            edges[n]+=1
        assert edges=={0:404,1:32,2:12}
        squares=Counter(sum(x in corner for x in sq) for sq in Q)
        assert squares=={0:570,1:48,2:48,4:6}
        checks+=1
assert checks==560
print('All 560 corners match. Hidden vertices 8. Edge counts by hidden endpoint count',sorted(edges.items()))
print('Squares by number of hidden vertices',sorted(squares.items()))
