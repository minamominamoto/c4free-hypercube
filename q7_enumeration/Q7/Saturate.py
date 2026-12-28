"""Count completed squares under each single-edge addition in the proposed Q7 catalogue."""
import csv,sys
from collections import Counter
from itertools import combinations
if not __debug__: raise RuntimeError("Enable Python assertions")
V=range(128)
bits=[1<<i for i in range(7)]
edges={(x,i) for x in V for i in bits if not x&i}
squares=[{(x,i),(x,j),(x|j,i),(x|i,j)}
         for x in V for i,j in combinations(bits,2) if not x&(i|j)]
assert len(squares)==672 and len(edges)==448
hist,minimum=Counter(),Counter()
count=0
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        h=row["canonical"]
        assert len(h)==112
        chosen={e for e,b in zip(sorted(edges,key=lambda e:e[::-1]),format(int(h,16),"0448b")) if b=="1"}
        assert len(chosen)==304
        missing=edges-chosen
        blocked=Counter()
        for q in squares:
            absent=q-chosen
            assert absent
            if len(absent)==1: blocked.update(absent)
        assert set(blocked)==missing
        minimum[min(blocked.values())]+=1
        hist.update(blocked.values())
        count+=1
assert count==1422 and sum(hist.values())==144*count
assert hist=={2:979,3:70964,4:96768,5:36057}
print("Q7 single-edge additions",sum(hist.values()),"unblocked",hist[0])
print("Squares formed per addition (one graph per orbit)",sorted(hist.items()))
print("Minimum per orbit",sorted(minimum.items()))
