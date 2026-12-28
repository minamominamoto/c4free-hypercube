"""Search for moves at one vertex using only the links fixed outside it."""
import sys,csv,itertools
from collections import Counter
if not __debug__: raise RuntimeError("Enable Python assertions")
H=Counter();P=Counter();summary=Counter();counts=Counter()
for line in open(sys.argv[2]):
    i,k,n=map(int,line.split())
    assert (i,k) not in counts
    counts[i,k]=n
axes=[1<<i for i in range(7)]
num=0
for i,row in enumerate(csv.DictReader(open(sys.argv[1])),1):
    adj=[set() for _ in range(128)]
    for j,d in enumerate(axes):
        bases=[x for x in range(128) if not x&d]
        for x,b in zip(bases,format(int(row['canonical'][16*j:16*j+16],16),"064b")):
            if int(b): adj[x].add(d);adj[x^d].add(d)
    pivots=[]
    for x,old in enumerate(adj):
        if len(old)!=4: continue
        new=set(axes)-old
        def conflict(d,e):
            return e in adj[x^d] and d in adj[x^e]
        if any(conflict(d,e) for d,e in itertools.combinations(new,2)): continue
        can=[d for d in old if not any(conflict(d,e) for e in new)]
        assert len(can)<=1
        if not can: continue
        kept=can[0]
        gone=old-{kept}
        assert all(len(adj[x^d])==5 for d in gone)
        assert all(len(adj[x^d])==4 for d in new)
        pivots.append(x)
        b=tuple(sorted(sum(conflict(d,e) for d in gone) for e in new))
        assert b==(3,3,3)
        if i==1 and x==0:
            assert kept==1 and gone=={2,4,8} and new=={16,32,64}
        H[b]+=1
    if i==1: assert 0 in pivots
    assert (i,2) in counts and counts[i,2]==0
    assert (i,3) in counts and counts[i,3]==len(pivots)
    P[counts[i,3]-len(pivots)]+=1
    summary[len(pivots)]+=1
    num+=len(pivots)*(645120//int(row['stabilizer']))
assert len(counts)==2844 and i==1422
assert P=={0:1422} and H=={(3,3,3):11847}
assert num==2047610880 and summary[0]==33
print('Representatives by excess over pivot-only count',sorted(P.items()))
print('Pivot counts',sorted(summary.items()))
print('Individual pivot obstruction types',sorted(H.items()))
print('Unordered labelled pivot pairs',num//2)
