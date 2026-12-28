"""Test the two tie factors by counting every square-free Q3 in two ways."""
from collections import Counter
from itertools import combinations, permutations, product
if not __debug__:
    raise RuntimeError("Enable Python assertions")
def subsets(s):
    for k in range(len(s)+1):
        for a in combinations(s,k):
            yield frozenset(a)
def edges(d):
    return [(x,x^i) for x in range(1<<d) for i in (1<<j for j in range(d)) if not x&i]
def free(g):
    # A bipartite subgraph contains a square iff two vertices have two common neighbours.
    ng=[set() for _ in range(8)]
    for u,v in g:
        ng[u].add(v)
        ng[v].add(u)
    return all(len(a & b)<2 for a,b in combinations(ng,2))
def sizes(g,d):
    return [sum(u^v==i for u,v in g) for i in (1<<j for j in range(d))]
def sym(g):
    for p,t in product(permutations((1,2)), range(4)):
        f=[t ^ (p[0] if x&1 else 0) ^ (p[1] if x&2 else 0) for x in range(4)]
        yield frozenset(tuple(sorted((f[u],f[v]))) for u,v in g)
direct,joined=Counter(),Counter()
ties=Counter()
legal=0
for g in subsets(edges(3)):
    if not free(g): continue
    legal+=1
    h=sizes(g,3)
    t=min(h)
    for i,k in enumerate(h):
        if k!=t: continue
        b=sum(not ((u|v)&(1<<i)) for u,v in g)
        a=len(g)-t-b
        if b>a: a,b=b,a
        direct[len(g),t,a,b]+=1+(a==b)
        ties[h.count(t)>1,a==b]+=1
assert len(ties)==4 and legal==2902
faces=[a for a in subsets(edges(2)) if free(a)]
for b in faces:
    if tuple(sorted(b))!=min(tuple(sorted(m)) for m in sym(b)): continue
    s=sum(m==b for m in sym(b))
    assert 48%s==0
    for a in faces:
        if len(a)<len(b):continue
        for x in subsets(range(4)):
            t=len(x)
            if any(p+q<t for p,q in zip(sizes(a,2),sizes(b,2))):continue
            if any(u in x and v in x for u,v in a&b):continue
            joined[len(a)+len(b)+t,t,len(a),len(b)]+=48//s
assert direct==joined
print("Q3 direct / weighted join",legal,"graphs",len(direct),"cells",sum(direct.values()),"marks. Both tie types checked.")
