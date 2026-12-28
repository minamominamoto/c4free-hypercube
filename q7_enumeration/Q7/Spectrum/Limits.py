"""Two small limits on identifying a square-free graph from walks."""
from itertools import combinations, permutations
from collections import Counter
if not __debug__: raise RuntimeError('Enable assertions')
def graph(w,m):
    a=[set() for x in range(32)]
    bits=iter(f'{int(w,16):080b}')
    for bit in (1,2,4,8,16):
        for x in range(32):
            if x&bit==0 and next(bits)=='1':a[x].add(x+bit); a[x+bit].add(x)
    assert sum(map(len,a))==2*m and all(len(s&t)<2 for s,t in combinations(a,2))
    return a
def mapped(a,b,p):
    return all({p[y] for y in s}==b[p[x]] for x,s in enumerate(a))
def cube_maps():
    for order in permutations((1,2,4,8,16)):
        base=[sum(d for j,d in enumerate(order) if x>>j&1) for x in range(32)]
        for z in range(32):
            yield tuple(v^z for v in base)
def cubic(a):
    total=0
    for x in range(32):
        v=[int(x==y) for y in range(32)]
        for _ in range(5):v=[sum(v[y] for y in s) for s in a]
        total+=sum(y**3 for y in v)
    return total
a,b=(graph(code,55) for code in ('bbdded7b7bed69963d7e','bddbe77e7ee769963dbd'))
p=(0,2,1,6,19,18,3,7,11,10,9,14,27,31,13,15,16,20,5,4,17,22,21,23,24,26,8,12,25,30,29,28)
assert sorted(p)==list(range(32)) and mapped(a,b,p)
for i,q in enumerate(cube_maps(),1):assert not mapped(a,b,q)
assert i==3840 and cubic(a)==cubic(b)==24434842
print('Q5 with 55 edges. Abstractly isomorphic, distinct under all 3840 cube symmetries.')
a,b=(graph(code,54) for code in ('966eeddbdba76fdb3dd6','9b6deddb5bed6dd33f3e'))
assert [Counter(map(len,g)) for g in (a,b)]==[{2:2,3:16,4:14},{2:1,3:18,4:13}]
assert cubic(a)==cubic(b)==21619670
print('Q5 with 54 edges. Different degrees, equal triple-walk sum 21619670.')
