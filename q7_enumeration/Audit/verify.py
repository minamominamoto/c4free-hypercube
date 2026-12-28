"""Independent reader for a proposed census. No third-party imports. Keep assertions on."""
import csv
from collections import Counter
from pathlib import Path
from math import factorial
from itertools import combinations
import sys

if not __debug__:
    raise SystemExit('Please enable assertions')
base = Path(__file__).resolve().parents[1]
V = range(128)
bits = [1 << d for d in range(7)]
group = len(V)*factorial(7)
host = [sum(1 << (u ^ bit) for bit in bits) for u in V]


def indices(b):
    while b:
        x = b & -b
        yield x.bit_length()-1
        b ^= x


def graph(h):
    # In each direction, visit the 64 possible lower endpoints in natural order.
    assert len(h) == 112
    cells = iter(f'{int(h,16):0448b}')
    g = [0]*128
    for b in bits:
        for u in V:
            if u & b or next(cells) == '0':
                continue
            g[u] |= 1 << (u+b)
            g[u+b] |= 1 << u
    assert next(cells, None) is None
    return g


def second(g):
    two = []
    for u in V:
        s = 0
        for w in indices(g[u]):
            s |= g[w]
        two.append(s & ~(1 << u))
    return two


def walks(g):
    d = [mask.bit_count() for mask in g]
    two = second(g)
    # Every nonreturning two-step walk has a unique endpoint for its start iff no C4.
    for u in V:
        assert sum(d[w]-1 for w in indices(g[u])) == two[u].bit_count()
    # Then A^2 = diag(d) + indicator(distance 2). Square, then take row norms.
    r = []
    for u in V:
        diagonal = d[u]**2 + two[u].bit_count()
        norm = diagonal**2
        for v in V:
            if u == v:
                continue
            a = (two[u] & two[v]).bit_count()
            if two[u] & (1 << v):
                a += d[u]+d[v]
            norm += a*a
        r.append(norm)
    return d, r


def close(g):
    # This part has no access to coordinate labels or target edges.
    sizes = []
    while True:
        h = g.copy()
        two = second(g)
        for x,y in combinations(range(len(g)), 2):
            if g[x] >> y & 1:
                continue
            if (g[x]&two[y]).bit_count() >= 4 or (g[y]&two[x]).bit_count() >= 4:
                h[x] |= 1 << y
                h[y] |= 1 << x
        if h == g:
            return h, sizes
        g = h
        sizes.append(sum(s.bit_count() for s in g)//2)


def decode(h):
    # Opposite edges of every 4-cycle have the same direction. No coordinate input.
    unseen = {(x,y) for x in V for y in indices(h[x]) if x<y}
    colors = [[] for _ in V]
    sizes = []
    while unseen:
        todo = [unseen.pop()]
        # Moving across a square generates all the edges of one color.
        for u,v in todo:
            for w in indices(h[u] & ~(1 << v)):
                for z in indices(h[w] & h[v] & ~(1 << u)):
                    e = min(w,z),max(w,z)
                    if e in unseen:
                        unseen.remove(e)
                        todo.append(e)
        if len(todo)>32:
            bit = 1 << len(sizes)
            sizes.append(len(todo))
            for x,y in todo:
                colors[x].append((y,bit))
                colors[y].append((x,bit))
    assert len(sizes)==7
    address = {0:0}
    queue = [0]
    for x in queue:
        for y,b in colors[x]:
            if y not in address:
                address[y] = address[x]^b
                queue.append(y)
            assert address[y] == address[x]^b
    assert set(address.values())==set(V)
    return [sum(1 << y for y in V if (address[x]^address[y]).bit_count()==1) for x in V]


def stabilizer(g, d, r):
    # Every cube map is fixed by the image of zero and a bijection on bits.
    # Refine vertex colors once. Every automorphism preserves the colors.
    raw = list(zip(d,r))
    colors = [(raw[x],sorted(raw[y] for y in indices(g[x]))) for x in V]
    def count(image, used):
        k = len(image)
        if k == 128:
            # Colors and the crossings above earlier base faces are only filters.
            # Check the entire image, including edges between upper-face vertices.
            return int(all((g[image[u]] >> image[v]) & 1
                           for u in V for v in indices(g[u]) if u<v))
        n = 0
        for b in bits:
            if b & used:
                continue
            upper = [x ^ b for x in image]
            if any(colors[k+j] != colors[x] for j,x in enumerate(upper)):
                continue
            # Every crossing of these two k-vertex subcubes must match, including nonedges.
            if any((g[j] >> (k+j) ^ g[x] >> upper[j]) & 1 for j,x in enumerate(image)):
                continue
            n += count(image+upper,used|b)
        return n
    return sum(count([u],0) for u in V if colors[u]==colors[0])


def profile(g):
    edges = [(u,v) for u in V for v in indices(g[u]) if u<v]
    assert len(edges)==304
    sides = {b: [sum(1 for x,y in edges if (x&b)==(y&b)==a) for a in (0,b)] for b in bits}
    directions = {b: 304-sum(sides[b]) for b in bits}
    assert sum(directions.values())==304 and max(map(max,sides.values()))<=132
    t,s = sorted(directions.values())[:2]
    marks = Counter()
    for i in bits:
        if directions[i]!=t or min(sides[i])<130:
            continue
        for j in bits:
            if i==j or directions[j]!=s:
                continue
            for h in sides[j]:
                if h >= (130 if s==44 else 131):
                    marks[t,max(sides[i]),s,h] += 1
    assert marks
    return t,s,marks,tuple(sorted(directions.values()))


def controls():
    # Two 6-cycles with leaves at opposite points. Indices give an abstract isomorphism.
    layouts = [[0,1,3,7,6,4,2,5], [0,1,5,7,3,2,4,6]]
    for v in layouts:
        assert len(set(v))==8
        assert all((v[x]^v[y]).bit_count()==1 for x,y in
                   [(i,(i+1)%6) for i in range(6)]+[(0,6),(3,7)])
    assert [(v[6]^v[7]).bit_count() for v in layouts]==[3,1]
    # A symmetry exchanging the two minimum directions changes a first-index tie break.
    E = [(0,1),(4,6),(0,4),(2,6)]
    def scores(P):
        deg = Counter(x for edge in P for x in edge)
        return [sorted((min(deg[u],deg[v]),max(deg[u],deg[v]))
                       for u,v in P if u^v==b) for b in (1,2,4)]
    flip = lambda a: (a&4) | ((a&1)<<1) | ((a&2)>>1)
    a,b = scores(E),scores([(flip(x),flip(y)) for x,y in E])
    assert list(map(len,a))==list(map(len,b))==[1,1,2] and sorted(a)==sorted(b)
    assert a[0]!=b[0]


def main():
    controls()
    labels,counts,marks,orders,rounds,types = [Counter() for _ in range(6)]
    distinct = set()
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['row','t','s','stabilizer','labelled','marks','rounds','direction_sizes','return_histogram_mod11'])
    with (base/'Q7/census.csv').open() as f:
        for num,row in enumerate(csv.DictReader(f),1):
            g = graph(row['canonical'])
            d,r = walks(g)
            assert Counter(d)=={4:32,5:96}
            freq = Counter(a%11 for a in r)
            key = tuple(freq[i] for i in range(11))
            assert key not in distinct
            distinct.add(key)
            h,sizes = close(g)
            assert decode(h)==host
            st = stabilizer(g,d,r)
            assert st==int(row['stabilizer']) and group%st==0
            mass = group//st
            t,s,m,directions = profile(g)
            assert t==int(row['type'])
            counts[t]+=1
            labels[t]+=mass
            types[t,s]+=1
            orders[st]+=1
            rounds[len(sizes)]+=1
            for category,amount in m.items():
                marks[category]+=amount*mass
            out.writerow([num,t,s,st,mass,sum(m.values()),len(sizes),
                          ' '.join(map(str,directions)),' '.join(map(str,key))])
    cells = {}
    for file in ['first','check41','balanced','unequal','last']:
        with (base/'Q7'/(file+'.csv')).open() as f:
            for row in csv.DictReader(f):
                k = tuple(int(row[a]) for a in ['first','primary_large','second','anchor'])
                assert k not in cells
                cells[k] = int(row['marked_labelled'])
    assert len(cells)==27 and Counter(cells)==marks
    for name,c in [('counts',counts),('labelled',labels),('pairs',types),('rounds',rounds),('stabilizers',orders)]:
        print(name,sorted(c.items()),file=sys.stderr)
    print('PASS abstract types, labelled graphs, marked graphs:',len(distinct),sum(labels.values()),sum(marks.values()),file=sys.stderr)


if __name__=='__main__':
    main()
