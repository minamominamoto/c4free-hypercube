"""One integer from three walks with shared endpoints. Python 3.10+, no dependencies."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys, csv
if not __debug__: raise RuntimeError('Enable assertions')
HERE = Path(__file__).resolve().parent

def codes(n):
    if n==7:
        with open(HERE.parent/'census.csv',newline='') as f:
            return [r['canonical'] for r in csv.DictReader(f)]
    return (HERE/f'q{n}.txt').read_text().splitlines()

def graph(n,code):
    N=1<<n
    m=N*n//2
    assert len(code)==m//4 and set(code)<=set('0123456789abcdef')
    a=[[] for _ in range(N)]
    # Read each edge block, most significant edge first.
    bits=int(code,16)
    for i in range(n):
        b=1<<i
        for j in range(N//2):
            x=(j%b)+2*b*(j//b)
            if (bits>>(m-1-i*N//2-j))&1:
                a[x].append(x+b)
                a[x+b].append(x)
    assert sum(map(len,a))==2*{5:56,6:132,7:304}[n]
    assert all(len(set(s)&set(t))<2 for s,t in combinations(a,2))
    return a

def counts(n,code):
    a=graph(n,code)
    N=len(a)
    # Each source is one digit in base 2^32. At most n^n walks reach a digit.
    assert n**n<2**32
    rows=[1<<(32*x) for x in range(N)]
    for _ in range(n):
        rows=[sum(rows[x] for x in s) for s in a]
        hist=Counter()
        for row in rows:
            hist.update(memoryview(row.to_bytes(4*N,sys.byteorder)).cast('I'))
        assert sum(hist.values())==N*N
        yield (tuple(sorted(hist.items())),sum(v**3*f for v,f in hist.items()))

def closed_profiles(a):
    # For 32 vertices, 32 steps suffice for the recurrence at each root.
    assert len(a)==32 and max(map(len,a))<=5
    b=(5**32).bit_length()
    rows=[1<<(b*x) for x in range(32)]
    vec=[]
    for _ in range(32):
        rows=[sum(rows[x] for x in s) for s in a]
        vec.append([(v>>(b*x))% (1<<b) for x,v in enumerate(rows)])
    return sorted(zip(*vec))

def audit(ref=None):
    values=[]
    for n,size in ((5,11),(6,122),(7,1422)):
        words=codes(n)
        assert len(set(words))==len(words)==size
        data=[list(counts(n,s)) for s in words]
        h=[len({v[k][0] for v in data}) for k in range(n)]
        t=[len({v[k][1] for v in data}) for k in range(n)]
        print(f'Q{n}, {size} graphs. Ordered endpoint histograms for lengths 1 to {n}:',*h)
        print(f'Q{n}, distinct cubic sums:',*t)
        assert h[-1]==t[-1]==size and max(h[:-1])<size
        assert t=={5:[1,1,10,9,11],6:[1,3,53,118,121,122],7:[1,1,318,973,1375,1420,1422]}[n]
        v=[row[-1][1] for row in data]
        values.extend(f"{n} {i} {z}" for i,z in enumerate(v,1))
        print(f'Q{n}, smallest and largest final sums:', min(v),max(v))
        if n==5:
            p=[closed_profiles(graph(n,w)) for w in words[8:11]]
            assert p[0]==p[1]==p[2]
            once=[dict(x[2][0])[1]//2 for x in data[8:11]]
            assert once==[48,30,24]
            print('Q5 rows 9, 10, 11 match at every rooted return length by Cayley-Hamilton.')
            print('Unordered pairs with exactly one three-step walk:',*once)
        if n==7:
            g=defaultdict(list)
            for i,x in enumerate(data,1):g[x[-2][0]].append(i)
            print('Q7 histogram ties at six steps:',[z for z in g.values() if len(z)>1])
    if ref: assert Path(ref).read_text().splitlines()==values
    print('PASS. One length per dimension. No assertion of coverage or extrapolation.')
if __name__=='__main__': audit(*sys.argv[1:])
