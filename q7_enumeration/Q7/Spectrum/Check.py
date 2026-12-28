"""Exact rooted-return and cospectral audit. No numeric packages or approximations."""
import sys, csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from contextlib import nullcontext

if not __debug__:
    raise RuntimeError('Assertions must be enabled')
V = range(128)
EDGES = [(x, x ^ (1<<i)) for i in range(7) for x in V if not (x>>i)&1]

def decode(text):
    assert len(text)==112 and set(text)<=set('0123456789abcdef')
    bits = f'{int(text,16):0448b}'
    assert bits.count('1')==304
    a = [[] for _ in V]
    for (x,y),b in zip(EDGES,bits,strict=True):
        if b=='1':
            a[x].append(y)
            a[y].append(x)
    assert Counter(map(len,a))=={4:32,5:96}
    # Opposite vertices of a square would share two neighbors.
    seen=set()
    for n in a:
        for pair in combinations(sorted(n),2):
            assert pair not in seen
            seen.add(pair)
    return a

def even_returns(a, n):
    """All sources at once. A row is an integer whose base-B digits never carry."""
    stride=(5**n).bit_length()
    mask=(1<<stride)-1
    assert mask>=5**n and n%2==0
    shift=[i*stride for i in V]
    rows=[1<<s for s in shift]
    for k in range(1,n+1):
        rows=[sum(rows[j] for j in neighbors) for neighbors in a]
        if k%2==0:
            yield tuple((x>>s)&mask for x,s in zip(rows,shift))

def buckets(values):
    groups=defaultdict(list)
    for i,v in enumerate(values,1):
        groups[v].append(i)
    return list(groups.values())

def audit(catalogue, reference=None):
    with open(catalogue, newline='') as f:
        labels=[r['canonical'] for r in csv.DictReader(f)]
    assert len(set(labels))==len(labels)==1422
    traces, short, roots=[],[],[]
    profiles=[set() for _ in range(4)]
    with (open(reference) if reference else nullcontext()) as ref:
        for n,label in enumerate(labels,1):
            walks=list(even_returns(decode(label),20))
            if ref:
                for k,w in enumerate(walks,1):
                    assert w==tuple(map(int,next(ref).split())),(n,k*2)
            for p,v in zip(profiles,walks[:4]):
                p.add(tuple(sorted(v)))
            short.append(tuple(sorted(zip(*walks[:3]))))
            traces.append(tuple(map(sum,walks)))
            roots.append(walks[3])
        if ref: assert ref.read().strip()==''
    print('Verified 1422 square-free graphs. Each has 304 edges, 32 fours and 96 fives.')
    counts=list(map(len,profiles))
    assert counts==[1,16,1215,1422]
    print('Distinct single-length return histograms at 2, 4, 6, 8 steps:', *counts)
    assert short[0]==short[1]
    print('Joint rooted profiles through 6 steps:',len(set(short)), 'including a tie at rows 1 and 2.')
    mods=[len({tuple(sorted(w%q for w in row)) for row in roots}) for q in range(2,12)]
    assert mods==[29,297,1008,1147,753,1415,1153,1034,1153,1422]
    print('Distinct 8-step return histograms modulo 2 through 11:',*mods)
    moments=[]
    for d in [1,2,3]:
        groups=buckets(sum(w**d for w in row) for row in roots)
        moments.append(len(groups))
        if d==2: assert [g for g in groups if len(g)>1]==[[64,92]]
    assert moments[-1]==1422
    print('Distinct sums of first, second and third powers of 8-step returns:',*moments)
    print('The single second-moment tie is between rows 64 and 92.')
    t=[len({v[:k] for v in traces}) for k in range(1,11)]
    assert t==[1,1,77,353,1142,1360,1390,1396,1400,1402]
    print('Cumulative trace signatures through lengths 2,4,...,20:',*t)
    groups=buckets(traces)
    assert Counter(map(len,groups))=={1:1382,2:20}
    pairs=[g for g in groups if len(g)==2]
    for i,j in pairs:
        def full(r):
            tr=tuple(map(sum,even_returns(decode(labels[r-1]),128)))
            assert tr[:10]==traces[r-1]
            return tr
        assert full(i)==full(j), (i,j)
        assert Counter(roots[i-1])!=Counter(roots[j-1])
    print('Exact adjacency spectra via traces through 128: 1402, with 20 doubletons.')
    print('Cospectral pairs (1-based data rows):',' '.join(f'{i}/{j}' for i,j in pairs))
    assert [281,282] in pairs
    p,q=map(Counter,roots[280:282])
    print('Unmatched 8-step counts at rows 281 and 282:',sorted((p-q).items()),sorted((q-p).items()))
    assert p-q=={5494:24,8681:24} and q-p=={5476:24,8699:24}
    print('PASS. Distinctness is unconditional on coverage. Exhaustiveness requires a separate proof.')

if __name__=='__main__':
    audit(*sys.argv[1:]) if len(sys.argv)>1 else audit(Path(__file__).resolve().parents[1]/'census.csv')
