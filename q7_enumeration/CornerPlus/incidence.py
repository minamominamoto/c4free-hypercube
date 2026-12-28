"""Separate, direct side-count check. Positions in Q7.txt are one-based."""
from pathlib import Path
from collections import Counter
words=Path(__file__).with_name('Q7.txt').read_text().split()
assert len(set(words))==len(words)==1422
profiles=Counter()
degree_profiles=Counter()
minima=Counter()
examples={}
for row,s in enumerate(words,1):
    assert len(s)==112
    bits=iter(f'{int(s,16):0448b}')
    counts=[0]*7
    sides=[[0,0] for _ in counts]
    degrees=[0]*128
    for i in range(7):
        for x in range(128):
            if x&(1<<i) or next(bits)=='0':
                continue
            counts[i]+=1
            degrees[x]+=1
            degrees[x^(1<<i)]+=1
            for j in range(7):
                if j!=i:
                    sides[j][x>>j&1]+=1
    assert sum(counts)==304 and all(sum(v)+c==304 and max(v)<=132 for c,v in zip(counts,sides))
    n=sum(c==43 and max(v)==132 for c,v in zip(counts,sides))
    examples.setdefault(n,(row,counts,sides))
    profiles[n]+=1
    minima[min(counts)]+=1
    degree_profiles[tuple(sorted(Counter(degrees).items()))]+=1
print('Count of directions with 43 edges and one 132-edge side, by class',sorted(profiles.items()))
print('Example attaining the largest count (row, counts, sides)',examples[max(profiles)])
print('Minimum direction size',sorted(minima.items()))
print('Degree distributions',degree_profiles)
assert max(profiles)<=3
assert minima=={40:282,41:461,42:660,43:19}
assert degree_profiles=={((4,32),(5,96)):1422}
