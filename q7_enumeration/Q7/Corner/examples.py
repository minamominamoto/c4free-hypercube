"""Read each claimed extremizer without using the search code."""
from pathlib import Path
from itertools import combinations
import sys

def require(ok):
    if not ok:
        raise ValueError("example failed")

def inspect(block, name, total):
    require(block[0] == f"{name} maximum {total}")
    left, right = block[1].split(" directions ")
    sides = dict(tuple(map(int,pair.split("="))) for pair in left.split())
    require(len(sides)==4 and all(0<=k<7 and s in (0,1) for k,s in sides.items()))
    g = bytes.fromhex(block[2])
    require(len(g)==128 and max(g)<128)
    edges=set()
    for v,w in combinations(range(128),2):
        d=v^w
        if d.bit_count()!=1:
            continue
        require(g[v]&d == g[w]&d)
        if g[v]&d:
            edges.add((v,w))
    require(len(edges)==total)
    # Every square has two opposite vertices sharing two recorded neighbours.
    nbr=[set() for _ in g]
    for v,w in edges:
        nbr[v].add(w)
        nbr[w].add(v)
    require(all(len(a&b)<2 for a,b in combinations(nbr,2)))
    counts=[sum(v^w==1<<j for v,w in edges) for j in range(7)]
    require(counts==list(map(int,right.split())))
    for j,s in sides.items():
        require(counts[j]==43)
        require(sum((v>>j)&1==s and (w>>j)&1==s for v,w in edges)==132)
    if name=="minimum-43":
        require(min(counts)>=43)
    print("Verified",name,total,"edges, four 132-edge faces, no square")

def main():
    lines=Path(sys.argv[1] if len(sys.argv)>1 else 'output.txt').read_text().splitlines()
    for name,total in [('unrestricted-rest',303),('minimum-43',301)]:
        j=lines.index(f"{name} maximum {total}")
        inspect(lines[j:j+3],name,total)
        bad=lines[j:j+3]
        bad[2]=f'{int(bad[2][:2],16)^1:02x}'+bad[2][2:]
        try:
            inspect(bad,name,total)
        except ValueError:
            continue
        raise RuntimeError('altered graph accepted')
    print('Both one-bit errors rejected')

if __name__=='__main__':
    main()
