"""Check the saved cube maps without importing the search or the reconciliation reader."""
import csv
from collections import Counter
from itertools import combinations
from pathlib import Path

if not __debug__:
    raise SystemExit('Enable assertions')
root=Path(__file__).resolve().parents[1]
V=range(128)
D=tuple(2**j for j in range(7))
slots=[(x,x+b) for b in D for x in V if x&b==0]
faces=[((x,x+a),(x,x+b),(x+a,x+a+b),(x+b,x+a+b))
       for a,b in combinations(D,2) for x in V if x&(a|b)==0]
assert len(slots)==448 and len(faces)==672


def load(p):
    with (root/p).open() as f:
        return list(csv.DictReader(f))


def edges(word):
    assert len(word)==112
    mask=int(word,16)
    e={edge for j,edge in enumerate(reversed(slots)) if mask>>j&1}
    assert len(e)==304
    return e


def switched(e):
    # Across a d-edge the base bit is the parity of the coordinates below d.
    # Compare each graph to that fixed odd-square cochain. Propagate on a tree.
    def delta(x,y):
        return int((x,y) in e)^((x&((y-x)-1)).bit_count()%2)
    potential=[0]
    for v in range(1,128):
        u=v&(v-1)
        potential.append(potential[u]^delta(u,v))
    return all(potential[x]^potential[y]==delta(x,y) for x,y in slots)


def mapped(e,r):
    p=list(map(int,r['axes']))
    assert sorted(p)==list(range(7))
    f=int(r['flip'])
    assert f in V
    image=[f]
    for i in p:
        image.extend([x^D[i] for x in image])
    assert set(image)==set(V)
    return {(min(image[x],image[y]),max(image[x],image[y])) for x,y in e}


def main():
    reps=load('Audit/maps/classes.csv')
    target={}
    bins=Counter()
    for j,r in enumerate(reps,1):
        assert j==int(r['id'])
        e=target[j]=edges(r['word'])
        degree=Counter(x for ab in e for x in ab)
        assert Counter(degree.values())=={4:32,5:96}
        freq=Counter(sum(ab in e for ab in sq) for sq in faces)
        assert freq[4]==0
        parity=(freq[1]+freq[3]==672)
        assert parity==switched(e)==bool(int(r['odd']))
        assert int(r['labelled'])*int(r['stabilizer'])==645120
        bins[parity,0]+=1
        bins[parity,1]+=int(r['labelled'])
    print('odd-square classes and labelled weight',bins[True,0],bins[True,1])
    print('other classes and labelled weight',bins[False,0],bins[False,1])
    for src,name,col,offset in [('Audit/completions.csv','manifest','word',1),
                                ('Q7/census.csv','census','canonical',1),
                                ('Audit/reference.csv','reference','edges',0)]:
        images=set()
        links=load('Audit/maps/'+name+'.csv')
        for j,(r,m) in enumerate(zip(load(src),links,strict=True),offset):
            assert j==int(m.get('source',m.get('completion')))
            k=int(m['id'])
            assert mapped(edges(r[col]),m)==target[k]
            if name!='manifest':
                assert k not in images
            if name=='reference':
                assert int(r['index'])==j and r['reported_orbit_size']==reps[k-1]['labelled']
            images.add(k)
        if name!='reference':
            assert images==set(target)
        else:
            assert len(images)==180
        print(name,len(links),'exact maps to',len(images),'distinct target rows')
    print('PASS every image edge set and both parity tests')


if __name__=='__main__':
    main()
