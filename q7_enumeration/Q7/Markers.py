"""Count distinguished choices directly on the proposed orbit list, independent of Seams.cpp."""
from collections import Counter
from pathlib import Path
import csv, sys
if not __debug__: raise RuntimeError('Do not disable assertions')
src=Path(__file__).resolve().parent/'census.csv'
def measures(file):
    total, cases, marked, rows, extras = (Counter() for _ in range(5))
    for row in csv.DictReader(open(file)):
        h=row['canonical']
        assert len(h)==112
        edges=[int(h[16*k:16*k+16],16) for k in range(7)]
        d=[v.bit_count() for v in edges]
        assert sum(d)==304
        degree=[0]*128
        for k,V in enumerate(edges):
            for m,z in enumerate(format(V,'064b')):
                if z=='1':
                    x=m+(m>>k<<k)
                    degree[x]+=1
                    degree[x+(1<<k)]+=1
        assert Counter(degree)=={4:32,5:96}
        mass,r=divmod(645120,int(row['stabilizer']))
        assert r==0 and mass>0
        t,s=sorted(d)[:2]
        total[t]+=mass
        f=[[0,0] for i in range(7)]
        for k,X in enumerate(edges):
            for a,c in enumerate(format(X,'064b')):
                if c=='1':
                    for i in range(7):
                        if i!=k: f[i][a>>(i-(k<i))&1]+=1
        assert all(sum(e)+z==304 and max(e)<=132 for e,z in zip(f,d))
        flag=set()
        for i,x in enumerate(d):
            if x!=t:continue
            a=max(f[i])
            if t==43 and a==132:continue
            for j,y in enumerate(d):
                if i==j or y!=s:continue
                for H in f[j]:
                    if H<(130 if s==44 else 131):continue
                    key=(t,a,s,H)
                    marked[key]+=mass
                    flag.add((t,a))
        for k in flag:cases[k]+=1
        rows[t]+=1
        if not flag:extras[(t,s,tuple(sorted([tuple(sorted(e)) for e,x in zip(f,d) if x==s])))] +=1
    return total,cases,marked,rows,extras
if __name__=='__main__':
    total,cases,marked,rows,exceptions=measures(src)
    print('orbits',sorted(rows.items()),'labelled',sum(total.values()),'families',sorted(cases.items()))
    print('missing marks',exceptions)
    if len(sys.argv)==1:
        for key,n in sorted(marked.items()): print(*key,n)
    assert not exceptions and sum(rows.values())==1422 and sum(total.values())==265245120
    seen=set()
    for arg in sys.argv[1:]:
        d={}
        for r in csv.DictReader(open(arg)):
            k=tuple(int(r[x]) for x in ('first','primary_large','second','anchor'))
            assert k not in d
            d[k]=int(r['marked_labelled'])
            assert d[k]==marked[k], (k,d[k],marked[k])
        families={k[:2] for k in d}
        assert d and all(k in d for k in marked if k[:2] in families )
        assert not seen.intersection(d)
        seen.update(d)
        print(arg, 'OK', sorted(families),len(d),'cells',sum(d.values()),'marked labelled')
    if len(sys.argv)==6:
        expected={(t,a,s,H) for t,a in [(40,132),(41,132),(42,131),(42,132),(43,131)]
                  for s in range(t,(304-t)//6+1)
                  for H in range(130 if s==44 else 131,133)}
        assert seen==expected and set(marked)<=seen
        print('Degree check passed for all 1422 orbits. Every orbit has a mark.')
        assert set(cases)=={(40,132),(41,132),(42,131),(42,132),(43,131)}
        print('All',len(seen),'cells match.',sum(marked.values()),'ordered marked graphs.')
        print('Overlap at 42:',cases[42,131]+cases[42,132]-rows[42])
