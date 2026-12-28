"""Quotient the constructive stream first. Only then open the census and Minamoto sample."""
import csv, sys
from collections import Counter
from pathlib import Path
from itertools import combinations
from verify import graph, walks, profile, base, V, group, bits, indices, stabilizer

if not __debug__:
    raise RuntimeError('Run with assertions enabled')


def table(p):
    with p.open() as f:
        yield from csv.DictReader(f)


def save(p, headers, rows):
    with p.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(headers.split())
        w.writerows(rows)


def colors(g, r=None):
    raw=[(w.bit_count(),r[v] if r else 0) for v,w in enumerate(g)]
    for _ in range(1 if r else 2):
        raw=[(raw[x], tuple(sorted(raw[u] for u in indices(w)))) for x,w in enumerate(g)]
    return raw


def isos(a,ca,b,cb):
    # Images are from a to b. The starting vertex and ordered basis determine a cube map.
    n=len(a)
    assert n==len(b) and sum(u.bit_count() for u in a)==sum(u.bit_count() for u in b)
    def visit(img,unassigned):
        k=len(img)
        if k==n:
            if all(b[img[x]] >> img[y] & 1 for x in range(n) for y in indices(a[x]) if x<y):
                yield img
            return
        for bit in indices(unassigned):
            q=1<<bit
            up=[z^q for z in img]
            if all(ca[k+x]==cb[u] and ((a[x]>>(k+x))^(b[img[x]]>>u))&1==0
                   for x,u in enumerate(up)):
                yield from visit(img+up, unassigned^q)
    for v in range(n):
        if ca[0]==cb[v]:
            yield from visit([v],n-1)


def relation(g,c,G,C):
    image=next(isos(g,c,G,C),None)
    assert image is not None, 'No valid cube map in the candidate bucket'
    perm=[(image[j]^image[0]).bit_length()-1 for j in bits]
    assert sorted(perm)==list(range(7))
    assert image==[image[0]^sum(1<<perm[k] for k in indices(x)) for x in V]
    return image[0], ''.join(map(str,perm))


def odd(g):
    for a,b in combinations(bits,2):
        for u in V:
            if u&(a|b): continue
            if sum(g[x]>>y & 1 for x,y in ((u,u+a),(u,u+b),(u+a,u+a+b),(u+b,u+a+b)))%2==0:
                return False
    return True


def verify_mark(g, row, cache):
    t,a,s,h,i,st=map(int,(row[k] for k in ['first','primary_large','second','anchor','axis','anchor_stabilizer']))
    assert 0<=i<6
    def count(b):
        return sum(g[x]>>(x+b)&1 for x in V if not x&b)
    sizes=[count(b) for b in bits]
    assert sum(sizes)==304 and sorted(sizes)[:2]==[t,s] and sizes[i]==t and sizes[6]==s
    sides=[sum(1 for x in V for y in indices(g[x]) if x<y and (x>>i&1)==(y>>i&1)==v)
           for v in range(2)]
    assert min(sides)>=130 and max(sides)==a and a<=132
    H=tuple(w&((1<<64)-1) for w in g[:64])
    assert sum(w.bit_count() for w in H)==2*h and (130 if s==44 else 131)<=h<=132
    if H not in cache:
        C=colors(H)
        cache[H]=sum(1 for _ in isos(H,C,H,C))
    assert st==cache[H] and 46080%st==0
    return (t,a,s,h),group//st


def main(src,out):
    out.mkdir(exist_ok=False)
    classes, observed, exp, anchors, stream, rows = {}, Counter(), Counter(), {}, [], []
    seen=set()
    for idx,row in enumerate(table(src),1):
        word=row['word']
        assert (row['axis'],word) not in seen
        seen.add((row['axis'],word))
        g=graph(word)
        d,r=walks(g)
        c=colors(g,r)
        cat,w=verify_mark(g,row,anchors)
        key=tuple(sorted(r))
        # Fingerprints can only reject a match. Every positive match needs a 304-edge bijection.
        if key not in classes:
            k=len(classes)+1
            st=stabilizer(g,d,r)
            assert st and group%st==0
            t,s,marks,_=profile(g)
            for label,m in marks.items():
                exp[k,label]=m*(group//st)
            classes[key]=(k,g,c,st)
            rows.append((k,word,t,s,st,group//st,int(odd(g))))
        k,G,C,st=classes[key]
        observed[k,cat]+=w
        stream.append((idx,k,*relation(g,c,G,C)))
    assert observed==exp and seen
    save(out/'classes.csv','id word t s stabilizer labelled odd',rows)
    save(out/'manifest.csv','completion id flip axes',stream)
    print('Constructed before opening either target list:',len(stream),'completions from',len(anchors),'contributing anchors,',len(rows),'classes.',flush=True)
    print('Labelled:',sum(r[5] for r in rows),'marked:',sum(observed.values()),'nonempty class-category checks:',len(exp))
    print('All squares odd:',sum(r[-1] for r in rows),'trivial stabilizer:',sum(r[4]==1 for r in rows),'order prime to 3:',sum(r[4]%3!=0 for r in rows))
    print('Split by two smallest direction counts:',sorted(Counter(r[2:4] for r in rows).items()))
    for path,name,field in [(base/'Q7/census.csv','census','canonical'),(base/'Audit/reference.csv','reference','edges')]:
        matched,links=set(),[]
        for nr,row in enumerate(table(path),1):
            g=graph(row[field])
            d,r=walks(g)
            k,G,C,st=classes[tuple(sorted(r))]
            assert k not in matched
            matched.add(k)
            if name=='census':
                assert st==int(row['stabilizer']) and int(row['type'])==rows[k-1][2]
                source=nr
            else:
                assert group//st==int(row['reported_orbit_size'])
                source=int(row['index'])
                assert source==nr-1
            links.append((source,k,*relation(g,colors(g,r),G,C)))
        save(out/(name+'.csv'),'source id flip axes',links)
        if name=='census':
            assert len(matched)==len(rows)
        else:
            assert len(matched)==180
        pick=[rows[k-1] for k in matched]
        print(name, 'mapped',len(matched),'labelled',sum(r[5] for r in pick),'odd',sum(r[-1] for r in pick),'order prime to 3',sum(r[4]%3!=0 for r in pick))
    print('PASS all explicit maps, stabilizers and class-by-class marked masses')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
