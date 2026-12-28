"""Verify all admissible indices, including zero cells, before comparing positive counts."""
from collections import Counter
if not __debug__: raise RuntimeError("Enable Python assertions")

def read(*names):
    table = {}
    for name in names:
        with open(name) as data:
            for line in data:
                n, e, t, a, b, value = map(int, line.split())
                key = n, e, t, a, b
                assert key not in table and value >= 0, (key, value)
                table[key] = value
    return table

expected = set()
for n, edges, limit in ((5, range(53,57),24), (6,range(130,133),56)):
    for e in edges:
        for t in range(e-2*limit, e//n+1):
            for a in range((e-t+1)//2, limit+1):
                expected.add((n,e,t,a,e-t-a))
observed = read('counted5.txt','counted6.txt')
assert set(observed) == expected, set(observed)^expected
represented = read('represented.txt')
assert represented == {k:v for k,v in observed.items() if v}, 'coverage mismatch'
totals = Counter()
for (n,e,t,a,b), value in observed.items():
    totals[n,e] += value
assert totals == {(5,53):12835346560,(5,54):289390080,(5,55):3512320,
                   (5,56):20320,(6,130):126828076032,(6,131):1238837760,(6,132):14376960}
for (n,e), v in sorted(totals.items()):
    print(f'Q{n} e={e} marks={v} verified')
print(f'PASS lower-dimensional coverage in {len(expected)} cells, {len(represented)} positive')
