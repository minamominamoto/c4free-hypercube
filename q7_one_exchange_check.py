"""Check the coverage question in Open Problem 3 of arXiv:2603.29127v5.

Run python3 q7_one_exchange_check.py with the released q7_orbit_witnesses.json.
A cube symmetry maps opposite pairs to opposite pairs and permutes all
direction sets in the same way. Thus having an opposite pair with equal
direction sets is constant on an orbit. This test does not count all orbits.

Construction and checks by Gregory Fairweather with AI assistance.
https://github.com/dcb4hjc2ww-hue/measurement-and-recovery/tree/7e707c662dcff536f570fcaf4272a6a20fe75f61/combinatorics/q7-square-free-orbits/one-move
"""
import json
import re
from itertools import combinations
from pathlib import Path

# As in pack56 in q7_orbit_witness_check.py, the first slot is the high bit.
STEPS = [1 << i for i in range(7)]
SLOTS = [(x, x + d) for d in STEPS for x in range(128) if not x & d]


def decode(code):
    if not isinstance(code, str) or not re.fullmatch(r"[0-9a-fA-F]{112}", code):
        raise ValueError("expected 448 bits in hexadecimal")
    bits = format(int(code, 16), "0448b")
    return {edge for edge, bit in zip(SLOTS, bits) if bit == "1"}


def matching_pairs(edges):
    if len(edges) != 304 or not edges.issubset(SLOTS):
        raise ValueError("expected 304 distinct cube edges")
    directions = [set() for _ in range(128)]
    for x, y in edges:
        directions[x].add(x ^ y)
        directions[y].add(x ^ y)
    # A square through x uses two directions, each present again opposite it.
    for x, star in enumerate(directions):
        for a, b in combinations(star, 2):
            if b in directions[x ^ a] and a in directions[x ^ b]:
                raise ValueError(f"square through {x} in directions {a}, {b}")
    return [(x, x ^ 127) for x in range(64)
            if directions[x] == directions[x ^ 127]]


def main():
    path = Path(__file__).with_name("q7_orbit_witnesses.json")
    codes = json.loads(path.read_text(encoding="utf-8"))["canonical"]
    if len(codes) != 180 or len(set(codes)) != 180:
        raise ValueError("expected 180 distinct canonical records")
    for i, code in enumerate(codes):
        if not matching_pairs(decode(code)):
            raise ValueError(f"canonical[{i}] has no matching opposite pair")

    old = decode(codes[123])
    remove = {(124, 125), (125, 127), (117, 125)}
    insert = {(109, 125), (93, 125), (61, 125)}
    if not remove <= old or insert & old or (121, 125) not in old:
        raise ValueError("unexpected edges at vertex 125")
    if matching_pairs(old) != [(10, 117)] or matching_pairs((old - remove) | insert):
        raise ValueError("the exchange did not separate the new graph")
    print("All 180 canonical records have a matching opposite pair.")
    print("After the exchange at 125 in canonical[123]: 304 edges, no C4, no match.")


if __name__ == "__main__":
    main()
