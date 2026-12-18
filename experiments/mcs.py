import itertools

import numpy as np

from core import TYPES


class SplitChecker:
    def __init__(self, g, units):
        self.nodes = list(g.nodes)
        idx = {v: i for i, v in enumerate(self.nodes)}
        self.n = len(self.nodes)
        tbit = {t: 1 << k for k, t in enumerate(TYPES)}
        self.mask = [tbit[g.nodes[v]["t"]] for v in self.nodes]
        self.full = (1 << len(TYPES)) - 1
        self.edges = [(idx[a], idx[b]) for a, b in g.edges]
        eidx = {frozenset((a, b)): k for k, (a, b) in enumerate(g.edges)}
        self.units = units
        self.u_edges = [frozenset(eidx[e] for e in u.edges if e in eidx) for u in units]
        self.u_nodes = [frozenset(idx[v] for v in u.nodes if v in idx) for u in units]

    def split(self, js):
        dead_e, dead_n = set(), set()
        for j in js:
            dead_e |= self.u_edges[j]
            dead_n |= self.u_nodes[j]
        parent = list(range(self.n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for k, (a, b) in enumerate(self.edges):
            if k in dead_e or a in dead_n or b in dead_n:
                continue
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        m = {}
        for v in range(self.n):
            if v in dead_n:
                continue
            r = find(v)
            m[r] = m.get(r, 0) | self.mask[v]
        return sum(1 for x in m.values() if x == self.full) >= 2


def minimal_cut_sets(g, units, K=3):
    ch = SplitChecker(g, units)
    m = len(units)
    found = []
    found_sets = []
    for k in range(1, K + 1):
        for combo in itertools.combinations(range(m), k):
            s = set(combo)
            if any(f <= s for f in found_sets):
                continue
            if ch.split(combo):
                found.append(combo)
                found_sets.append(frozenset(combo))
    return found


def distance(mcs, K=3):
    return min((len(s) for s in mcs), default=K + 1)


def risk(mcs, p):
    if not mcs:
        return 0.0, 0.0
    vals = np.array([np.prod([p[j] for j in s]) for s in mcs])
    return float(min(1.0, vals.sum())), float(vals.max())
