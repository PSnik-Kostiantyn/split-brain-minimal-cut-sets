import itertools
from dataclasses import dataclass, field

import numpy as np

from core import TYPES


@dataclass
class Infra:
    n: int
    mask: list
    edges: list
    units: list
    edge_groups: list
    node_groups: list
    q: np.ndarray = field(default=None)

    def copy(self):
        return Infra(self.n, list(self.mask), list(self.edges), list(self.units),
                     [list(x) for x in self.edge_groups], [list(x) for x in self.node_groups],
                     None if self.q is None else self.q.copy())

    def unit(self, kind, key):
        return self.units.index((kind, key))

    def add_unit(self, kind, key, q):
        self.units.append((kind, key))
        self.q = np.append(self.q, q)
        return len(self.units) - 1


Q_DEFAULT = {"edge": 0.01, "channel": 0.02, "server": 0.02, "power": 0.03}


def from_cluster(c, q=Q_DEFAULT):
    g = c.g
    nodes = list(g.nodes)
    idx = {v: i for i, v in enumerate(nodes)}
    tbit = {t: 1 << k for k, t in enumerate(TYPES)}
    units = []
    uid = {}

    def u(kind, key):
        if (kind, key) not in uid:
            uid[(kind, key)] = len(units)
            units.append((kind, key))
        return uid[(kind, key)]

    edges, eg = [], []
    for a, b in g.edges:
        da, db = g.nodes[a]["dc"], g.nodes[b]["dc"]
        groups = [(u("edge", (a, b)),)]
        if da != db:
            groups.append((u("channel", tuple(sorted((da, db)))),))
        edges.append((idx[a], idx[b]))
        eg.append(groups)
    ng = []
    for v in nodes:
        s = g.nodes[v]["srv"]
        ng.append([(u("server", s),), (u("power", c.feeds[s]),)])
    qa = np.array([q[k] for k, _ in units])
    return Infra(len(nodes), [tbit.get(g.nodes[v]["t"], 0) for v in nodes], edges, units, eg, ng, qa)


def split(inf, failed):
    dead_n = [any(all(j in failed for j in grp) for grp in gs) for gs in inf.node_groups]
    parent = list(range(inf.n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), gs in zip(inf.edges, inf.edge_groups):
        if dead_n[a] or dead_n[b]:
            continue
        if any(all(j in failed for j in grp) for grp in gs):
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    full = (1 << len(TYPES)) - 1
    m = {}
    for v in range(inf.n):
        if not dead_n[v]:
            r = find(v)
            m[r] = m.get(r, 0) | inf.mask[v]
    return sum(1 for x in m.values() if x == full) >= 2


def minimal_cut_sets(inf, K=3):
    found = []
    for k in range(1, K + 1):
        for combo in itertools.combinations(range(len(inf.units)), k):
            s = frozenset(combo)
            if any(f <= s for f in found):
                continue
            if split(inf, s):
                found.append(s)
    return found


def risk_mcs(mcs, q):
    return float(sum(np.prod([q[j] for j in s]) for s in mcs))


def monte_carlo(inf, samples, rng):
    hits = 0
    m = len(inf.units)
    for _ in range(samples):
        failed = set(np.nonzero(rng.random(m) < inf.q)[0].tolist())
        if failed and split(inf, failed):
            hits += 1
    return hits / samples


def dup_channel(inf, pair):
    inf = inf.copy()
    c1 = inf.unit("channel", pair)
    c2 = inf.add_unit("channel2", pair, inf.q[c1])
    for gs in inf.edge_groups:
        for k, grp in enumerate(gs):
            if grp == (c1,):
                gs[k] = (c1, c2)
    return inf


def dual_feed(inf, server, other_feed_q=Q_DEFAULT["power"]):
    inf = inf.copy()
    f2 = inf.add_unit("power2", server, other_feed_q)
    s = inf.unit("server", server)
    for gs in inf.node_groups:
        if (s,) in gs:
            for k, grp in enumerate(gs):
                if len(grp) == 1 and inf.units[grp[0]][0] == "power":
                    gs[k] = (grp[0], f2)
    return inf


def actions(inf):
    out = []
    for kind, key in list(inf.units):
        if kind == "channel":
            out.append((f"дубль каналу {key}", 3, lambda x, k=key: dup_channel(x, k), kind, key))
        if kind == "server":
            out.append((f"друге живлення {key}", 1, lambda x, k=key: dual_feed(x, k), kind, key))
    return out
