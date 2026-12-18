import itertools
import random
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

TYPES = ("A", "B", "C")


@dataclass
class Cluster:
    g: nx.Graph
    n_dc: int
    servers: list
    feeds: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Unit:
    kind: str
    key: tuple
    edges: frozenset = frozenset()
    nodes: frozenset = frozenset()


def islands(g):
    return sum(
        1 for comp in nx.connected_components(g)
        if {g.nodes[v]["t"] for v in comp} >= set(TYPES)
    )


def generate(rng, n_dc=(2, 3), srv_per_dc=(1, 2), inst_per_srv=(1, 3),
             p_in=0.6, p_out=0.12, deg_in=None, deg_out=None, feeds_per_dc=2):
    nd = rng.randint(*n_dc)
    g = nx.Graph()
    servers, feeds = [], {}
    v = 0
    for dc in range(nd):
        for s in range(rng.randint(*srv_per_dc)):
            servers.append((dc, s))
            feeds[(dc, s)] = (dc, s % feeds_per_dc)
            for _ in range(rng.randint(*inst_per_srv)):
                g.add_node(v, t=rng.choice(TYPES), dc=dc, srv=(dc, s))
                v += 1
    nodes = list(g.nodes)
    n = len(nodes)
    per_dc = {d: sum(1 for x in nodes if g.nodes[x]["dc"] == d) for d in range(nd)}
    for a, b in itertools.combinations(nodes, 2):
        da, db = g.nodes[a]["dc"], g.nodes[b]["dc"]
        if da == db:
            p = p_in if deg_in is None else min(1.0, deg_in / max(1, per_dc[da] - 1))
        else:
            p = p_out if deg_out is None else min(1.0, deg_out / max(1, n - per_dc[da]))
        if rng.random() < p:
            g.add_edge(a, b)
    return Cluster(g, nd, servers, feeds)


def valid_cluster(c, max_nodes=None, min_per_type=2):
    if islands(c.g) != 1:
        return False
    if max_nodes is not None and c.g.number_of_nodes() > max_nodes:
        return False
    counts = [sum(1 for v in c.g.nodes if c.g.nodes[v]["t"] == t) for t in TYPES]
    return min(counts) >= min_per_type


def edge_units(c):
    return [Unit("edge", (a, b), edges=frozenset([frozenset((a, b))])) for a, b in c.g.edges]


def channel_units(c):
    by = {}
    for a, b in c.g.edges:
        da, db = c.g.nodes[a]["dc"], c.g.nodes[b]["dc"]
        if da != db:
            by.setdefault(tuple(sorted((da, db))), set()).add(frozenset((a, b)))
    return [Unit("channel", k, edges=frozenset(e)) for k, e in sorted(by.items())]


def server_units(c):
    return [
        Unit("server", s, nodes=frozenset(v for v in c.g.nodes if c.g.nodes[v]["srv"] == s))
        for s in c.servers
    ]


def power_units(c):
    by = {}
    for s, f in c.feeds.items():
        by.setdefault(f, set()).update(v for v in c.g.nodes if c.g.nodes[v]["srv"] == s)
    return [Unit("power", f, nodes=frozenset(vs)) for f, vs in sorted(by.items())]


def apply_failures(g, units):
    h = g.copy()
    for u in units:
        h.remove_edges_from(tuple(e) for e in u.edges)
        h.remove_nodes_from(u.nodes)
    return h


def is_split(g, units):
    return islands(apply_failures(g, units)) >= 2


def brute_distance(g, units, cap=4):
    for k in range(1, cap):
        for combo in itertools.combinations(units, k):
            if is_split(g, combo):
                return k
    return cap


def ilp_distance(g, units, weights=None, max_iter=200, time_limit=None):
    nodes = list(g.nodes)
    idx = {v: i for i, v in enumerate(nodes)}
    n, m = len(nodes), len(units)
    w = np.ones(m) if weights is None else np.asarray(weights, float)
    A, B, R, F = 0, n, 2 * n, 3 * n
    nv = 3 * n + m
    kills_node = {v: [] for v in nodes}
    cuts_edge = {}
    for j, u in enumerate(units):
        for v in u.nodes:
            kills_node[v].append(j)
        for e in u.edges:
            cuts_edge.setdefault(e, []).append(j)

    rows, lo, hi = [], [], []

    def add(coefs, l, h):
        rows.append(coefs)
        lo.append(l)
        hi.append(h)

    for v in nodes:
        i = idx[v]
        add({A + i: 1, B + i: 1, R + i: 1}, 1, 1)
        add({R + i: 1, **{F + j: -1 for j in kills_node[v]}}, -np.inf, 0)
    for a, b in g.edges:
        ia, ib = idx[a], idx[b]
        fs = {F + j: -1 for j in cuts_edge.get(frozenset((a, b)), [])}
        add({A + ia: 1, B + ib: 1, **fs}, -np.inf, 1)
        add({A + ib: 1, B + ia: 1, **fs}, -np.inf, 1)
    for t in TYPES:
        vs = [idx[v] for v in nodes if g.nodes[v]["t"] == t]
        add({A + i: 1 for i in vs}, 1, np.inf)
        add({B + i: 1 for i in vs}, 1, np.inf)

    add({B + 0: 1}, 0, 0)

    c = np.zeros(nv)
    c[F:] = w
    integrality = np.ones(nv)
    bounds = Bounds(np.zeros(nv), np.ones(nv))
    for it in range(1, max_iter + 1):
        ri, ci, vals = [], [], []
        for r, coefs in enumerate(rows):
            for k, val in coefs.items():
                ri.append(r)
                ci.append(k)
                vals.append(val)
        M = coo_matrix((vals, (ri, ci)), shape=(len(rows), nv))
        opts = {"disp": False}
        if time_limit:
            opts["time_limit"] = time_limit
        res = milp(c, constraints=LinearConstraint(M.tocsr(), np.array(lo, float), np.array(hi, float)),
                   integrality=integrality, bounds=bounds, options=opts)
        if res.x is None:
            return None, [], it
        f = np.round(res.x[F:]).astype(int)
        chosen = [units[j] for j in range(m) if f[j]]
        if is_split(g, chosen):
            return float(w[f == 1].sum()), chosen, it
        add({F + j: (-1 if f[j] else 1) for j in range(m)}, 1 - int(f.sum()), np.inf)
    return None, [], max_iter
