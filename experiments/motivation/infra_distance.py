import itertools
import random
import sys

import networkx as nx
import numpy as np
from scipy.stats import spearmanr

TYPES = ("A", "B", "C")
CAP = 4
P_OUT = 0.12


def islands(g):
    return sum(
        1 for comp in nx.connected_components(g)
        if {g.nodes[v]["t"] for v in comp} >= set(TYPES)
    )


def generate(rng):
    n_dc = rng.randint(2, 3)
    g = nx.Graph()
    v = 0
    servers = []
    for dc in range(n_dc):
        for s in range(rng.randint(1, 2)):
            servers.append((dc, s))
            for _ in range(rng.randint(1, 3)):
                g.add_node(v, t=rng.choice(TYPES), dc=dc, srv=(dc, s))
                v += 1
    nodes = list(g.nodes)
    for a, b in itertools.combinations(nodes, 2):
        same = g.nodes[a]["dc"] == g.nodes[b]["dc"]
        if rng.random() < (0.6 if same else P_OUT):
            g.add_edge(a, b)
    return g, n_dc, servers


def edge_distance(g):
    edges = list(g.edges)
    for k in range(1, CAP):
        for combo in itertools.combinations(edges, k):
            h = g.copy()
            h.remove_edges_from(combo)
            if islands(h) >= 2:
                return k
    return CAP


def link_distance(g, n_dc):
    channels = [
        p for p in itertools.combinations(range(n_dc), 2)
        if any({g.nodes[a]["dc"], g.nodes[b]["dc"]} == set(p) for a, b in g.edges)
    ]
    for k in range(1, CAP):
        for combo in itertools.combinations(channels, k):
            cut = {frozenset(p) for p in combo}
            h = g.copy()
            h.remove_edges_from([
                (a, b) for a, b in g.edges
                if frozenset((g.nodes[a]["dc"], g.nodes[b]["dc"])) in cut
            ])
            if islands(h) >= 2:
                return k
    return CAP


def server_distance(g, servers):
    for k in range(1, CAP):
        for combo in itertools.combinations(servers, k):
            h = g.copy()
            h.remove_nodes_from([v for v in g.nodes if g.nodes[v]["srv"] in combo])
            if islands(h) >= 2:
                return k
    return CAP


def main(n_samples=3000, seed=2026):
    rng = random.Random(seed)
    rows = []
    while len(rows) < n_samples:
        g, n_dc, servers = generate(rng)
        if islands(g) != 1 or g.number_of_nodes() > 14:
            continue
        counts = [sum(1 for v in g.nodes if g.nodes[v]["t"] == t) for t in TYPES]
        if min(counts) < 2:
            continue
        rows.append((edge_distance(g), link_distance(g, n_dc),
                     server_distance(g, servers), g.number_of_nodes(), n_dc))
    a = np.array(rows)
    dE, dL, dS = a[:, 0], a[:, 1], a[:, 2]
    print(f"samples={len(a)} nodes {a[:,3].min()}-{a[:,3].max()} mean {a[:,3].mean():.1f}")
    for name, d in (("d_E", dE), ("d_L", dL), ("d_S", dS)):
        dist = {k: round(float(100 * np.mean(d == k)), 1) for k in range(1, CAP + 1)}
        print(name, dist)
    print("spearman dE~dL", round(spearmanr(dE, dL).correlation, 3))
    print("spearman dE~dS", round(spearmanr(dE, dS).correlation, 3))
    robust = dE >= 2
    print(f"share dE>=2: {100*robust.mean():.1f}%")
    print(f"  of them split by 1 channel failure (dL=1): {100*np.mean(dL[robust]==1):.1f}%")
    print(f"  of them split by 1 server failure (dS=1): {100*np.mean(dS[robust]==1):.1f}%")
    print(f"  of them dL=1 or dS=1: {100*np.mean((dL[robust]==1)|(dS[robust]==1)):.1f}%")
    print(f"dE>=3 share: {100*np.mean(dE>=3):.1f}%, of them dL=1 or dS=1: "
          f"{100*np.mean(((dL==1)|(dS==1))[dE>=3]):.1f}%")
    print(f"dE>=4 share: {100*np.mean(dE>=4):.1f}%, of them dL=1 or dS=1: "
          f"{100*np.mean(((dL==1)|(dS==1))[dE>=4]):.1f}%")
    weak = (dL == 1) | (dS == 1)
    for k in sorted(set(a[:, 4])):
        m = (a[:, 4] == k) & robust
        print(f"n_dc={k}: samples={np.sum(a[:,4]==k)}, dE>=2 with dL=1 or dS=1: "
              f"{100*np.mean(weak[m]):.1f}% (n={m.sum()}), mean dE={dE[a[:,4]==k].mean():.2f}")
    dI = np.minimum(dL, dS)
    print(f"min infra distance < dE: {100*np.mean(dI < dE):.1f}%")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        P_OUT = float(sys.argv[2])
    print(f"P_OUT={P_OUT}")
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
