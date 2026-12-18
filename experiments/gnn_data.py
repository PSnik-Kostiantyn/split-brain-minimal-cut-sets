import pickle
import random
import sys
import time
from multiprocessing import Pool

import networkx as nx
import numpy as np

from core import TYPES, channel_units, edge_units, generate, power_units, server_units, valid_cluster
from infra import Q_DEFAULT
from mcs_fast import FastMCS

EPS = 1e-7


def make(seed, lo, hi):
    rng = random.Random(seed)
    while True:
        n_dc = rng.randint(2, 5)
        target = rng.randint(lo, hi)
        spd = max(1, round(target / (n_dc * 3)))
        c = generate(rng, n_dc=(n_dc, n_dc), srv_per_dc=(max(1, spd - 1), spd + 1),
                     inst_per_srv=(2, 4), deg_in=rng.uniform(2.5, 5), deg_out=rng.uniform(0.5, 2),
                     feeds_per_dc=2)
        if lo <= c.g.number_of_nodes() <= hi and valid_cluster(c):
            return c


def featurize(c):
    g = c.g
    nodes = list(g.nodes)
    idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    srv_size, dc_size, type_cnt = {}, {}, {t: 0 for t in TYPES}
    for v in nodes:
        d = g.nodes[v]
        srv_size[d["srv"]] = srv_size.get(d["srv"], 0) + 1
        dc_size[d["dc"]] = dc_size.get(d["dc"], 0) + 1
        type_cnt[d["t"]] += 1
    art = set(nx.articulation_points(g))
    X = np.zeros((n, 10), np.float32)
    for v in nodes:
        d = g.nodes[v]
        i = idx[v]
        X[i, TYPES.index(d["t"])] = 1
        din = sum(1 for w in g[v] if g.nodes[w]["dc"] == d["dc"])
        X[i, 3] = din
        X[i, 4] = g.degree(v) - din
        X[i, 5] = srv_size[d["srv"]]
        X[i, 6] = dc_size[d["dc"]] / n
        X[i, 7] = type_cnt[d["t"]] / n
        X[i, 8] = v in art
        X[i, 9] = 1.0 / n
    eu = edge_units(c)
    f = FastMCS(g, eu)
    lab = f.cycle_labels(())
    grp = {}
    for k, l in lab.items():
        grp[l] = grp.get(l, 0) + 1
    chan = {}
    for a, b in g.edges:
        da, db = g.nodes[a]["dc"], g.nodes[b]["dc"]
        if da != db:
            p = tuple(sorted((da, db)))
            chan[p] = chan.get(p, 0) + 1
    bet = nx.edge_betweenness_centrality(g, normalized=True)
    E = list(g.edges)
    EI = np.array([[idx[a], idx[b]] for a, b in E], np.int64).T
    EF = np.zeros((len(E), 6), np.float32)
    for k, (a, b) in enumerate(E):
        da, db = g.nodes[a]["dc"], g.nodes[b]["dc"]
        l = lab[k]
        EF[k, 0] = l == 0
        EF[k, 1] = (grp[l] - 1) if l != 0 else 0
        EF[k, 2] = da != db
        EF[k, 3] = chan.get(tuple(sorted((da, db))), 0) if da != db else 0
        EF[k, 4] = g.nodes[a]["srv"] == g.nodes[b]["srv"]
        EF[k, 5] = bet[(a, b)] if (a, b) in bet else bet[(b, a)]
    return X, EI, EF


def label(c):
    eu = edge_units(c)
    units = eu + channel_units(c) + server_units(c) + power_units(c)
    q = np.array([Q_DEFAULT[u.kind] for u in units])
    t = time.perf_counter()
    mcs = FastMCS(c.g, units).enumerate(3)
    dt = time.perf_counter() - t
    imp = np.zeros(len(eu))
    for s in mcs:
        for j in s:
            if j < len(eu):
                imp[j] += np.prod([q[x] for x in s if x != j])
    return np.log10(imp + EPS).astype(np.float32), dt, len(mcs)


def one(args):
    seed, lo, hi = args
    c = make(seed, lo, hi)
    X, EI, EF = featurize(c)
    y, dt, nm = label(c)
    return {"seed": seed, "X": X, "EI": EI, "EF": EF, "y": y, "t_mcs": dt, "n_mcs": nm,
            "n": c.g.number_of_nodes(), "m_units": len(y)}


if __name__ == "__main__":
    split, cnt, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    base = {"train": 100000, "val": 200000, "test": 300000}.get(split, 400000)
    out = []
    t0 = time.time()
    with Pool(8) as pool:
        for k, r in enumerate(pool.imap_unordered(one, [(base + i, lo, hi) for i in range(cnt)])):
            out.append(r)
            if (k + 1) % max(1, cnt // 20) == 0:
                print(f"{split}: {k + 1}/{cnt}, {time.time() - t0:.0f} с", flush=True)
    pickle.dump(out, open(f"results/gnn_{split}.pkl", "wb"))
    ns = [r["n"] for r in out]
    ts = [r["t_mcs"] for r in out]
    print(f"{split}: {len(out)} кластерів, вузлів {min(ns)}-{max(ns)}, час MCS сер. {np.mean(ts):.1f} с, макс {max(ts):.1f} с")
