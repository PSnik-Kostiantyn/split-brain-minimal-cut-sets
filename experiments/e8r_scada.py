import itertools
import json
import os
import sys

import networkx as nx
import numpy as np

import infra
from core import Cluster

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BIT = {"A": 1, "B": 2, "C": 4, "W": 8}
FULL = 7
VOTE_MAIN, VOTE_BACKUP = 16, 32
VOTES = 8 | VOTE_MAIN | VOTE_BACKUP

SITE = {0: "main CC", 1: "backup CC", 2: "S1", 3: "S2", 4: "S3", 5: "S4", 6: "arbiter site"}
SUBS = (2, 3, 4, 5)
RING = [(0, 2), (2, 3), (3, 1), (1, 4), (4, 5), (5, 0)]

Q = {
    "edge_lan": 1e-4, "edge_wan": 5e-4,
    "channel_leased": 5e-3, "channel_fibre": 1e-3,
    "server": 2e-3, "server_ps": 3e-3,
    "power": 5e-4, "power_ps": 1e-3,
}
PARAM_SRC = "author assumptions, same as e8_scada.py"


def build(arbiter=False):
    g = nx.Graph()
    servers, feeds = [], {}

    def node(name, t, dc, host, feed):
        s = (dc, host)
        if s not in feeds:
            servers.append(s)
            feeds[s] = (dc, feed)
        g.add_node(name, t=t, dc=dc, srv=s)

    for pre, dc in (("", 0), ("R-", 1)):
        node(pre + "SCADA-1", "A", dc, "scada1", 0)
        node(pre + "SCADA-2", "A", dc, "scada2", 1)
        node(pre + "FEP-1", "F", dc, "fep1", 0)
        node(pre + "FEP-2", "F", dc, "fep2", 1)
        node(pre + "HMI-1", "C", dc, "hmi1", 0)
        if dc == 0:
            node("HMI-2", "C", dc, "hmi2", 1)
        s = [pre + "SCADA-1", pre + "SCADA-2"]
        g.add_edge(*s)
        for o in [v for v in g.nodes if g.nodes[v]["dc"] == dc and g.nodes[v]["t"] in "FC"]:
            g.add_edge(s[0], o)
            g.add_edge(s[1], o)
    for k in SUBS:
        node(f"SW-S{k - 1}", "F", k, "sw", 0)
        node(f"GW-S{k - 1}", "B", k, "gw", 0)
        g.add_edge(f"SW-S{k - 1}", f"GW-S{k - 1}")
    g.add_edges_from([("SCADA-1", "R-SCADA-1"), ("SCADA-2", "R-SCADA-2")])
    end = {0: ["FEP-1", "FEP-2"], 1: ["R-FEP-1", "R-FEP-2"]}
    for a, b in RING:
        ea = end.get(a, [f"SW-S{a - 1}"])
        eb = end.get(b, [f"SW-S{b - 1}"])
        for x in ea:
            for y in eb:
                g.add_edge(x, y)
    if arbiter:
        node("ARB", "W", 6, "arb", 0)
        for s in ("SCADA-1", "SCADA-2", "R-SCADA-1", "R-SCADA-2"):
            g.add_edge(s, "ARB")
    return Cluster(g, 7 if arbiter else 6, servers, feeds)


def q_class(c, kind, key):
    if kind in ("edge",):
        a, b = key
        return "edge_lan" if c.g.nodes[a]["dc"] == c.g.nodes[b]["dc"] else "edge_wan"
    if kind in ("channel", "channel2"):
        return "channel_leased" if tuple(key) in ((0, 1), (0, 6), (1, 6)) else "channel_fibre"
    if kind == "server":
        return "server_ps" if key[0] >= 2 else "server"
    if kind in ("power", "power2"):
        return "power_ps" if key[0] >= 2 else "power"
    raise KeyError(kind)


def to_infra(c):
    inf = infra.from_cluster(c)
    nodes = list(c.g.nodes)
    arb = any(c.g.nodes[v]["t"] == "W" for v in nodes)
    inf.mask = [BIT.get(c.g.nodes[v]["t"], 0)
                | (VOTE_MAIN if arb and c.g.nodes[v]["t"] == "A" and c.g.nodes[v]["dc"] == 0 else 0)
                | (VOTE_BACKUP if arb and c.g.nodes[v]["t"] == "A" and c.g.nodes[v]["dc"] == 1 else 0)
                for v in nodes]
    inf.q = np.array([Q[q_class(c, k, key)] for k, key in inf.units])
    return inf


def island_masks(inf, failed):
    dead = [any(all(j in failed for j in grp) for grp in gs) for gs in inf.node_groups]
    parent = list(range(inf.n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), gs in zip(inf.edges, inf.edge_groups):
        if dead[a] or dead[b] or any(all(j in failed for j in grp) for grp in gs):
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    m = {}
    for v in range(inf.n):
        if not dead[v]:
            r = find(v)
            m[r] = m.get(r, 0) | inf.mask[v]
    return list(m.values())


def controllers(inf, failed):
    arb = any(x & 8 for x in inf.mask)
    out = 0
    for x in island_masks(inf, failed):
        if x & FULL != FULL:
            continue
        if arb and bin(x & VOTES).count("1") < 2:
            continue
        out += 1
    return out


def is_split(inf, failed):
    return controllers(inf, failed) >= 2


def no_control(inf, failed):
    return controllers(inf, failed) == 0


def mcs(inf, pred, K=3):
    found = []
    for k in range(1, K + 1):
        for combo in itertools.combinations(range(len(inf.units)), k):
            s = frozenset(combo)
            if any(f <= s for f in found):
                continue
            if pred(inf, s):
                found.append(s)
    return found


def rsum(sets, q):
    return float(sum(np.prod([q[j] for j in s]) for s in sets))


def label(inf, j):
    kind, key = inf.units[j]
    if kind in ("channel", "channel2"):
        a, b = key
        nm = "leased channel" if (a, b) in ((0, 1), (0, 6), (1, 6)) else "fibre"
        return f"{nm} {SITE[a]}-{SITE[b]}" + (" (2nd)" if kind == "channel2" else "")
    if kind == "server":
        return f"host {key[1]} ({SITE[key[0]]})"
    if kind in ("power", "power2"):
        return f"feed {key[1] + 1} ({SITE[key[0]]})" + (" (2nd)" if kind == "power2" else "")
    return f"link {key[0]}-{key[1]}"


def actions(inf):
    out = []
    for kind, key in list(inf.units):
        if kind == "channel":
            out.append((f"second {kind} {key}", 3, lambda x, k=key: infra.dup_channel(x, k), kind, key))
        if kind == "server":
            qf = Q["power_ps"] if key[0] >= 2 else Q["power"]
            out.append((f"second feed {key}", 1,
                        lambda x, k=key, qf=qf: infra.dual_feed(x, k, other_feed_q=qf), kind, key))
    return out


def relevant_actions(inf):
    return [a for a in actions(inf) if a[3] == "channel" or (a[3] == "server" and a[4][0] >= 2)]


def _eval(combo):
    inf = to_infra(build())
    acts = relevant_actions(inf)
    x = inf
    for i in combo:
        x = acts[i][2](x)
    return (rsum(mcs(x, is_split), x.q), rsum(mcs(x, no_control), x.q),
            [acts[i][0] for i in combo], sum(acts[i][1] for i in combo))


def all_plans(inf, budget, workers=3):
    from multiprocessing import Pool
    acts = relevant_actions(inf)
    combos = [c for r in range(0, budget + 1) for c in itertools.combinations(range(len(acts)), r)
              if sum(acts[i][1] for i in c) <= budget]
    with Pool(workers) as pool:
        res = pool.map(_eval, combos)
    return res


def summary(inf, name, K=3):
    sp = mcs(inf, is_split, K)
    nc = mcs(inf, no_control, K)
    q = inf.q
    r_sp, r_nc = rsum(sp, q), rsum(nc, q)
    top = sorted(sp, key=lambda s: -np.prod([q[j] for j in s]))[:8]
    topnc = sorted(nc, key=lambda s: -np.prod([q[j] for j in s]))[:6]
    return {
        "name": name, "units": len(inf.units), "nodes": inf.n,
        "split_mcs": len(sp), "split_by_size": {k: sum(1 for s in sp if len(s) == k) for k in range(1, K + 1)},
        "split_risk": r_sp,
        "split_top": [[float(np.prod([q[j] for j in s])), [label(inf, j) for j in sorted(s)]] for s in top],
        "noctl_mcs": len(nc), "noctl_by_size": {k: sum(1 for s in nc if len(s) == k) for k in range(1, K + 1)},
        "noctl_risk": r_nc,
        "noctl_top": [[float(np.prod([q[j] for j in s])), [label(inf, j) for j in sorted(s)]] for s in topnc],
    }


def main():
    out = {"Q": Q, "param_src": PARAM_SRC}
    base = to_infra(build())
    out["base"] = summary(base, "base")
    out["arbiter"] = summary(to_infra(build(arbiter=True)), "arbiter")
    rng = np.random.default_rng(8)
    b10 = base.copy()
    b10.q = base.q * 10
    n, hs, hn = 200000, 0, 0
    m = len(b10.units)
    for _ in range(n):
        f = set(np.nonzero(rng.random(m) < b10.q)[0].tolist())
        if f:
            hs += is_split(b10, f)
            hn += no_control(b10, f)
    out["mc_x10"] = {"split_sum": rsum(mcs(b10, is_split), b10.q), "split_mc": hs / n,
                     "noctl_sum": rsum(mcs(b10, no_control), b10.q), "noctl_mc": hn / n, "samples": n}
    allp = all_plans(base, 4)
    out["all_plans"] = allp
    plans = {}
    for budget in (2, 3, 4):
        ok = sorted([p for p in allp if p[3] <= budget], key=lambda t: t[0])
        plans[budget] = {"best": ok[0], "top5": ok[:5]}
    out["plans"] = plans
    json.dump(out, open(os.path.join(RES, "e8r_scada.json"), "w"), indent=1)
    txt = json.dumps(out, indent=1)
    open(os.path.join(RES, "e8r_scada.txt"), "w").write(txt)
    print(txt[:6000])


if __name__ == "__main__":
    main()
