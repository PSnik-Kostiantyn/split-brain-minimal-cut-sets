import itertools
import json
import random
import sys
import time

import numpy as np

from core import generate, valid_cluster
from infra import actions, from_cluster, minimal_cut_sets, risk_mcs, split

MC = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
Q_SITE = 0.003
BUDGETS = (2, 4, 6)


def apply_plan(inf, plan):
    for a in plan:
        inf = a[2](inf)
    return inf


def mcs_risk(inf):
    return risk_mcs(minimal_cut_sets(inf, K=3), inf.q)


def add_site_events(inf, c):
    inf = inf.copy()
    nodes = list(c.g.nodes)
    for d in sorted({c.g.nodes[v]["dc"] for v in nodes}):
        j = inf.add_unit("site", d, Q_SITE)
        for i, v in enumerate(nodes):
            if c.g.nodes[v]["dc"] == d:
                inf.node_groups[i].append((j,))
    return inf


class CRN:

    def __init__(self, seed, samples):
        self.rng = np.random.default_rng(seed)
        self.samples = samples
        self.cols = {}

    def col(self, name):
        if name not in self.cols:
            self.cols[name] = self.rng.random(self.samples)
        return self.cols[name]

    def estimate(self, inf):
        fail = np.stack([self.col(u) < q for u, q in zip(inf.units, inf.q)], axis=1)
        cache, hits = {}, 0
        for row in fail:
            idx = np.flatnonzero(row)
            if idx.size == 0:
                continue
            key = idx.tobytes()
            r = cache.get(key)
            if r is None:
                r = split(inf, set(idx.tolist()))
                cache[key] = r
            hits += r
        return hits / self.samples


def feasible_plans(acts, B):
    out = [[]]
    for k in range(1, len(acts) + 1):
        for combo in itertools.combinations(acts, k):
            if sum(a[1] for a in combo) <= B:
                out.append(list(combo))
    return out


def s_random(acts, B, rng):
    acts = list(acts)
    rng.shuffle(acts)
    plan, left = [], B
    for a in acts:
        if a[1] <= left:
            plan.append(a)
            left -= a[1]
    return plan


def s_naive(acts, B, c):
    size = {s: sum(1 for v in c.g.nodes if c.g.nodes[v]["srv"] == s) for s in c.servers}
    chan_edges = {}
    for a, b in c.g.edges:
        da, db = c.g.nodes[a]["dc"], c.g.nodes[b]["dc"]
        if da != db:
            p = tuple(sorted((da, db)))
            chan_edges[p] = chan_edges.get(p, 0) + 1
    feeds = sorted([a for a in acts if a[3] == "server"], key=lambda a: -size[a[4]])
    chans = sorted([a for a in acts if a[3] == "channel"], key=lambda a: chan_edges.get(a[4], 0))
    plan, left = [], B
    if chans and chans[0][1] <= left and chan_edges.get(chans[0][4], 0) <= 1:
        plan.append(chans[0])
        left -= chans[0][1]
    for a in feeds:
        if a[1] <= left:
            plan.append(a)
            left -= a[1]
    return plan


def take_in_order(ranked, B):
    plan, left = [], B
    for a in ranked:
        if a[1] <= left:
            plan.append(a)
            left -= a[1]
    return plan


def s_static(inf, acts, B, base):
    score = {a[0]: (base - mcs_risk(a[2](inf))) / a[1] for a in acts}
    ranked = sorted([a for a in acts if score[a[0]] > 1e-15], key=lambda a: -score[a[0]])
    return take_in_order(ranked, B)


def s_fv(inf, acts, B, mcs, c):
    R = risk_mcs(mcs, inf.q)
    fv = np.zeros(len(inf.units))
    for s in mcs:
        p = float(np.prod([inf.q[j] for j in s]))
        for j in s:
            fv[j] += p
    fv = fv / R if R > 0 else fv

    def score(a):
        if a[3] == "channel":
            return fv[inf.unit("channel", a[4])] / a[1]
        feed = inf.unit("power", c.feeds[a[4]])
        return fv[feed] / a[1]

    ranked = sorted([a for a in acts if score(a) > 1e-15], key=lambda a: -score(a))
    return take_in_order(ranked, B)


def s_greedy(inf, acts, B, base):
    plan, left, cur, used = [], B, inf, set()
    while True:
        best = None
        for a in acts:
            if a[0] in used or a[1] > left:
                continue
            r = mcs_risk(a[2](cur))
            gain = (base - r) / a[1]
            if gain > 1e-15 and (best is None or gain > best[0]):
                best = (gain, a, r)
        if best is None:
            return plan
        _, a, r = best
        plan.append(a)
        used.add(a[0])
        left -= a[1]
        cur = a[2](cur)
        base = r


def main(n_clusters=30, seed=7, worker=0, nworkers=1):
    rng = random.Random(seed)
    rng_plan = random.Random(seed + 1 + worker)
    out = []
    done = 0
    t0 = time.time()
    while done < n_clusters:
        c = generate(rng, n_dc=(3, 3), srv_per_dc=(2, 2), inst_per_srv=(2, 3), p_in=0.6, p_out=0.1)
        if not valid_cluster(c):
            continue
        done += 1
        inf = from_cluster(c)
        acts = actions(inf)
        rng.shuffle(list(acts))
        if (done - 1) % nworkers != worker:
            continue
        mcs = minimal_cut_sets(inf, K=3)
        base = risk_mcs(mcs, inf.q)
        crn = CRN(1000 + done, MC)
        crn_site = CRN(5000 + done, MC)
        rec = {"cluster": done, "nodes": inf.n, "units": len(inf.units), "budgets": {}}
        mc_cache, mc_site_cache = {}, {}

        def ev(plan):
            k = tuple(sorted(a[0] for a in plan))
            if k not in mc_cache:
                x = apply_plan(inf, plan)
                mc_cache[k] = crn.estimate(x)
                mc_site_cache[k] = crn_site.estimate(add_site_events(x, c))
            return mc_cache[k], mc_site_cache[k]

        for B in BUDGETS:
            plans_all = feasible_plans(acts, B)
            r_of = {tuple(sorted(a[0] for a in p)): mcs_risk(apply_plan(inf, p)) for p in plans_all}
            best_r = min(plans_all, key=lambda p: r_of[tuple(sorted(a[0] for a in p))])
            for p in plans_all:
                ev(p)
            mc_opt = min(plans_all, key=lambda p: ev(p)[0])
            mc_opt_site = min(plans_all, key=lambda p: ev(p)[1])
            rand = [s_random(acts, B, rng_plan) for _ in range(10)]
            plans = {
                "none": [], "naive": s_naive(acts, B, c),
                "fv": s_fv(inf, acts, B, mcs, c), "static": s_static(inf, acts, B, base),
                "greedy": s_greedy(inf, acts, B, base), "best_R": best_r, "mc_opt": mc_opt,
            }
            res = {k: dict(zip(("p", "p_site"), ev(p)), plan=[a[0] for a in p]) for k, p in plans.items()}
            rr = [ev(p) for p in rand]
            res["random"] = {"p": float(np.mean([x[0] for x in rr])), "p_site": float(np.mean([x[1] for x in rr]))}
            res["mc_opt_site"] = {"p": ev(mc_opt_site)[0], "p_site": ev(mc_opt_site)[1]}
            res["n_plans"] = len(plans_all)
            rec["budgets"][B] = res
            print(f"кластер {done} B={B} плани {len(plans_all)}: " + ", ".join(
                f"{k} {1000 * v['p']:.2f}/{1000 * v['p_site']:.2f}" for k, v in res.items() if isinstance(v, dict)),
                flush=True)
        out.append(rec)
        json.dump(out, open(f"results/e3b_w{worker}.json", "w"), ensure_ascii=False, indent=1)
        print(f"  {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]) if len(a) > 1 else 30, worker=int(a[3]) if len(a) > 3 else 0,
         nworkers=int(a[4]) if len(a) > 4 else 1)
