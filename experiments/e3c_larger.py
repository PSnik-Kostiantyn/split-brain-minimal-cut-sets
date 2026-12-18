import json
import random
import sys
import time

import numpy as np

from core import generate, valid_cluster
from e3b_baselines import (CRN, add_site_events, apply_plan, feasible_plans, mcs_risk,
                           s_fv, s_greedy, s_naive, s_random, s_static)
from infra import actions, from_cluster, minimal_cut_sets, risk_mcs

BUDGETS = (4, 6, 8)
MAX_PLANS = 60


def main(n_clusters=30, mc=100000, worker=0, nworkers=1, seed=21):
    rng = random.Random(seed)
    rng_plan = random.Random(seed + 100 + worker)
    out, done, t0 = [], 0, time.time()
    while done < n_clusters:
        c = generate(rng, n_dc=(4, 4), srv_per_dc=(2, 3), inst_per_srv=(2, 3), p_in=0.6, p_out=0.08)
        if not valid_cluster(c):
            continue
        done += 1
        if (done - 1) % nworkers != worker:
            continue
        inf = from_cluster(c)
        acts = actions(inf)
        mcs = minimal_cut_sets(inf, K=3)
        base = risk_mcs(mcs, inf.q)
        crn, crn_site = CRN(7000 + done, mc), CRN(9000 + done, mc)
        cache = {}

        def ev(plan):
            k = tuple(sorted(a[0] for a in plan))
            if k not in cache:
                x = apply_plan(inf, plan)
                cache[k] = (crn.estimate(x), crn_site.estimate(add_site_events(x, c)))
            return cache[k]

        rec = {"cluster": done, "nodes": inf.n, "units": len(inf.units), "n_mcs": len(mcs),
               "R": base, "budgets": {}}
        for B in BUDGETS:
            plans = {"none": [], "naive": s_naive(acts, B, c), "fv": s_fv(inf, acts, B, mcs, c),
                     "static": s_static(inf, acts, B, base), "greedy": s_greedy(inf, acts, B, base)}
            allp = feasible_plans(acts, B)
            if len(allp) <= MAX_PLANS:
                plans["best_R"] = min(allp, key=lambda p: mcs_risk(apply_plan(inf, p)))
            res = {k: dict(zip(("p", "p_site"), ev(p)), plan=[a[0] for a in p]) for k, p in plans.items()}
            rr = [ev(s_random(acts, B, rng_plan)) for _ in range(10)]
            res["random"] = {"p": float(np.mean([x[0] for x in rr])), "p_site": float(np.mean([x[1] for x in rr]))}
            res["n_plans"] = len(allp)
            rec["budgets"][B] = res
            print(f"кластер {done} ({inf.n} вузлів, {len(inf.units)} одиниць) B={B} плани {len(allp)}: " + ", ".join(
                f"{k} {1000 * v['p']:.2f}/{1000 * v['p_site']:.2f}" for k, v in res.items() if isinstance(v, dict)),
                flush=True)
        out.append(rec)
        json.dump(out, open(f"results/e3c_w{worker}.json", "w"), ensure_ascii=False, indent=1)
        print(f"  {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]) if len(a) > 1 else 30, int(a[2]) if len(a) > 2 else 100000,
         int(a[3]) if len(a) > 3 else 0, int(a[4]) if len(a) > 4 else 1)
