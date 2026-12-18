import glob
import json
import random
import sys
import time

import numpy as np

from core import generate, valid_cluster
from e3b_baselines import CRN, add_site_events, apply_plan, feasible_plans, mcs_risk
from infra import actions, from_cluster, minimal_cut_sets, risk_mcs

TOP_R = 10


class CRN32(CRN):

    def col(self, name):
        if name not in self.cols:
            self.cols[name] = self.rng.random(self.samples, dtype=np.float32)
        return self.cols[name]


def clusters(n=30, seed=7):
    rng = random.Random(seed)
    done = 0
    while done < n:
        c = generate(rng, n_dc=(3, 3), srv_per_dc=(2, 2), inst_per_srv=(2, 3), p_in=0.6, p_out=0.1)
        if not valid_cluster(c):
            continue
        done += 1
        inf = from_cluster(c)
        acts = actions(inf)
        rng.shuffle(list(acts))
        yield done, c, inf, acts


def main(worker=0, nworkers=1, samples=1000000):
    e3b = {}
    for f in glob.glob("results/e3b_w*.json"):
        for rec in json.load(open(f)):
            e3b[rec["cluster"]] = rec
    out, t0 = [], time.time()
    for k, c, inf, acts in clusters():
        if (k - 1) % nworkers != worker or k not in e3b:
            continue
        by_name = {a[0]: a for a in acts}
        crn = CRN32(100000 + k, samples)
        crn_site = CRN32(200000 + k, samples)
        cache = {}

        def ev(plan):
            key = tuple(sorted(a[0] for a in plan))
            if key not in cache:
                x = apply_plan(inf, plan)
                cache[key] = (crn.estimate(x), crn_site.estimate(add_site_events(x, c)), mcs_risk(x))
            return cache[key]

        rec = {"cluster": k, "budgets": {}}
        m3 = minimal_cut_sets(inf, K=3)
        m4 = minimal_cut_sets(inf, K=4)
        p_mc = ev([])[0]
        rec["truncation"] = {"R3": risk_mcs(m3, inf.q), "R4": risk_mcs(m4, inf.q), "mc": p_mc,
                             "n3": len(m3), "n4": len(m4)}
        for B, res in e3b[k]["budgets"].items():
            B = int(B)
            allp = feasible_plans(acts, B)
            byR = sorted(allp, key=lambda p: mcs_risk(apply_plan(inf, p)))[:TOP_R]
            cand = {}
            for name in ("none", "naive", "fv", "static", "greedy", "best_R", "mc_opt"):
                cand[name] = [by_name[n] for n in res[name]["plan"]]
            for i, p in enumerate(byR):
                cand[f"topR{i}"] = list(p)
            vals = {name: ev(p) for name, p in cand.items()}
            best = min(vals, key=lambda n: vals[n][0])
            best_site = min(vals, key=lambda n: vals[n][1])
            rec["budgets"][B] = {"vals": {n: {"p": v[0], "p_site": v[1], "R": v[2],
                                              "plan": sorted(a[0] for a in cand[n])} for n, v in vals.items()},
                                 "best": best, "best_site": best_site}
            print(f"кластер {k} B={B}: " + ", ".join(
                f"{n} {1000 * vals[n][0]:.3f}/{1000 * vals[n][1]:.3f}"
                for n in ("none", "naive", "fv", "static", "greedy", "best_R", "mc_opt"))
                + f"; найкращий {best} {1000 * vals[best][0]:.3f}", flush=True)
        out.append(rec)
        json.dump(out, open(f"results/e3d_w{worker}.json", "w"), ensure_ascii=False, indent=1)
        print(f"  обрізання: R3 {rec['truncation']['R3']:.3e}, R4 {rec['truncation']['R4']:.3e}, "
              f"MC {p_mc:.3e}; {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]) if len(a) > 1 else 0, int(a[2]) if len(a) > 2 else 1,
         int(a[3]) if len(a) > 3 else 1000000)
