import json
import random
import sys
import time

import numpy as np

from core import generate, valid_cluster
from e3b_baselines import apply_plan, feasible_plans, mcs_risk, s_fv, s_greedy, s_naive, s_random, s_static, take_in_order
from e3d_reeval import CRN32
from e3h_review import s_central
from infra import actions, from_cluster, minimal_cut_sets, risk_mcs, split

BUDGETS = (2, 4, 6)
TOP_R = 10
N_RAND = 20

FAMILIES = {
    "small": dict(seed=7, n=30, gen=dict(n_dc=(3, 3), srv_per_dc=(2, 2), inst_per_srv=(2, 3), p_in=0.6, p_out=0.1)),
    "alt": dict(seed=17, n=30, gen=dict(n_dc=(4, 4), srv_per_dc=(1, 2), inst_per_srv=(2, 3), p_in=0.8, p_out=0.07)),
}


def clusters(fam):
    f = FAMILIES[fam]
    rng = random.Random(f["seed"])
    done = 0
    while done < f["n"]:
        c = generate(rng, **f["gen"])
        if not valid_cluster(c):
            continue
        done += 1
        inf = from_cluster(c)
        acts = actions(inf)
        rng.shuffle(list(acts))
        yield done, c, inf, acts


def s_birnbaum(inf, acts, B, mcs, c):
    ib = np.zeros(len(inf.units))
    for s in mcs:
        for j in s:
            ib[j] += float(np.prod([inf.q[i] for i in s if i != j]))

    def score(a):
        if a[3] == "channel":
            return ib[inf.unit("channel", a[4])] / a[1]
        return ib[inf.unit("power", c.feeds[a[4]])] / a[1]

    ranked = sorted([a for a in acts if score(a) > 1e-15], key=lambda a: -score(a))
    return take_in_order(ranked, B)


def indicators(crn, inf):
    fail = np.stack([crn.col(u) < q for u, q in zip(inf.units, inf.q)], axis=1)
    out = np.zeros(crn.samples, dtype=bool)
    cache = {}
    for i in np.flatnonzero(fail.any(axis=1)):
        idx = np.flatnonzero(fail[i])
        key = idx.tobytes()
        r = cache.get(key)
        if r is None:
            r = split(inf, set(idx.tolist()))
            cache[key] = r
        out[i] = r
    return out


def l_static(acts, B, R):
    base = R([])
    score = {a[0]: (base - R([a])) / a[1] for a in acts}
    ranked = sorted([a for a in acts if score[a[0]] > 1e-15], key=lambda a: -score[a[0]])
    return take_in_order(ranked, B)


def l_greedy(acts, B, R):
    plan, left = [], B
    cur = R([])
    while True:
        best = None
        for a in acts:
            if a in plan or a[1] > left:
                continue
            r = R(plan + [a])
            gain = (cur - r) / a[1]
            if gain > 1e-15 and (best is None or gain > best[0]):
                best = (gain, a, r)
        if best is None:
            return plan
        _, a, r = best
        plan.append(a)
        left -= a[1]
        cur = r


def main(fam, worker=0, nworkers=1, samples=1000000):
    out, t0 = [], time.time()
    prev = None
    if fam == "small":
        import glob
        prev = {x["cluster"]: x for f in glob.glob("results/e3d_w*.json") for x in json.load(open(f))}
    rng_plan = random.Random(4242 + worker)
    for k, c, inf, acts in clusters(fam):
        if (k - 1) % nworkers != worker:
            continue
        mcs = minimal_cut_sets(inf, K=3)
        base = risk_mcs(mcs, inf.q)
        crn = CRN32(300000 + k + (0 if fam == "small" else 50000), samples)
        vec = {}

        def ev(plan):
            key = tuple(sorted(a[0] for a in plan))
            if key not in vec:
                vec[key] = indicators(crn, apply_plan(inf, plan))
            return key

        rec = {"cluster": k, "nodes": inf.n, "units": len(inf.units), "R0": base, "budgets": {}}
        k0 = ev([])
        n0 = int(vec[k0].sum())
        by_name = {a[0]: a for a in acts}
        Rmemo = {(): base}

        def R(plan):
            key = tuple(sorted(a[0] for a in plan))
            if key not in Rmemo:
                Rmemo[key] = mcs_risk(apply_plan(inf, plan))
            return Rmemo[key]

        for B in BUDGETS:
            allp = feasible_plans(acts, B)
            if prev is not None:
                v = prev[k]["budgets"][str(B)]["vals"]
                byR = sorted(([by_name[n] for n in v[x]["plan"]] for x in v if x == "best_R" or x.startswith("topR")),
                             key=R)
            else:
                byR = sorted(allp, key=R)
            plans = {
                "naive": s_naive(acts, B, c), "central": s_central(c, acts, B),
                "fv": s_fv(inf, acts, B, mcs, c), "birnbaum": s_birnbaum(inf, acts, B, mcs, c),
                "static": l_static(acts, B, R), "greedy": l_greedy(acts, B, R),
                "best_R": byR[0],
            }
            for i, p in enumerate(byR[1:TOP_R]):
                plans[f"topR{i + 1}"] = p
            for i in range(N_RAND):
                plans[f"rand{i}"] = s_random(acts, B, rng_plan)
            keys = {n: ev(p) for n, p in plans.items()}
            hits = {n: int(vec[kk].sum()) for n, kk in keys.items()}
            best = min(hits, key=hits.get)
            vb = vec[keys[best]]
            res = {"none": {"hits": n0}, "best": best, "n_plans": len(allp)}
            for n, kk in keys.items():
                v = vec[kk]
                d = v.astype(np.int8) - vb.astype(np.int8)
                d0 = v.astype(np.int8) - vec[k0].astype(np.int8)
                res[n] = {"hits": hits[n], "plan": list(kk), "cost": sum(a[1] for a in plans[n]),
                          "R": R(plans[n]),
                          "d_best": int(d.sum()), "se_best": float(np.sqrt(samples * d.astype(float).var())),
                          "d_none": int(d0.sum()), "se_none": float(np.sqrt(samples * d0.astype(float).var()))}
            rec["budgets"][B] = res
            print(f"{fam} cluster {k} B={B} plans {len(allp)}: none {n0} " + " ".join(
                f"{n} {hits[n]}" for n in ("naive", "central", "fv", "birnbaum", "static", "greedy", "best_R"))
                + f" rand~{np.mean([hits[f'rand{i}'] for i in range(N_RAND)]):.0f} best {best} {hits[best]}", flush=True)
            keep = {k0} | set(keys.values())
            for kk in list(vec):
                if kk not in keep:
                    del vec[kk]
        out.append(rec)
        json.dump(out, open(f"results/e3m_{fam}_w{worker}.json", "w"), indent=1)
        print(f"  {time.time() - t0:.0f} s", flush=True)
        vec.clear()


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 0, int(a[3]) if len(a) > 3 else 1,
         int(a[4]) if len(a) > 4 else 1000000)
