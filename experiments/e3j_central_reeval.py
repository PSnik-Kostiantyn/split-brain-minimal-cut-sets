import glob, json, sys, time
import numpy as np
from e3d_reeval import CRN32, clusters
from e3b_baselines import apply_plan


def main(worker, nworkers, samples=1000000):
    e3h = {x["cluster"]: x for f in glob.glob("results/e3h_w*.json") for x in json.load(open(f))}
    e3d = {x["cluster"]: x for f in glob.glob("results/e3d_w*.json") for x in json.load(open(f))}
    out, t0 = [], time.time()
    for k, c, inf, acts in clusters():
        if (k - 1) % nworkers != worker:
            continue
        by = {a[0]: a for a in acts}
        crn = CRN32(100000 + k, samples)
        p0 = crn.estimate(inf)
        rec = {"cluster": k, "p0": p0, "p0_e3d": e3d[k]["budgets"]["6"]["vals"]["none"]["p"], "budgets": {}}
        for B in ("2", "4", "6"):
            plan = e3h[k]["central"][B]["plan"]
            p = crn.estimate(apply_plan(inf, [by[a] for a in plan]))
            v = e3d[k]["budgets"][B]["vals"]
            pb = min(x["p"] for x in v.values())
            rec["budgets"][B] = {"p": p, "best": pb, "match": bool(abs(p - pb) < 2 * np.sqrt(pb / samples)), "plan": plan}
            print(f"кластер {k} B={B}: p0 {1e3*p0:.4f} central {1e3*p:.4f} best {1e3*pb:.4f}", flush=True)
        out.append(rec)
        json.dump(out, open(f"results/e3j_w{worker}.json", "w"), indent=1)
        print(f"  {time.time()-t0:.0f} с", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
