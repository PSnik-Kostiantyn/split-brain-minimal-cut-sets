import glob, json, sys, time
import numpy as np
from e3d_reeval import CRN32, clusters
from e3b_baselines import apply_plan
from infra import split


def indicators(crn, inf):
    fail = np.stack([crn.col(u) < q for u, q in zip(inf.units, inf.q)], axis=1)
    out = np.zeros(crn.samples, dtype=bool)
    cache = {}
    for i in np.flatnonzero(fail.any(1)):
        idx = np.flatnonzero(fail[i])
        key = idx.tobytes()
        r = cache.get(key)
        if r is None:
            r = cache[key] = bool(split(inf, set(idx.tolist())))
        out[i] = r
    return out


def main(worker, nworkers, samples=1000000):
    e3d = {x["cluster"]: x for f in glob.glob("results/e3d_w*.json") for x in json.load(open(f))}
    out, t0 = [], time.time()
    for k, c, inf, acts in clusters():
        if (k - 1) % nworkers != worker:
            continue
        by = {a[0]: a for a in acts}
        crn = CRN32(600000 + k, samples)
        s0 = indicators(crn, inf)
        rec = {"cluster": k, "p0": float(s0.mean()), "budgets": {}}
        for B, v in e3d[k]["budgets"].items():
            plan = v["vals"]["naive"]["plan"]
            s1 = indicators(crn, apply_plan(inf, [by[a] for a in plan]))
            b, cc = int((s0 & ~s1).sum()), int((s1 & ~s0).sum())
            z = (cc - b) / np.sqrt(b + cc) if b + cc else 0.0
            rec["budgets"][B] = {"p": float(s1.mean()), "only_none": b, "only_naive": cc, "z": float(z), "plan": plan}
            print(f"кластер {k} B={B}: p0 {1e3 * s0.mean():.4f} p {1e3 * s1.mean():.4f} лише без {b} лише naive {cc} z {z:.1f}", flush=True)
        out.append(rec)
        json.dump(out, open(f"results/e3i_w{worker}.json", "w"), indent=1)
        print(f"  {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
