import glob, json, sys
import numpy as np
fam = sys.argv[1]
recs = sorted([r for f in sorted(glob.glob(f"results/e3m_{fam}_w*.json")) for r in json.load(open(f))], key=lambda r: r["cluster"])
S = ["random", "naive", "central", "birnbaum", "fv", "static", "greedy", "best_R"]
rng = np.random.default_rng(1)
print(fam, len(recs), "clusters")
for s in S:
    row = [s]
    for B in "246":
        none = np.array([r["budgets"][B]["none"]["hits"] for r in recs], float)
        keys = [f"rand{i}" for i in range(20)] if s == "random" else [s]
        h = np.array([np.mean([r["budgets"][B][k]["hits"] for k in keys]) for r in recs])
        row.append(f"{100*h.sum()/none.sum():.1f}")
        if B == "6":
            idx = rng.integers(0, len(recs), (10000, len(recs)))
            bs = h[idx].sum(1) / none[idx].sum(1)
            row.append(f"[{100*np.percentile(bs,2.5):.1f}, {100*np.percentile(bs,97.5):.1f}]")
            ok = none > 0
            row.append(f"med {100*np.median(h[ok]/none[ok]):.1f}")
    for B in "46":
        m = [np.mean([abs(r["budgets"][B][k]["d_best"]) <= 2*r["budgets"][B][k]["se_best"] for k in keys]) for r in recs]
        row.append(f"match{B} {sum(m):.1f}")
    for B in "246":
        hm = sum(r["budgets"][B][k]["d_none"] > 3*r["budgets"][B][k]["se_none"] > 0 for r in recs for k in keys)
        row.append(f"harm{B} {hm}")
    print("  ".join(row))
none = np.array([r["budgets"]["2"]["none"]["hits"] for r in recs])
print("nodes", min(r["nodes"] for r in recs), max(r["nodes"] for r in recs), "units", min(r["units"] for r in recs), max(r["units"] for r in recs), "zero-split clusters", int((none==0).sum()), "max share", round(none.max()/none.sum(),3), "plans", [ (min(r['budgets'][B]['n_plans'] for r in recs), max(r['budgets'][B]['n_plans'] for r in recs)) for B in '246'])
