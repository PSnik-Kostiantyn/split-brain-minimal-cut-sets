import glob, json
import numpy as np
import scipy
from scipy.stats import wilcoxon, norm

S = ["random", "naive", "central", "birnbaum", "fv", "static", "greedy", "best_R"]
CON = [("greedy", "fv"), ("best_R", "greedy"), ("best_R", "fv"), ("birnbaum", "fv"),
       ("fv", "random"), ("naive", "random"), ("central", "random")]
print("scipy", scipy.__version__)
for fam in ("small", "alt"):
    recs = sorted([r for f in glob.glob(f"results/e3m_{fam}_w*.json") for r in json.load(open(f))], key=lambda r: r["cluster"])
    rng = np.random.default_rng(5)
    keys = lambda s: [f"rand{i}" for i in range(20)] if s == "random" else [s]
    print(f"=== {fam}: {len(recs)} clusters")
    ntests = 0
    for B in "246":
        none = np.array([r["budgets"][B]["none"]["hits"] for r in recs], float)
        ok = none > 0
        H = {s: np.array([np.mean([r["budgets"][B][k]["hits"] for k in keys(s)]) for r in recs]) for s in S}
        if B != "2":
            m = {s: sum(np.mean([abs(r["budgets"][B][k]["d_best"]) <= 2 * r["budgets"][B][k]["se_best"] for k in keys(s)])
                        for r, o in zip(recs, ok) if o) for s in S}
            print(f" B={B} matches among {ok.sum()} clusters with splits: " + ", ".join(f"{s} {v:.1f}" for s, v in m.items()))
        idx = rng.integers(0, len(recs), (10000, len(recs)))
        for a, b in CON:
            d = (H[a][idx].sum(1) - H[b][idx].sum(1)) / none[idx].sum(1)
            pt = (H[a].sum() - H[b].sum()) / none.sum()
            same = sum(1 for r in recs if np.isclose(H[a][recs.index(r)], H[b][recs.index(r)]))
            ra, rb = H[a][ok] / none[ok], H[b][ok] / none[ok]
            nz = int((~np.isclose(ra, rb)).sum())
            w = wilcoxon(ra, rb) if nz else None
            meth = getattr(w, "method", "?") if w else "-"
            print(f"  B={B} {a}-{b}: {100*pt:+.2f} pp [{100*np.percentile(d,2.5):+.2f}, {100*np.percentile(d,97.5):+.2f}]"
                  f"  equal in {same} clusters, nonzero pairs {nz}, wilcoxon p {w.pvalue if w else float('nan'):.3g}")
        for s in S:
            ntests += len(recs) * (20 if s == "random" else 1)
    print(f" harm tests (one-sided z>3) in this family: {ntests}, expected false flags {ntests * norm.sf(3):.1f}")
