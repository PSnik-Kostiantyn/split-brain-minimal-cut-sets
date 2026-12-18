import glob, json
import numpy as np
from scipy.stats import wilcoxon, norm

S = ["random", "naive", "central", "birnbaum", "fv", "static", "greedy", "best_R"]
NAMES = {"random": "Random", "naive": "Local rule", "central": "Centrality", "birnbaum": "Birnbaum",
         "fv": "Fussell–Vesely", "static": "Static ranking", "greedy": "Greedy", "best_R": "Exhaustive by (1)"}
CON = [("fv", "random"), ("naive", "random"), ("central", "random"), ("birnbaum", "fv"),
       ("greedy", "fv"), ("best_R", "greedy"), ("best_R", "fv")]
STRAT_KEYS = ["naive", "central", "fv", "birnbaum", "static", "greedy"] + [f"rand{i}" for i in range(20)]
keys = lambda s: [f"rand{i}" for i in range(20)] if s == "random" else [s]
tests = []
for fam in ("small", "alt"):
    recs = sorted([r for f in glob.glob(f"results/e3m_{fam}_w*.json") for r in json.load(open(f))], key=lambda r: r["cluster"])
    n = len(recs)
    idx = np.random.default_rng(2026).integers(0, n, (10000, n))
    print(f"=== {fam}: {n} clusters")
    for B in "246":
        none = np.array([r["budgets"][B]["none"]["hits"] for r in recs], float)
        ok = none > 0
        H = {s: np.array([np.mean([r["budgets"][B][k]["hits"] for k in keys(s)]) for r in recs]) for s in S}
        print(f"--- B={B}")
        for s in S:
            rs = H[s][idx].sum(1) / none[idx].sum(1)
            med = np.median(H[s][ok] / none[ok])
            m = sum(np.mean([abs(r["budgets"][B][k]["d_best"]) <= 2 * r["budgets"][B][k]["se_best"] for k in keys(s)])
                    for r, o in zip(recs, ok) if o)
            harm = sum(1 for r in recs for k in keys(s) if r["budgets"][B][k]["d_none"] > 3 * r["budgets"][B][k]["se_none"] > 0)
            print(f"  {NAMES[s]:18s} sum {100*H[s].sum()/none.sum():5.1f}% [{100*np.percentile(rs,2.5):.1f}, {100*np.percentile(rs,97.5):.1f}]"
                  f" median {100*med:5.1f}% match {m:.1f}/{ok.sum()} harm {harm}")
        for a, b in CON:
            d = (H[a][idx].sum(1) - H[b][idx].sum(1)) / none[idx].sum(1)
            pt = (H[a].sum() - H[b].sum()) / none.sum()
            ra, rb = H[a][ok] / none[ok], H[b][ok] / none[ok]
            nz = int((~np.isclose(ra, rb)).sum())
            p = wilcoxon(ra, rb).pvalue if nz else 1.0
            tests.append((f"{fam} B={B} {a} vs {b}", p, nz))
            print(f"  {a}-{b}: {100*pt:+.2f} pp [{100*np.percentile(d,2.5):+.2f}, {100*np.percentile(d,97.5):+.2f}] nonzero pairs {nz}, p {p:.3g}")
        only_top = sum(1 for r, o in zip(recs, ok) if o and
                       r["budgets"][B][r["budgets"][B]["best"]]["hits"] < min(r["budgets"][B][k]["hits"] for k in STRAT_KEYS)
                       and not str(r["budgets"][B]["best"]).startswith("rand") and r["budgets"][B]["best"] not in STRAT_KEYS)
        print(f"  reference strictly better than every strategy and random plan, found only among best_R/topR: {only_top}/{ok.sum()}")
    if fam == "alt":
        none6 = np.array([r["budgets"]["6"]["none"]["hits"] for r in recs], float)
        top2 = np.argsort(-none6)[:2]
        keep = np.setdiff1d(np.arange(n), top2)
        print(f"  alt B=6 without clusters {[recs[i]['cluster'] for i in top2]} ({100*none6[top2].sum()/none6.sum():.1f}% of risk):")
        for s in S:
            h = np.array([np.mean([recs[i]["budgets"]["6"][k]["hits"] for k in keys(s)]) for i in keep])
            print(f"    {NAMES[s]:18s} {100*h.sum()/none6[keep].sum():.1f}%")
m = len(tests)
order = np.argsort([t[1] for t in tests]); adj = np.empty(m); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1, (m - rank) * tests[i][1])); adj[i] = run
print(f"=== Holm over {m} pre-defined tests")
for (lab, p, nz), pa in zip(tests, adj):
    print(f"  {lab}: nonzero {nz}, p {p:.2g}, Holm {pa:.2g}")
