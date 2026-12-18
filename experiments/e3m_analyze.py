import glob
import json

import numpy as np
from scipy.stats import wilcoxon

STRATS = ["random", "naive", "central", "birnbaum", "fv", "static", "greedy", "best_R"]
NAMES = {"random": "Random", "naive": "Local rule", "central": "Centrality", "birnbaum": "Birnbaum",
         "fv": "Fussell–Vesely", "static": "Static ranking", "greedy": "Greedy", "best_R": "Exhaustive by (1)"}
PAIRS = [("greedy", "fv"), ("greedy", "best_R"), ("fv", "birnbaum"), ("naive", "random"),
         ("central", "random"), ("fv", "random")]


def load(fam):
    recs = [r for f in sorted(glob.glob(f"results/e3m_{fam}_w*.json")) for r in json.load(open(f))]
    return sorted(recs, key=lambda r: r["cluster"])


def boot(num, den, rng, n=10000):
    idx = rng.integers(0, len(num), size=(n, len(num)))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return np.percentile(r, [2.5, 97.5])


def main():
    rng = np.random.default_rng(1)
    pvals, plabels = [], []
    lines = []
    for fam in ("small", "alt"):
        recs = load(fam)
        if not recs:
            continue
        lines.append(f"=== family {fam}: {len(recs)} clusters, nodes {min(r['nodes'] for r in recs)}–"
                     f"{max(r['nodes'] for r in recs)}, units {min(r['units'] for r in recs)}–{max(r['units'] for r in recs)}")
        for B in ("2", "4", "6"):
            none = np.array([r["budgets"][B]["none"]["hits"] for r in recs], float)
            lines.append(f"--- B={B}: no measures {int(none.sum())} splits in {len(recs)}e6 samples")
            per = {}
            for s in STRATS:
                if s == "random":
                    h = np.array([np.mean([r["budgets"][B][f"rand{i}"]["hits"] for i in range(20)]) for r in recs])
                    harm = sum(1 for r in recs for i in range(20)
                               if r["budgets"][B][f"rand{i}"]["d_none"] > 3 * r["budgets"][B][f"rand{i}"]["se_none"] > 0)
                    match = sum(1 for r in recs if any(abs(r["budgets"][B][f"rand{i}"]["d_best"])
                                                      <= 2 * r["budgets"][B][f"rand{i}"]["se_best"] for i in range(20)))
                    harm_s, match_s = f"{harm}/{20 * len(recs)} plans", f"any draw {match}"
                else:
                    h = np.array([r["budgets"][B][s]["hits"] for r in recs], float)
                    harm = sum(1 for r in recs if r["budgets"][B][s]["d_none"] > 3 * r["budgets"][B][s]["se_none"] > 0)
                    match = sum(1 for r in recs if abs(r["budgets"][B][s]["d_best"]) <= 2 * r["budgets"][B][s]["se_best"])
                    harm_s, match_s = f"{harm}", f"{match}"
                ok = none > 0
                ratio = h[ok] / none[ok]
                per[s] = (h, ratio)
                lo, hi = boot(h, none, rng)
                lines.append(f"  {NAMES[s]:18s} sum {100 * h.sum() / none.sum():5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
                             f"  median {100 * np.median(ratio):5.1f}%  match {match_s:>10s}  harm {harm_s}")
            for a, b in PAIRS:
                d = per[a][1] - per[b][1]
                if np.allclose(d, 0):
                    lines.append(f"  {a} vs {b}: identical")
                    continue
                p = wilcoxon(per[a][1], per[b][1]).pvalue
                pvals.append(p)
                plabels.append(f"{fam} B={B} {a} vs {b} (median diff {100 * np.median(d):+.1f} pp)")
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    lines.append("=== Wilcoxon signed-rank on per-cluster ratios, Holm-adjusted")
    for lab, p, pa in zip(plabels, pvals, adj):
        lines.append(f"  {lab}: p {p:.2g}, Holm {pa:.2g}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
