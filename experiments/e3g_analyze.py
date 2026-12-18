import glob
import json

import numpy as np

e3c = {x["cluster"]: x for f in glob.glob("results/e3c_w*.json") for x in json.load(open(f))}
e3f = {x["cluster"]: x for f in glob.glob("results/e3f*_w*.json") for x in json.load(open(f))}
cl = sorted(set(e3c) & set(e3f))
S = ["naive", "fv", "static", "greedy"]
rng = np.random.default_rng(1)
print(f"кластерів у E3c {len(e3c)}, в E3f {len(e3f)}, разом {len(cl)}: {cl}")
print("вузлів", [e3c[k]["nodes"] for k in cl], "одиниць", [e3c[k]["units"] for k in cl])
out = {"clusters": cl}


def boot(num, den, n=10000):
    idx = rng.integers(0, len(num), (n, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return np.percentile(r, [2.5, 97.5])


for B in ["4", "6", "8"]:
    f = {s: {m: np.array([e3f[k]["budgets"][B][s][m] for k in cl]) for m in ("R", "p", "p_site")}
         for s in ["none"] + S}
    rc = {m: np.array([e3c[k]["budgets"][B]["random"][m] for k in cl]) for m in ("p", "p_site")}
    nc = {m: np.array([e3c[k]["budgets"][B]["none"][m] for k in cl]) for m in ("p", "p_site")}
    nplans = [e3c[k]["budgets"][B]["n_plans"] for k in cl]
    print(f"\nB={B}, планів {min(nplans)}-{max(nplans)}; none: сума R {f['none']['R'].sum():.4f}, p {f['none']['p'].sum():.4f}, p_site {f['none']['p_site'].sum():.4f}")
    res = {}
    for s in S:
        lo, hi = boot(f[s]["p"], f["none"]["p"])
        rr = f[s]["R"].sum() / f["none"]["R"].sum()
        rp = f[s]["p"].sum() / f["none"]["p"].sum()
        rs = f[s]["p_site"].sum() / f["none"]["p_site"].sum()
        pos = f["none"]["p"] > 0
        med = np.median(f[s]["p"][pos] / f["none"]["p"][pos])
        res[s] = dict(R=rr, p=rp, ci=[lo, hi], site=rs, med=med)
        print(f"  {s:7s} R {100*rr:5.1f}%  p {100*rp:5.1f}% [{100*lo:.1f}, {100*hi:.1f}]  p_site {100*rs:5.1f}%  медіана p {100*med:.1f}%")
    rr = rc["p"].sum() / nc["p"].sum()
    lo, hi = boot(rc["p"], nc["p"])
    rs = rc["p_site"].sum() / nc["p_site"].sum()
    res["random"] = dict(p=rr, ci=[lo, hi], site=rs)
    print(f"  random  (E3c, 10^5) p {100*rr:5.1f}% [{100*lo:.1f}, {100*hi:.1f}]  p_site {100*rs:5.1f}%")
    for a, b in [("greedy", "fv"), ("greedy", "static"), ("fv", "static")]:
        Ra, Rb, pa, pb = f[a]["R"], f[b]["R"], f[a]["p"], f[b]["p"]
        same = np.isclose(Ra, Rb, rtol=1e-9)
        err = 2 * np.sqrt((pa + pb) / 1e6)
        print(f"  {a} проти {b}: той самий R у {same.sum()}; за R краще {a} {(Ra < Rb - 1e-15).sum()}, {b} {(Rb < Ra - 1e-15).sum()}; "
              f"за p відрізняються понад похибку {(np.abs(pa - pb) > err).sum()} (з них {a} краще {((pb - pa) > err).sum()})")
        res[f"{a}_vs_{b}"] = dict(sameR=int(same.sum()), aR=int((Ra < Rb - 1e-15).sum()), bR=int((Rb < Ra - 1e-15).sum()),
                                  diff_p=int((np.abs(pa - pb) > err).sum()), a_p=int(((pb - pa) > err).sum()))
    worst = max(cl, key=lambda k: e3f[k]["budgets"][B]["greedy"]["R"] / max(min(e3f[k]["budgets"][B][s]["R"] for s in ("fv", "static")), 1e-300))
    g = e3f[worst]["budgets"][B]
    print(f"  найгірше greedy відносно fv/static: кластер {worst}, R greedy {g['greedy']['R']:.3e}, fv {g['fv']['R']:.3e}, static {g['static']['R']:.3e}")
    ratio = f["none"]["p"] / np.where(f["none"]["R"] > 0, f["none"]["R"], np.nan)
    print(f"  none p/R: медіана {np.nanmedian(ratio):.3f}, мін {np.nanmin(ratio):.3f}, макс {np.nanmax(ratio):.3f}")
    out[B] = res
json.dump(out, open("results/e3g_summary.json", "w"), indent=1, default=float)
