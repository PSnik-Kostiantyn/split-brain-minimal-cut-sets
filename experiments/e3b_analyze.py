import glob, json, sys
import numpy as np
r = sorted([x for f in glob.glob('results/e3b_w*.json') for x in json.load(open(f))], key=lambda x: x['cluster'])
S = ["random", "naive", "fv", "static", "greedy", "best_R", "mc_opt", "mc_opt_site"]
rng = np.random.default_rng(0)
out = {}
for B in ("2", "4", "6"):
    print(f"\n=== B={B}, кластерів {len(r)}")
    for key in ("p", "p_site"):
        none = np.array([x['budgets'][B]['none'][key] for x in r])
        print(f"  [{key}] сума none {none.sum()*1000:.2f}e-3")
        for s in S:
            v = np.array([x['budgets'][B][s][key] for x in r])
            ratio = v.sum() / none.sum()
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(r), len(r))
                bs.append(v[i].sum() / none[i].sum())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            ref = np.array([x['budgets'][B]['mc_opt' if key == 'p' else 'mc_opt_site'][key] for x in r])
            reg = (v.sum() - ref.sum()) / none.sum()
            out.setdefault(B, {}).setdefault(key, {})[s] = dict(ratio=ratio, lo=lo, hi=hi, regret_pp=reg)
            print(f"    {s:12s} відношення {100*ratio:5.1f}% [{100*lo:.1f}, {100*hi:.1f}]  надлишок над mc_opt {100*reg:+.1f} п.п.")
    same = {}
    for a, b in (("fv", "static"), ("fv", "greedy"), ("static", "greedy"), ("greedy", "best_R"), ("best_R", "mc_opt"), ("greedy", "mc_opt"), ("fv", "best_R")):
        n = sum(sorted(x['budgets'][B][a]['plan']) == sorted(x['budgets'][B][b]['plan']) for x in r)
        same[f"{a}={b}"] = n
    print("  збіг планів:", same)
    out[B]["same"] = same
    worse = [(x['cluster'], x['budgets'][B]['greedy']['p'], x['budgets'][B]['best_R']['p']) for x in r
             if sorted(x['budgets'][B]['greedy']['plan']) != sorted(x['budgets'][B]['best_R']['plan'])]
    print("  greedy != best_R:", [(c, round(g*1000, 3), round(b*1000, 3)) for c, g, b in worse])
json.dump(out, open('results/e3b_summary.json', 'w'), indent=1)
