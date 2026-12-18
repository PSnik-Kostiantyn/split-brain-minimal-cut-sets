import glob, json
import numpy as np
from scipy.stats import spearmanr
r = sorted([x for f in glob.glob('results/e3d_w*.json') for x in json.load(open(f))], key=lambda x: x['cluster'])
e3b = {x['cluster']: x for f in glob.glob('results/e3b_w*.json') for x in json.load(open(f))}
print('кластерів', len(r))
rng = np.random.default_rng(0)
IDX = rng.integers(0, len(r), (2000, len(r)))
e3j = {x['cluster']: x for f in glob.glob('results/e3j_w*.json') for x in json.load(open(f))}
S = ["naive", "fv", "static", "greedy", "best_R", "mc_opt"]
out = {}
for B in ("2", "4", "6"):
    print(f"\n=== B={B}")
    for key in ("p", "p_site"):
        none = np.array([x['budgets'][B]['vals']['none'][key] for x in r])
        best = np.array([min(v[key] for v in x['budgets'][B]['vals'].values()) for x in r])
        rand = np.array([e3b[x['cluster']]['budgets'][B]['random'][key] for x in r])
        rows = {"random(E3b)": rand}
        for s in S:
            rows[s] = np.array([x['budgets'][B]['vals'][s][key] for x in r])
        if key == "p" and len(e3j) == len(r):
            rows["central(E3j)"] = np.array([e3j[x['cluster']]['budgets'][B]['p'] for x in r])
        rows["best_found"] = best
        nz = none > 0
        print(f"  [{key}] none sum {none.sum()*1e3:.2f}e-3, кластерів з none>0: {nz.sum()}")
        for s, v in rows.items():
            ratio = v.sum() / none.sum()
            bs = [v[i].sum() / none[i].sum() for i in IDX]
            pc = v[nz] / none[nz]
            med = np.median(pc)
            bm = [np.median(pc[i % len(pc)]) for i in IDX]
            se = 2 * np.sqrt(np.maximum(v, 1e-12) / 1e6)
            match = int(np.sum(v - best <= se))
            reg = (v.sum() - best.sum()) / none.sum()
            out.setdefault(B, {}).setdefault(key, {})[s] = dict(ratio=ratio, ci=list(np.percentile(bs, [2.5, 97.5])), median=med,
                    med_ci=list(np.percentile(bm, [2.5, 97.5])), match=match, regret_pp=100 * reg)
            print(f"    {s:12s} {100*ratio:5.1f}% [{100*np.percentile(bs,2.5):.1f},{100*np.percentile(bs,97.5):.1f}]  медіана {100*med:5.1f}% [{100*np.percentile(bm,2.5):.1f},{100*np.percentile(bm,97.5):.1f}]  = найкращому {match}/30  надлишок {100*reg:+.2f} п.п.")
    from collections import Counter
    print("  найкращий план походить з:", Counter(x['budgets'][B]['best'] for x in r))
    rho = []
    for x in r:
        vals = x['budgets'][B]['vals']
        R = [v['R'] for v in vals.values()]; P = [v['p'] for v in vals.values()]
        if len(set(R)) > 2: rho.append(spearmanr(R, P).correlation)
    print(f"  Спірмен R vs MC по кандидатах: медіана {np.median(rho):.2f}, мін {np.min(rho):.2f}")
t = [x['truncation'] for x in r]
R3 = np.array([x['R3'] for x in t]); R4 = np.array([x['R4'] for x in t]); MC = np.array([x['mc'] for x in t])
print("\nобрізання: (R4-R3)/R4 медіана {:.4f}, макс {:.4f}".format(np.median((R4-R3)/np.maximum(R4,1e-30)), np.max((R4-R3)/np.maximum(R4,1e-30))))
print("MC/R3: медіана {:.3f}, мін {:.3f}, макс {:.3f}; кластерів MC>R3: {}".format(np.median(MC[R3>0]/R3[R3>0]), np.min(MC[R3>0]/R3[R3>0]), np.max(MC[R3>0]/R3[R3>0]), int(np.sum(MC>R3))))
for x in r:
    tt = x['truncation']
    if tt['mc'] > tt['R3'] or tt['R3'] == 0: print('  ', x['cluster'], tt)
print("сума R3 {:.4e}, R4 {:.4e}, MC {:.4e}".format(R3.sum(), R4.sum(), MC.sum()))
json.dump(out, open('results/e3d_summary.json', 'w'), indent=1)
