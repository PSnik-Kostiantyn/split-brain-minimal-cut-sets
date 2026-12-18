import glob, json
import numpy as np

d = sorted((x for f in glob.glob("results/e3k_w*.json") for x in json.load(open(f))), key=lambda x: x["cluster"])
d = list({x["cluster"]: x for x in d}.values())
print(f"кластерів {len(d)}")
S = ("1.0", "0.1", "0.01")
N = ("greedy", "fv", "static", "best_R")
for B in ("2", "4", "6"):
    for s in S:
        R0 = np.array([x["scales"][s]["R0"] for x in d])
        row = []
        for n in N:
            R = np.array([x["scales"][s]["budgets"][B][n]["R"] for x in d])
            same = sum(x["scales"][s]["budgets"][B][n]["plan"] == x["scales"]["1.0"]["budgets"][B][n]["plan"] for x in d)
            hit = sum(np.isclose(x["scales"][s]["budgets"][B][n]["R"], x["scales"][s]["budgets"][B]["best_R"]["R"], rtol=1e-9, atol=0) for x in d)
            row.append(f"{n} {100 * R.sum() / R0.sum():.1f}% (план як при s=1: {same}, =best: {hit})")
        print(f"B={B} s={s}: " + "; ".join(row))
