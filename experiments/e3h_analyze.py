import glob
import json

import numpy as np

d = sorted((x for f in glob.glob("results/e3h_w*.json") for x in json.load(open(f))), key=lambda x: x["cluster"])
print(f"кластерів {len(d)}")
R0 = np.array([x["R0"] for x in d])
p0 = np.array([x["p0"] for x in d])
for B in ("2", "4", "6"):
    R = np.array([x["central"][B]["R"] for x in d])
    p = np.array([x["central"][B]["p"] for x in d])
    worse = int(np.sum(p > p0 + 2 * np.sqrt((p + p0) / 1e5)))
    print(f"central B={B}: R {100 * R.sum() / R0.sum():.1f}%  p {100 * p.sum() / p0.sum():.1f}%  "
          f"p вище none понад 2 ст. похибки (непарно) у {worse}, R без змін у {int(np.sum(np.isclose(R, R0)))}")
for c in ("2", "5"):
    for B in ("2", "4", "6"):
        row = {n: np.array([x["costs"][c][B][n]["R"] for x in d]) for n in ("greedy", "fv", "static", "best_R")}
        best = row["best_R"]
        print(f"вартість каналу {c}, B={B}: " + ", ".join(
            f"{n} {100 * v.sum() / R0.sum():.1f}% (збіг з best_R {int(np.sum(np.isclose(v, best, rtol=1e-9, atol=1e-15)))})"
            for n, v in row.items()))
