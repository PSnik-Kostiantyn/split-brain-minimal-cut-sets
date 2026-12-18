import json, os
import numpy as np
import infra
from e8r_scada import RES, Q, build, to_infra
from e8rb_uncertainty import actions, apply, feasible, risk_vec
c = build(); inf = to_infra(c)
acts = actions(c, inf); plans = feasible(acts, 4)
nominal = {k: np.array([v]) for k, v in Q.items()}
out = {}
leased = ("dup channel", (0, 1), 3)
for beta in (0.0, 0.2, 0.3, 0.5):
    r = {}
    for p in plans:
        x, cls, mult = apply(c, inf, p, beta)
        r[p] = float(risk_vec(infra.minimal_cut_sets(x, K=3), cls, mult, nominal)[0])
    r0 = r[()]
    row = {}
    for B in (1, 2, 3, 4):
        ok = [p for p in plans if sum(a[2] for a in p) <= B]
        best = min(ok, key=lambda p: r[p])
        row[B] = [[str(a[1]) for a in best], r[best] / r0]
    row["carrier_only"] = r[(leased,)] / r0
    out[beta] = row
    print(beta, json.dumps(row), flush=True)
json.dump(out, open(os.path.join(RES, "e8rd_beta.json"), "w"), indent=1)
