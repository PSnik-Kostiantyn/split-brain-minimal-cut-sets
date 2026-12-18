import json, os
import numpy as np
import infra
from e8r_scada import RES, Q, build, to_infra
from e8rb_uncertainty import actions, apply, feasible

N = 10000
c = build(); inf = to_infra(c)
acts = [a for a in actions(c, inf) if a[2] == 1]
plans = feasible(acts, 2)
cache = {}
for p in plans:
    x, cls, mult = apply(c, inf, p, 0.0)
    cache[p] = (infra.minimal_cut_sets(x, K=3), cls, mult, list(x.units))
ids = sorted({u for v in cache.values() for u in v[3]}, key=str)
out = {"plans": len(plans)}
rng = np.random.default_rng(43)
for EF in (3, 10):
    sig = np.log(EF) / 1.645
    z = {u: np.exp(sig * rng.standard_normal(N)) for u in ids}
    def risk(p, nominal=False):
        mcs, cls, mult, units = cache[p]
        r = np.zeros(1 if nominal else N)
        for s in mcs:
            pr = np.ones_like(r)
            for j in s:
                q = Q[cls[j]] * mult[j]
                pr = pr * (q if nominal else np.minimum(q * z[units[j]], 0.5))
            r += pr
        return r
    R = {p: risk(p) for p in plans}; Rn = {p: float(risk(p, True)[0]) for p in plans}
    res = {"R0_p5_p50_p95": [float(np.percentile(R[()], k)) for k in (5, 50, 95)]}
    for B in (1, 2):
        ok = [p for p in plans if sum(a[2] for a in p) <= B]
        M = np.stack([R[p] for p in ok]); nb = ok.index(min(ok, key=lambda p: Rn[p]))
        best = M.min(0); stays = float(np.mean(M[nb] <= best * (1 + 1e-9)))
        reg = M[nb] / best; ratio = M[nb] / R[()]
        bestratio = best / R[()]
        res[f"B{B}"] = {"nominal_plan": [str(a[1]) for a in ok[nb]], "stays": stays,
                        "regret_p50_p95": [float(np.percentile(reg, 50)), float(np.percentile(reg, 95))],
                        "nominal_of_initial_p5_p50_p95": [float(np.percentile(ratio, k)) for k in (5, 50, 95)],
                        "best_of_initial_p50": float(np.percentile(bestratio, 50))}
    out[EF] = res
    print(EF, json.dumps(res), flush=True)
json.dump(out, open(os.path.join(RES, "e8rc_unit_unc.json"), "w"), indent=1)
