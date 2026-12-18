import json, sys, time
from e3e_greedy_fix import clusters
from infra import minimal_cut_sets, risk_mcs
from e3b_baselines import apply_plan, feasible_plans, s_fv, take_in_order

SCALES = (1.0, 0.1, 0.01)
BUDGETS = (2, 4, 6)


def main(worker=0, nworkers=1, only=None, tag=None):
    out, t0 = [], time.time()
    tag = worker if tag is None else tag
    for k, c, inf, acts in clusters():
        if only is not None:
            if k not in only:
                continue
        elif (k - 1) % nworkers != worker:
            continue
        mc = {}

        def M(plan):
            key = tuple(sorted(a[0] for a in plan))
            if key not in mc:
                x = apply_plan(inf, plan)
                mc[key] = (minimal_cut_sets(x, K=3), x.q)
            return mc[key]

        rec = {"cluster": k, "scales": {}}
        for s in SCALES:
            def R(plan):
                m, q = M(plan)
                return risk_mcs(m, q * s)

            def greedy(B):
                plan, left, cur = [], B, R([])
                while True:
                    best = None
                    for a in acts:
                        if a in plan or a[1] > left:
                            continue
                        r = R(plan + [a]); gain = (cur - r) / a[1]
                        if gain > 1e-18 * s and (best is None or gain > best[0]):
                            best = (gain, a, r)
                    if best is None:
                        return plan
                    plan.append(best[1]); left -= best[1][1]; cur = best[2]

            x0 = inf.copy(); x0.q = x0.q * s
            mcs0 = M([])[0]
            base = R([])
            rs = {"R0": base, "budgets": {}}
            for B in BUDGETS:
                allp = feasible_plans(acts, B)
                st = take_in_order(sorted([a for a in acts if (base - R([a])) / a[1] > 1e-18 * s],
                                          key=lambda a: -(base - R([a])) / a[1]), B)
                plans = {"greedy": greedy(B), "fv": s_fv(x0, acts, B, mcs0, c), "static": st, "best_R": min(allp, key=R)}
                rs["budgets"][B] = {n: {"R": R(p), "plan": sorted(a[0] for a in p)} for n, p in plans.items()}
                print(f"кластер {k} s={s} B={B}: " + ", ".join(f"{n} {R(p)/base if base else 0:.4f}" for n, p in plans.items()), flush=True)
            rec["scales"][s] = rs
        out.append(rec)
        json.dump(out, open(f"results/e3k_w{tag}.json", "w"), indent=1)
        print(f"  {time.time()-t0:.0f} с", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3:
        main(only={int(x) for x in sys.argv[3].split(",")}, tag=sys.argv[4])
    else:
        main(int(sys.argv[1]), int(sys.argv[2]))
