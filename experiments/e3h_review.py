import json, sys, time
import networkx as nx
from e3e_greedy_fix import clusters
from infra import minimal_cut_sets, risk_mcs
from e3b_baselines import CRN, apply_plan, feasible_plans, s_fv, take_in_order

BUDGETS = (2, 4, 6)
COSTS = (2, 5)


def s_central(c, acts, B):
    g = c.g
    eb = nx.edge_betweenness_centrality(g)
    nb = nx.betweenness_centrality(g)

    def score(a):
        if a[3] == "channel":
            d1, d2 = a[4]
            s = sum(v for (x, y), v in eb.items() if {g.nodes[x]["dc"], g.nodes[y]["dc"]} == {d1, d2})
        else:
            s = sum(v for n, v in nb.items() if g.nodes[n]["srv"] == a[4])
        return s / a[1]

    return take_in_order(sorted(acts, key=lambda a: -score(a)), B)


def main(worker=0, nworkers=1):
    out, t0 = [], time.time()
    for k, c, inf, acts in clusters():
        if (k - 1) % nworkers != worker:
            continue
        cache = {}

        def R(plan):
            key = tuple(sorted(a[0] for a in plan))
            if key not in cache:
                x = apply_plan(inf, plan)
                cache[key] = risk_mcs(minimal_cut_sets(x, K=3), x.q)
            return cache[key]

        def greedy(acts_, B):
            plan, left, cur = [], B, R([])
            while True:
                best = None
                for a in acts_:
                    if a in plan or a[1] > left:
                        continue
                    r = R(plan + [a])
                    gain = (cur - r) / a[1]
                    if gain > 1e-15 and (best is None or gain > best[0]):
                        best = (gain, a, r)
                if best is None:
                    return plan
                plan.append(best[1]); left -= best[1][1]; cur = best[2]

        mcs = minimal_cut_sets(inf, K=3)
        crn = CRN(500000 + k, 100000)
        rec = {"cluster": k, "R0": R([]), "p0": crn.estimate(inf), "central": {}, "costs": {}}
        for B in BUDGETS:
            p = s_central(c, acts, B)
            rec["central"][B] = {"R": R(p), "p": crn.estimate(apply_plan(inf, p)), "plan": sorted(a[0] for a in p)}
        for cc in COSTS:
            acts_c = [(a[0], cc if a[3] == "channel" else a[1]) + tuple(a[2:]) for a in acts]
            rec["costs"][cc] = {}
            for B in BUDGETS:
                allp = feasible_plans(acts_c, B)
                base = R([])
                st = take_in_order(sorted([a for a in acts_c if (base - R([a])) / a[1] > 1e-15],
                                          key=lambda a: -(base - R([a])) / a[1]), B)
                plans = {"greedy": greedy(acts_c, B), "fv": s_fv(inf, acts_c, B, mcs, c), "static": st,
                         "best_R": min(allp, key=R)}
                rec["costs"][cc][B] = {n: {"R": R(p), "plan": sorted(a[0] for a in p)} for n, p in plans.items()}
                print(f"кластер {k} c={cc} B={B}: " + ", ".join(f"{n} {1e3 * R(p):.3f}" for n, p in plans.items()), flush=True)
        print(f"кластер {k} central: " + ", ".join(f"B={B} R {1e3 * v['R']:.3f} p {1e3 * v['p']:.3f}" for B, v in rec["central"].items())
              + f"; none R {1e3 * rec['R0']:.3f} p {1e3 * rec['p0']:.3f}; {time.time() - t0:.0f} с", flush=True)
        out.append(rec)
        json.dump(out, open(f"results/e3h_w{worker}.json", "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
