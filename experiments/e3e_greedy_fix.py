import itertools, json, random, time
import numpy as np
from core import generate, valid_cluster
from infra import actions, from_cluster, minimal_cut_sets, risk_mcs
from e3b_baselines import apply_plan, feasible_plans, s_fv

BUDGETS = (2, 4, 6)


def clusters(n=30, seed=7):
    rng = random.Random(seed)
    done = 0
    while done < n:
        c = generate(rng, n_dc=(3, 3), srv_per_dc=(2, 2), inst_per_srv=(2, 3), p_in=0.6, p_out=0.1)
        if not valid_cluster(c):
            continue
        done += 1
        inf = from_cluster(c)
        acts = actions(inf)
        rng.shuffle(list(acts))
        yield done, c, inf, acts


def main():
    out, t0 = [], time.time()
    for k, c, inf, acts in clusters():
        cache = {}

        def R(plan):
            key = tuple(sorted(a[0] for a in plan))
            if key not in cache:
                x = apply_plan(inf, plan)
                cache[key] = risk_mcs(minimal_cut_sets(x, K=3), x.q)
            return cache[key]

        def greedy(start, B, per_cost=True):
            plan = list(start)
            left = B - sum(a[1] for a in plan)
            cur = R(plan)
            while True:
                best = None
                for a in acts:
                    if a in plan or a[1] > left:
                        continue
                    r = R(plan + [a])
                    g = (cur - r) / (a[1] if per_cost else 1)
                    if g > 1e-15 and (best is None or g > best[0]):
                        best = (g, a, r)
                if best is None:
                    return plan
                plan.append(best[1]); left -= best[1][1]; cur = best[2]

        mcs = minimal_cut_sets(inf, K=3)
        rec = {"cluster": k, "R0": R([]), "budgets": {}}
        for B in BUDGETS:
            allp = feasible_plans(acts, B)
            best = min(allp, key=R)
            g = greedy([], B)
            singles = [[a] for a in acts if a[1] <= B]
            single_best = min(singles, key=R) if singles else []
            pairs = [list(p) for p in itertools.combinations(acts, 2) if p[0][1] + p[1][1] <= B]
            s1 = min([greedy(s, B) for s in singles] + [g], key=R)
            s2 = min([greedy(p, B) for p in pairs] + [s1], key=R)
            plans = {"greedy": g, "greedy_abs": greedy([], B, False), "khuller": min([g, single_best], key=R),
                     "seed1": s1, "seed2": s2, "fv": s_fv(inf, acts, B, mcs, c), "best_R": best}
            rec["budgets"][B] = {n: {"R": R(p), "plan": sorted(a[0] for a in p)} for n, p in plans.items()}
            print(f"кластер {k} B={B}: " + ", ".join(f"{n} {1e3 * R(p):.3f}" for n, p in plans.items()), flush=True)
        out.append(rec)
        json.dump(out, open("results/e3e_greedy_fix.json", "w"), ensure_ascii=False, indent=1)
    print(f"{time.time() - t0:.0f} с")
    names = ["greedy", "greedy_abs", "khuller", "seed1", "seed2", "fv", "best_R"]
    R0 = sum(r["R0"] for r in out)
    for B in BUDGETS:
        line = []
        for n in names:
            s = sum(r["budgets"][B][n]["R"] for r in out)
            m = sum(abs(r["budgets"][B][n]["R"] - r["budgets"][B]["best_R"]["R"]) <= 1e-12 + 1e-9 * r["budgets"][B]["best_R"]["R"] for r in out)
            line.append(f"{n} {100 * s / R0:.1f}% ({m}/30 = best_R)")
        print(f"B={B}: " + "; ".join(line))


if __name__ == "__main__":
    main()
