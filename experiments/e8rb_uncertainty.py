import itertools
import json
import os

import numpy as np

import infra
from e8r_scada import Q, build, q_class, to_infra

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BUDGETS = (2, 3, 4)
N_SAMPLES = 10000


def unit_class(c, inf, j):
    kind, key = inf.units[j]
    if kind in ("edge", "channel", "server", "power"):
        return q_class(c, kind, key)
    return None


def actions(c, inf):
    out = []
    for kind, key in list(inf.units):
        if kind == "channel":
            out.append(("dup channel", key, 3))
        if kind == "server" and key[0] >= 2 and key[1] == "sw":
            out.append(("dual feed", key, 1))
    return out


def apply(c, inf, plan, beta):
    x = inf.copy()
    cls = [unit_class(c, inf, j) for j in range(len(inf.units))]
    mult = [1.0] * len(inf.units)
    for kind, key, _ in plan:
        if kind == "dup channel":
            c1 = x.unit("channel", key)
            src = cls[c1]
            c2 = x.add_unit("channel2", key, 0.0)
            cls.append(src); mult.append(1.0 - beta)
            mult[c1] = 1.0 - beta
            groups_new = [(c1, c2)]
            if beta > 0:
                cc = x.add_unit("ccf_channel", key, 0.0)
                cls.append(src); mult.append(beta)
                groups_new.append((cc,))
            for gs in x.edge_groups:
                for k, grp in enumerate(list(gs)):
                    if grp == (c1,):
                        gs[k] = (c1, c2)
                        if beta > 0:
                            gs.append((cc,))
        else:
            s = x.unit("server", key)
            src = "power_ps" if key[0] >= 2 else "power"
            f2 = x.add_unit("power2", key, 0.0)
            cls.append(src); mult.append(1.0 - beta)
            if beta > 0:
                cc = x.add_unit("ccf_power", key, 0.0)
                cls.append(src); mult.append(beta)
            for gs in x.node_groups:
                if (s,) in gs:
                    for k, grp in enumerate(list(gs)):
                        if len(grp) == 1 and x.units[grp[0]][0] == "power":
                            gs[k] = (grp[0], f2)
                    if beta > 0:
                        gs.append((cc,))
    return x, cls, mult


def feasible(acts, B):
    out = [()]
    for k in range(1, len(acts) + 1):
        for combo in itertools.combinations(acts, k):
            if sum(a[2] for a in combo) <= B:
                out.append(combo)
    return out


def risk_vec(mcs, cls, mult, qdict_samples):
    n = len(next(iter(qdict_samples.values())))
    r = np.zeros(n)
    for s in mcs:
        p = np.ones(n)
        for j in s:
            p = p * qdict_samples[cls[j]] * mult[j]
        r += p
    return r


def main():
    c = build()
    inf = to_infra(c)
    acts = actions(c, inf)
    plans = feasible(acts, max(BUDGETS))
    print(f"заходів {len(acts)}, допустимих планів до бюджету {max(BUDGETS)}: {len(plans)}")
    nominal = {k: np.array([v]) for k, v in Q.items()}
    out = {"beta": {}, "uncertainty": {}}

    leased = ("dup channel", (0, 1), 3)
    for beta in (0.0, 0.01, 0.05, 0.1, 0.2):
        rows = {}
        cache = {}
        for p in plans:
            x, cls, mult = apply(c, inf, p, beta)
            mcs = infra.minimal_cut_sets(x, K=3)
            cache[p] = (mcs, cls, mult)
        r = {p: float(risk_vec(*cache[p], nominal)[0]) for p in plans}
        r0 = r[()]
        for B in BUDGETS:
            ok = [p for p in plans if sum(a[2] for a in p) <= B]
            best = min(ok, key=lambda p: r[p])
            rows[B] = {"plan": [f"{a[0]} {a[1]}" for a in best], "risk": r[best], "of_initial": r[best] / r0}
        rows["leased_dup_only"] = r[(leased,)] / r0
        out["beta"][beta] = rows
        print(f"beta {beta}: R0 {r0:.3e}; " + "; ".join(
            f"B={B} {100 * rows[B]['of_initial']:.1f}% {rows[B]['plan']}" for B in BUDGETS)
            + f"; лише дубль орендованого каналу {100 * rows['leased_dup_only']:.1f}%")
        if beta == 0.0:
            base_cache = cache

    rng = np.random.default_rng(42)
    x0, cls0, mult0 = apply(c, inf, (), 0.0)
    mcs0 = base_cache[()][0]
    leased_idx = inf.unit("channel", (0, 1))
    pair_sets = [s for s in mcs0 if leased_idx in s]
    nominal_best = {}
    rnom = {p: float(risk_vec(*base_cache[p], nominal)[0]) for p in plans}
    for B in BUDGETS:
        ok = [p for p in plans if sum(a[2] for a in p) <= B]
        nominal_best[B] = min(ok, key=lambda p: rnom[p])
    for EF in (3, 10):
        sigma = np.log(EF) / 1.645
        qs = {k: v * np.exp(sigma * rng.standard_normal(N_SAMPLES)) for k, v in Q.items()}
        qs = {k: np.minimum(v, 0.5) for k, v in qs.items()}
        R = risk_vec(mcs0, cls0, mult0, qs)
        Rpair = risk_vec(pair_sets, cls0, mult0, qs)
        allr = {p: risk_vec(*base_cache[p], qs) for p in plans}
        res = {"R_p5": float(np.percentile(R, 5)), "R_p50": float(np.percentile(R, 50)),
               "R_p95": float(np.percentile(R, 95)), "share_pairs_over_90": float(np.mean(Rpair / R > 0.9))}
        for B in BUDGETS:
            ok = [p for p in plans if sum(a[2] for a in p) <= B]
            M = np.stack([allr[p] for p in ok])
            best_idx = np.argmin(M, axis=0)
            nb = ok.index(nominal_best[B])
            stays = np.mean(M[nb] <= M[best_idx] * (1 + 1e-9))
            regret = np.percentile(M[nb] / M[best_idx], 95)
            ratio = M[nb] / allr[()]
            res[f"B{B}"] = {"nominal_plan": [f"{a[0]} {a[1]}" for a in nominal_best[B]],
                            "stays_optimal": float(stays), "regret_p95": float(regret),
                            "of_initial_p5": float(np.percentile(ratio, 5)),
                            "of_initial_p50": float(np.percentile(ratio, 50)),
                            "of_initial_p95": float(np.percentile(ratio, 95))}
        out["uncertainty"][EF] = res
        print(f"EF {EF}: R p5 {res['R_p5']:.2e}, p50 {res['R_p50']:.2e}, p95 {res['R_p95']:.2e}; "
              f"пари з орендованим каналом >90% ризику у {100 * res['share_pairs_over_90']:.1f}% вибірок")
        for B in BUDGETS:
            b = res[f"B{B}"]
            print(f"   B={B} номінальний план {b['nominal_plan']}: лишається оптимальним у "
                  f"{100 * b['stays_optimal']:.1f}%, 95-й перцентиль відношення до найкращого {b['regret_p95']:.2f}, "
                  f"ризик від початкового p5/p50/p95 {100 * b['of_initial_p5']:.1f}/{100 * b['of_initial_p50']:.1f}/"
                  f"{100 * b['of_initial_p95']:.1f}%")
    json.dump(out, open(os.path.join(RES, "e8rb_uncertainty.json"), "w"), ensure_ascii=False, indent=1,
              default=str)


if __name__ == "__main__":
    main()
