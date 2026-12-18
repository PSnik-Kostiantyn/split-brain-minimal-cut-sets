import json
import random
import sys
from multiprocessing import Pool

import numpy as np
from sklearn.linear_model import LogisticRegression

from core import (Unit, apply_failures, channel_units, edge_units, generate, islands,
                  power_units, server_units, valid_cluster)
from mcs import distance, risk
from mcs_fast import minimal_cut_sets

STEP = 5
T_EP = 4 * 3600
H = 300
Q_FAIL = 0.6
LEAD_MIN = 30
NOISE = {"edge": 0.15, "channel": 0.10, "server": 0.10, "power": 0.03}
RATE_GRAD = {"edge": 1 / 12000, "channel": 1 / 10000, "server": 1 / 20000, "power": 1 / 8000}
DEG_DUR = (60, 600)
RATE_ABR = {"edge": 1 / 30000, "channel": 1 / 30000, "server": 1 / 40000, "power": 0}


def make_cluster(rng):
    while True:
        c = generate(rng, n_dc=(3, 3), srv_per_dc=(3, 3), inst_per_srv=(2, 4),
                     deg_in=4, deg_out=1.0, feeds_per_dc=2)
        if valid_cluster(c):
            return c


def simulate(seed):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    c = make_cluster(rng)
    units = edge_units(c) + channel_units(c) + server_units(c) + power_units(c)
    m = len(units)
    state = ["ok"] * m
    level = np.zeros(m)
    dur = np.zeros(m)
    will_fail = [False] * m
    repair_at = np.zeros(m)
    out = {"split": [], "obs": [], "failed": [], "fail_soon": []}
    fail_times = [[] for _ in range(m)]
    for t in range(T_EP):
        for j, u in enumerate(units):
            k = u.kind
            if state[j] == "ok":
                if rng.random() < RATE_ABR[k]:
                    state[j] = "fail"
                    repair_at[j] = t + rng.uniform(300, 1200)
                    fail_times[j].append(t)
                elif rng.random() < RATE_GRAD[k]:
                    state[j] = "deg"
                    if k == "power":
                        dur[j] = rng.uniform(300, 900)
                        outage = rng.uniform(60, 1800)
                        will_fail[j] = outage > dur[j]
                    else:
                        dur[j] = rng.uniform(*DEG_DUR)
                        will_fail[j] = rng.random() < Q_FAIL
            elif state[j] == "deg":
                level[j] = min(1.0, level[j] + 1.0 / dur[j])
                if level[j] >= 1.0:
                    if will_fail[j]:
                        state[j] = "fail"
                        repair_at[j] = t + rng.uniform(300, 1200)
                        fail_times[j].append(t)
                    else:
                        state[j] = "rec"
                elif k == "power" and not will_fail[j] and rng.random() < 1 / 120:
                    state[j] = "rec"
            elif state[j] == "rec":
                level[j] = max(0.0, level[j] - 2.0 / max(dur[j], 1))
                if level[j] <= 0:
                    state[j] = "ok"
            elif state[j] == "fail" and t >= repair_at[j]:
                state[j] = "ok"
                level[j] = 0.0
        if t % STEP == 0:
            failed = [j for j in range(m) if state[j] == "fail"]
            g = apply_failures(c.g, [units[j] for j in failed])
            out["split"].append(islands(g) >= 2)
            obs = np.array([level[j] + nrng.normal(0, NOISE[units[j].kind]) for j in range(m)])
            out["obs"].append(obs)
            out["failed"].append(failed)
    for i in range(len(out["obs"])):
        t = i * STEP
        out["fail_soon"].append([any(t < ft <= t + H for ft in fail_times[j]) for j in range(m)])
    return c, units, out


def features(obs_hist, i):
    a = 0.3
    lo = max(0, i - 30)
    e = obs_hist[lo]
    hist = []
    for k in range(lo, i + 1):
        e = a * obs_hist[k] + (1 - a) * e
        hist.append(e)
    back = hist[-13] if len(hist) >= 13 else hist[0]
    return np.stack([hist[-1], hist[-1] - back], axis=1)


KINDS = ("edge", "channel", "server", "power")


def train(seeds):
    X = {k: [] for k in KINDS}
    Y = {k: [] for k in KINDS}
    for s in seeds:
        c, units, out = simulate(s)
        obs = out["obs"]
        for i in range(10, len(obs), 3):
            f = features(obs, i)
            failed = set(out["failed"][i])
            for j, u in enumerate(units):
                if j in failed:
                    continue
                X[u.kind].append(f[j])
                Y[u.kind].append(out["fail_soon"][i][j])
    models = {}
    pooled = LogisticRegression(max_iter=500).fit(
        np.concatenate([np.array(X[k]) for k in KINDS if X[k]]),
        np.concatenate([np.array(Y[k]) for k in KINDS if Y[k]]))
    for k in KINDS:
        y = np.array(Y[k])
        if y.sum() >= 20:
            models[k] = LogisticRegression(max_iter=500).fit(np.array(X[k]), y)
        else:
            models[k] = pooled
        print(f"  {k}: прикладів {len(y)}, позитивних {int(y.sum())}"
              f"{'' if models[k] is not pooled else ' (спільна модель)'}", flush=True)
    return models


def evaluate_episode(args):
    seed, models = args
    c, units, out = simulate(seed)
    obs = out["obs"]
    n = len(obs)
    scores = {"M1": np.zeros(n), "M2": np.zeros(n), "M3": np.zeros(n), "M4": np.zeros(n)}
    cache = {}
    for i in range(n):
        failed = frozenset(out["failed"][i])
        if out["split"][i]:
            for k in scores:
                scores[k][i] = np.nan
            continue
        if failed not in cache:
            g = apply_failures(c.g, [units[j] for j in failed])
            alive, au = [], []
            for j in range(len(units)):
                if j in failed:
                    continue
                r = _restrict(units[j], g)
                if r is not None:
                    alive.append(j)
                    au.append(r)
            all_mcs = minimal_cut_sets(g, au, K=3)
            ed = [k for k, u in enumerate(au) if u.kind == "edge"]
            edge_mcs = minimal_cut_sets(g, [au[k] for k in ed], K=3)
            edge_mcs = [tuple(ed[x] for x in s) for s in edge_mcs]
            cache[failed] = (alive, all_mcs, edge_mcs)
        alive, all_mcs, edge_mcs = cache[failed]
        f = features(obs, i)
        p = np.zeros(len(units))
        for kind in KINDS:
            js = [j for j in alive if units[j].kind == kind]
            if js:
                p[js] = models[kind].predict_proba(f[js])[:, 1]
        pa = p[alive]
        scores["M1"][i] = 1.0 / distance(all_mcs)
        scores["M2"][i] = pa.max() if len(pa) else 0.0
        scores["M3"][i] = risk(all_mcs, pa)[0]
        scores["M4"][i] = risk(edge_mcs, pa)[0]
    return {"split": out["split"], "scores": {k: v.tolist() for k, v in scores.items()}}


def _restrict(u, g):
    edges = frozenset(e for e in u.edges if g.has_edge(*tuple(e)))
    nodes = frozenset(v for v in u.nodes if g.has_node(v))
    if not edges and not nodes:
        return None
    return Unit(u.kind, u.key, edges, nodes)


def metrics(results, method, theta, horizon=H):
    warned, leads, events, false_alarms, hours = 0, [], 0, 0, 0.0
    on_t, ok_t = 0, 0
    for r in results:
        split = np.array(r["split"], bool)
        s = np.array(r["scores"][method], float)
        alarm = np.nan_to_num(s, nan=0.0) > theta
        hours += len(split) * STEP / 3600
        on_t += int((alarm & ~split).sum())
        ok_t += int((~split).sum())
        onsets = [i for i in range(1, len(split)) if split[i] and not split[i - 1]]
        for i in onsets:
            events += 1
            k = i - 1
            while k >= 0 and alarm[k] and not split[k]:
                k -= 1
            lead = (i - 1 - k) * STEP
            if lead >= LEAD_MIN:
                warned += 1
            leads.append(lead)
        i = 0
        while i < len(alarm):
            if alarm[i]:
                j = i
                while j < len(alarm) and alarm[j]:
                    j += 1
                if not split[j:j + horizon // STEP + 1].any():
                    false_alarms += 1
                i = j
            else:
                i += 1
    return {"events": events, "recall": warned / max(events, 1),
            "median_lead": float(np.median(leads)) if leads else 0.0,
            "fa_per_h": false_alarms / hours, "alarm_frac": on_t / max(ok_t, 1)}


if __name__ == "__main__":
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    print("навчання моделі p_u", flush=True)
    models = train(range(1000, 1000 + n_train))
    with Pool(8) as pool:
        results = pool.map(evaluate_episode, [(s, models) for s in range(n_test)])
    json.dump(results, open("results/e2_raw.json", "w"))
    total_events = sum(metrics([r], "M3", 1.0)["events"] for r in results)
    print(f"тестових епізодів {n_test} по {T_EP // 3600} год, подій СРК {total_events}")
    grids = {"M1": [0.4, 0.6, 0.9], "M2": [0.2, 0.4, 0.6, 0.8, 0.9],
             "M3": [0.05, 0.1, 0.2, 0.4, 0.6], "M4": [0.05, 0.1, 0.2, 0.4, 0.6]}
    for meth, grid in grids.items():
        for th in grid:
            r = metrics(results, meth, th)
            print(f"{meth} theta={th}: попереджено >= {LEAD_MIN} с {100 * r['recall']:.0f}%, "
                  f"медіана {r['median_lead']:.0f} с, хибних тривог {r['fa_per_h']:.2f}/год")
