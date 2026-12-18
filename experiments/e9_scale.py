import json
import os
import pickle
import random
import signal
import sys
import time
from multiprocessing import Pool

import numpy as np

from core import apply_failures, channel_units, edge_units, power_units, server_units
from e2_early_warning import _restrict
from gnn_data import make
from infra import Q_DEFAULT
from mcs_fast import FastMCS

WORKERS = int(os.environ.get("E9_WORKERS", 3))
TIMEOUT = 900
RAW = "results/e9_raw.jsonl"
TRUTH = "results/e9_test_mcs.pkl"
RESTR = "results/e9_restricted.jsonl"
NEW_SIZES = {50: 8, 100: 8, 300: 4, 350: 2, 400: 2}
LIVE = {300: 2, 350: 1, 400: 1}
LIVE_TEST = 6
TEST_SEEDS = range(300000, 300040)
KS = (1, 2, 5, 10, 20, 30, 50)
KS_TIME = (5, 10, 20)


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def timed(fn, limit=TIMEOUT):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(limit)
    t = time.perf_counter()
    try:
        r = fn()
        return r, time.perf_counter() - t
    except Timeout:
        return None, None
    finally:
        signal.alarm(0)


def all_units(c):
    eu = edge_units(c)
    return eu, eu + channel_units(c) + server_units(c) + power_units(c)


def mass(mcs, q):
    return float(sum(np.prod([q[j] for j in s]) for s in mcs))


def minimal(sets):
    out = []
    for s in sorted(set(sets), key=lambda s: (len(s), s)):
        fs = frozenset(s)
        if not any(frozenset(o) <= fs for o in out):
            out.append(s)
    return out


def incremental(f, m3, u):
    cand = set()
    for M in m3:
        if u in M:
            cand.add(tuple(x for x in M if x != u))
        elif len(M) <= 2:
            cand.add(M)
    return minimal(R for R in cand if R and f.split(tuple(R) + (u,)))


def task(args):
    kind, N, seed, live = args
    if kind == "test":
        c = make(seed, 140, 260)
    elif kind == "e2f":
        c = make_e2f(seed, N)
    else:
        c = make(seed, round(0.95 * N), round(1.05 * N))
    eu, units = all_units(c)
    q = np.array([Q_DEFAULT[u.kind] for u in units])
    res = {"kind": kind, "N": N, "seed": seed, "n": c.g.number_of_nodes(), "E": c.g.number_of_edges(),
           "units": len(units)}
    m2, t2 = timed(lambda: FastMCS(c.g, units).enumerate(2))
    res["t2"], res["n2"] = t2, (len(m2) if m2 is not None else None)
    m3, t3 = timed(lambda: FastMCS(c.g, units).enumerate(3))
    res["t3"], res["n3"] = t3, (len(m3) if m3 is not None else None)
    if m3 is not None:
        res["mass3"] = mass(m3, q)
        res["mass_by_size"] = [mass([s for s in m3 if len(s) == k], q) for k in (1, 2, 3)]
    if live and m3 is not None:
        rng = random.Random(seed)
        single = {s[0] for s in m3 if len(s) == 1}
        crit = sorted({j for s in m3 if len(s) > 1 for j in s if j < len(eu)})
        u = rng.choice(crit or [j for j in range(len(eu)) if j not in single])
        t0 = time.perf_counter()
        g = apply_failures(c.g, [units[u]])
        alive, au = [], []
        for j in range(len(units)):
            if j == u:
                continue
            r = _restrict(units[j], g)
            if r is not None:
                alive.append(j)
                au.append(r)
        prep = time.perf_counter() - t0
        d3, td3 = timed(lambda: FastMCS(g, au).enumerate(3))
        d2, td2 = timed(lambda: FastMCS(g, au).enumerate(2))
        t0 = time.perf_counter()
        inc = incremental(FastMCS(c.g, units), m3, u)
        tinc = time.perf_counter() - t0
        res["live"] = {"unit": u, "prep": prep,
                       "t3": td3 + prep if td3 is not None else None, "n3": len(d3) if d3 is not None else None,
                       "t2": td2 + prep if td2 is not None else None, "n2": len(d2) if d2 is not None else None,
                       "t_inc2": tinc, "n_inc2": len(inc)}
        if d2 is not None:
            full2 = sorted(tuple(sorted(alive[x] for x in s)) for s in d2)
            res["live"]["inc2_match"] = full2 == sorted(tuple(sorted(s)) for s in inc)
    if kind == "test":
        res["mcs"] = m3
        res["n_edges_units"] = len(eu)
    return res


def make_e2f(seed, n_dc):
    from core import generate, valid_cluster
    rng = random.Random(seed)
    while True:
        c = generate(rng, n_dc=(n_dc, n_dc), srv_per_dc=(3, 3), inst_per_srv=(2, 4),
                     deg_in=4, deg_out=1.0, feeds_per_dc=2)
        if valid_cluster(c):
            return c


DENSE = "results/e9_dense.jsonl"
DENSE_SIZES = {40: 6, 60: 6, 80: 6, 120: 6, 150: 6, 50: 6, 100: 6, 90: 6, 110: 6}
E2F_SIZES = {3: 3, 4: 3, 5: 3, 6: 3, 8: 2, 10: 2}


def dense():
    tasks = [("e2f", D, 800000 + 100 * D + i, True) for D, k in E2F_SIZES.items() for i in range(k)]
    tasks += [("dense", N, 700000 + 100 * N + i, True) for N, k in DENSE_SIZES.items() for i in range(k)]
    done = set()
    if os.path.exists(DENSE):
        done = {(json.loads(l)["kind"], json.loads(l)["seed"]) for l in open(DENSE)}
    tasks = [t for t in tasks if (t[0], t[2]) not in done]
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for r in pool.imap_unordered(task, tasks):
            with open(DENSE, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{time.time() - t0:.0f} с: {r['kind']} N={r['N']} n={r['n']} t2={r['t2']} t3={r['t3']} "
                  f"live={r.get('live')}", flush=True)


def run():
    tasks = [("test", 0, s, i < LIVE_TEST) for i, s in enumerate(TEST_SEEDS)]
    for N, cnt in NEW_SIZES.items():
        tasks += [("new", N, 500000 + 100 * N + i, i < LIVE.get(N, 0)) for i in range(cnt)]
    order = {400: 0, 350: 1, 300: 2, 0: 3, 100: 4, 50: 5}
    tasks.sort(key=lambda t: (order[t[1]], -t[3]))
    done = set()
    if os.path.exists(RAW):
        for line in open(RAW):
            r = json.loads(line)
            done.add((r["kind"], r["seed"]))
    tasks = [t for t in tasks if (t[0], t[2]) not in done]
    truth = pickle.load(open(TRUTH, "rb")) if os.path.exists(TRUTH) else {}
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for r in pool.imap_unordered(task, tasks):
            if r["kind"] == "test":
                truth[r["seed"]] = r.pop("mcs")
                pickle.dump(truth, open(TRUTH, "wb"))
            with open(RAW, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{time.time() - t0:.0f} с: {r['kind']} N={r['N']} n={r['n']} t2={r['t2']} t3={r['t3']} "
                  f"live={r.get('live')}", flush=True)


def gnn_scores(path="results/gnn_model.pt", sizenorm=False):
    import torch
    import gnn_train as gt
    torch.set_num_threads(1)
    te = {r["seed"]: r for r in gt.load("test")}
    model = gt.GINE()
    model.load_state_dict(torch.load(path))
    out = {}
    for s, r in te.items():
        rr = sizenorm_record(r) if sizenorm else r
        out[s] = gt.predict_gnn(model, rr)[0]
    return te, out


def sizenorm_record(r):
    r = dict(r)
    X = r["X"].copy()
    X[:, 9] = 0.0
    EF = r["EF"].copy()
    b = EF[:, 5]
    EF[:, 5] = (np.argsort(np.argsort(b)) / max(1, len(b) - 1)) ** 2
    r["X"], r["EF"] = X, EF
    return r


def selections(te, scores, k, seed):
    r = te[seed]
    m = len(r["y"])
    keep = max(1, int(np.ceil(k / 100 * m)))
    rng = np.random.default_rng(seed + k)
    out = {}
    for name, s in scores.items():
        if name == "random":
            s = rng.random(m)
        out[name] = set(np.argsort(-s[seed] if name != "random" else -s)[:keep].tolist())
    return out


def restricted_task(args):
    seed, k, keep = args
    c = make(seed, 140, 260)
    eu, units = all_units(c)
    sub = sorted(keep) + list(range(len(eu), len(units)))
    _, t = timed(lambda: FastMCS(c.g, [units[j] for j in sub]).enumerate(3))
    return {"seed": seed, "k": k, "t3": t}


def restricted():
    te, sg = gnn_scores()
    done = set()
    if os.path.exists(RESTR):
        for line in open(RESTR):
            r = json.loads(line)
            done.add((r["seed"], r["k"]))
    tasks = []
    for s in sorted(te):
        for k in KS_TIME:
            if (s, k) not in done:
                tasks.append((s, k, selections(te, {"GNN": sg}, k, s)["GNN"]))
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for r in pool.imap_unordered(restricted_task, tasks):
            with open(RESTR, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{time.time() - t0:.0f} с: {r}", flush=True)


def recall_table(te, truth, scores):
    q_edge = Q_DEFAULT["edge"]
    res = {}
    for name in list(scores) + ["random", "oracle"]:
        res[name] = {}
        for k in KS:
            rec, rec_e, full90 = [], [], 0
            for s in sorted(truth):
                r = te[s]
                m = len(r["y"])
                units_q = None
                sc = scores.get(name, {}).get(s) if name in scores else None
                if name == "oracle":
                    sc = r["y"]
                if name == "random":
                    sc = np.random.default_rng(s + k).random(m)
                keep = set(np.argsort(-sc)[:max(1, int(np.ceil(k / 100 * m)))].tolist())
                tot = got = tot_e = got_e = 0.0
                for M in truth[s]:
                    w = qprod(M, m, te, s)
                    has_e = any(j < m for j in M)
                    ok = all(j >= m or j in keep for j in M)
                    tot += w
                    got += w * ok
                    if has_e:
                        tot_e += w
                        got_e += w * ok
                if tot > 0:
                    rec.append(got / tot)
                    full90 += got / tot >= 0.9
                if tot_e > 0:
                    rec_e.append(got_e / tot_e)
            res[name][k] = {"recall_mean": float(np.mean(rec)), "recall_median": float(np.median(rec)),
                            "graphs_ge90": int(full90), "graphs": len(rec),
                            "edge_recall_mean": float(np.mean(rec_e)) if rec_e else None,
                            "edge_graphs": len(rec_e)}
    return res


_QCACHE = {}


def qprod(M, m, te, s):
    if s not in _QCACHE:
        c = make(s, 140, 260)
        _, units = all_units(c)
        _QCACHE[s] = np.array([Q_DEFAULT[u.kind] for u in units])
    q = _QCACHE[s]
    return float(np.prod(q[list(M)]))


def variant():
    import torch
    import gnn_train as gt
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    tr = [sizenorm_record(r) for r in gt.load("train")]
    va = [sizenorm_record(r) for r in gt.load("val")]
    te = [sizenorm_record(r) for r in gt.load("test")]
    t0 = time.time()
    model = gt.train_gnn(tr, va)
    torch.save(model.state_dict(), "results/e9_gnn_sizenorm.pt")
    res = {"train_s": time.time() - t0,
           "test": gt.evaluate(lambda r: gt.predict_gnn(model, r), te),
           "val": gt.evaluate(lambda r: gt.predict_gnn(model, r), va)}
    res["betweenness_pct_test"] = gt.evaluate(lambda r: (r["EF"][:, 5], None), te)
    json.dump(res, open("results/e9_variant.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


def pct(a, p):
    return float(np.percentile(a, p))


def tables():
    rows = [json.loads(l) for l in open(RAW)]
    drows = [json.loads(l) for l in open(DENSE)] if os.path.exists(DENSE) else []
    for r in rows:
        if r.get("live") and r["kind"] != "test":
            r["live"]["t_inc2"] = None
            r["live"].pop("inc2_match", None)
    truth = pickle.load(open(TRUTH, "rb")) if os.path.exists(TRUTH) else {}
    for r in rows:
        if r.get("live") and r["kind"] == "test" and r["seed"] in truth:
            c = make(r["seed"], 140, 260)
            _, units = all_units(c)
            f = FastMCS(c.g, units)
            t0 = time.perf_counter()
            inc = incremental(f, truth[r["seed"]], r["live"]["unit"])
            r["live"]["t_inc2"] = time.perf_counter() - t0
            r["live"]["n_inc2"] = len(inc)
            r["live"]["inc2_match"] = "count" if len(inc) == r["live"]["n2"] else False
    allr = rows + drows
    out = {"curve": {}, "live": {}, "fit": {}, "limits": {}}
    groups = {}
    for r in allr:
        if r["kind"] == "test":
            key = "140-180" if r["n"] < 180 else ("180-220" if r["n"] < 220 else "220-260")
        elif r["kind"] == "e2f":
            key = f"E2f {r['N']}x3"
        else:
            key = str(r["N"])
        groups.setdefault(key, []).append(r)
    order = [f"E2f {d}x3" for d in (3, 4, 5, 6, 8, 10)] + \
        ["40", "50", "60", "80", "90", "100", "110", "120", "150", "140-180", "180-220", "220-260", "300", "350", "400"]
    f3 = lambda x: "-" if x is None else f"{x[0]:.2f}/{x[1]:.2f}/{x[2]:.2f}"
    lines = ["E9. Час точного переліку MCS (mcs_fast, усі одиниці), ліміт 900 с на обчислення",
             "Генератор GNN (gnn_data.make, N +-5%); E2f DxS - генератор E2f; 140-260 - тестові графи GNN", ""]
    lines.append("розмір      графів вузли(мед) одиниць(мед) | K=2 мед/p95/макс, с | K=3 мед/p95/макс, с | K=3 не вклались | MCS K=3 мед/макс")
    for key in order:
        g = groups.get(key)
        if not g:
            continue
        t2 = [r["t2"] for r in g if r["t2"] is not None]
        t3 = [r["t3"] for r in g if r["t3"] is not None]
        n3 = [r["n3"] for r in g if r["n3"] is not None]
        d = {"graphs": len(g), "nodes_median": float(np.median([r["n"] for r in g])),
             "nodes_range": [min(r["n"] for r in g), max(r["n"] for r in g)],
             "units_median": float(np.median([r["units"] for r in g])),
             "edges_median": float(np.median([r["E"] for r in g])),
             "t2": [float(np.median(t2)), pct(t2, 95), max(t2)] if t2 else None,
             "t2_timeouts": len(g) - len(t2),
             "t3": [float(np.median(t3)), pct(t3, 95), max(t3)] if t3 else None,
             "t3_timeouts": len(g) - len(t3),
             "n3": [float(np.median(n3)), max(n3)] if n3 else None}
        out["curve"][key] = d
        lines.append(f"{key:11s} {d['graphs']:4d}  {d['nodes_median']:7.0f}  {d['units_median']:9.0f}   | "
                     f"{f3(d['t2']):19s} | {f3(d['t3']):19s} | {d['t3_timeouts']:3d} | "
                     f"{'-' if not n3 else f'{np.median(n3):.0f}/{max(n3)}'}")
        L = [r["live"] for r in g if r.get("live")]
        if L:
            col = lambda k: [x[k] for x in L if x.get(k) is not None]
            st = lambda a: [float(np.median(a)), pct(a, 95), max(a)] if a else None
            out["live"][key] = {"graphs": len(L), "t3": st(col("t3")), "t2": st(col("t2")),
                                "t_inc2": st(col("t_inc2")),
                                "inc2_match": sum(1 for x in L if x.get("inc2_match")),
                                "inc2_checked": sum(1 for x in L if "inc2_match" in x),
                                "t3_timeouts": sum(1 for x in L if x["t3"] is None)}
    gkeys = [k for k in order if not k.startswith("E2f") and k in out["curve"]]
    for name, src, fld in (("offline_K3", "curve", "t3"), ("offline_K2", "curve", "t2"),
                           ("live_K3", "live", "t3"), ("live_K2", "live", "t2")):
        ok = [k for k in gkeys if k in out[src] and out[src][k][fld] and out[src][k][fld][1] <= 5
              and out[src][k].get(f"{fld}_timeouts", 0) == 0]
        bad = [k for k in gkeys if k in out[src] and (not out[src][k][fld] or out[src][k][fld][1] > 5)]
        out["limits"][name] = {"ok_sizes": ok, "first_fail": bad[0] if bad else None}
    grow = [r for r in allr if r["kind"] != "e2f"]
    for K in (2, 3):
        pts = [(r["n"], r[f"t{K}"]) for r in grow if r[f"t{K}"] is not None and r[f"t{K}"] > 0.05]
        x = np.log([p[0] for p in pts]); y = np.log([p[1] for p in pts])
        b, a = np.polyfit(x, y, 1)
        resid = y - (a + b * x)
        F = {"slope": float(b), "a": float(np.exp(a)), "points": len(pts),
             "resid_sd_log": float(np.std(resid)),
             "pred_s": {n: float(np.exp(a) * n ** b) for n in (100, 200, 300, 400, 500, 1000)}}
        for lim in (5, 900, 3600):
            F[f"n_at_{lim}s"] = float((lim / np.exp(a)) ** (1 / b))
        out["fit"][f"K{K}"] = F
    pts = [(r["units"], r["t3"]) for r in grow if r["t3"] is not None and r["t3"] > 0.05]
    out["fit"]["K3_units"] = {"slope": float(np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0])}
    lines.append("")
    for K in (2, 3):
        F = out["fit"][f"K{K}"]
        lines.append(f"K={K}: t ~ n^{F['slope']:.2f} ({F['points']} графів, sd залишку в ln {F['resid_sd_log']:.2f}); "
                     f"прогноз n=300 {F['pred_s'][300]:.0f} с, 500 {F['pred_s'][500]:.0f} с, 1000 {F['pred_s'][1000]:.0f} с; "
                     f"n при 5 с {F['n_at_5s']:.0f}, при 900 с {F['n_at_900s']:.0f}, при 3600 с {F['n_at_3600s']:.0f}")
    lines.append(f"K=3 за кількістю одиниць: t ~ m^{out['fit']['K3_units']['slope']:.2f}")
    lines.append("")
    lines.append("Живий режим: відмова одного зв'язку з якогось MCS. Повний перерахунок на деградованому графі")
    lines.append("K=3 і K=2 (мед/p95/макс, с), інкремент K=2 з готового K=3 (мед/p95/макс, мс), збіг інкременту з повним K=2")
    for key in order:
        if key not in out["live"]:
            continue
        L = out["live"][key]
        fm = lambda x: "-" if x is None else f"{1000 * x[0]:.2f}/{1000 * x[1]:.2f}/{1000 * x[2]:.2f}"
        lines.append(f"{key:11s} {L['graphs']:3d} | K=3 {f3(L['t3'])} (не вклались {L['t3_timeouts']}) | K=2 {f3(L['t2'])} | "
                     f"інкремент {fm(L['t_inc2'])} | збіг {L['inc2_match']}/{L['inc2_checked']}")
    lines.append("")
    for k, v in out["limits"].items():
        lines.append(f"межа 5 с ({k}): вкладаються {', '.join(v['ok_sizes']) or '-'}; перший розмір, де ні: {v['first_fail']}")
    mb = np.array([r["mass_by_size"] for r in rows if r.get("mass_by_size") and r["kind"] == "test" and sum(r["mass_by_size"]) > 0])
    if len(mb):
        share = mb / mb.sum(1, keepdims=True)
        out["mass_share_test"] = share.mean(0).tolist()
        out["test_graphs_with_singleton"] = int((mb[:, 0] > 0).sum())
        lines.append("")
        lines.append(f"Тестові графи: середня частка маси ризику від MCS розміру 1/2/3: "
                     + "/".join(f"{100 * x:.1f}%" for x in share.mean(0))
                     + f"; графів з MCS розміру 1: {out['test_graphs_with_singleton']} з {len(mb)}")

    if os.path.exists(TRUTH):
        truth = pickle.load(open(TRUTH, "rb"))
        te, sg = gnn_scores()
        scores = {"GNN": sg, "betweenness": {s: te[s]["EF"][:, 5] for s in te}}
        if os.path.exists("results/e9_gnn_sizenorm.pt"):
            _, sv = gnn_scores("results/e9_gnn_sizenorm.pt", sizenorm=True)
            scores["GNN-sizenorm"] = sv
        rt = recall_table(te, truth, scores)
        out["recall"] = rt
        t_full = {r["seed"]: r["t3"] for r in rows if r["kind"] == "test"}
        lines.append("")
        lines.append(f"Частина B. Повнота маси ризику MCS при пошуку лише серед top-k% зв'язків ({len(truth)} тестових графів, 140-260 вузлів)")
        lines.append("k%   " + "".join(f"{n:>26s}" for n in rt))
        lines.append("     " + "".join(f"{'сер/мед/>=90%':>26s}" for n in rt))
        for k in KS:
            cells = []
            for n in rt:
                d = rt[n][k]
                cells.append(f"{100 * d['recall_mean']:.1f}/{100 * d['recall_median']:.1f}/{d['graphs_ge90']}")
            lines.append(f"{k:3d}  " + "".join(f"{c:>26s}" for c in cells))
        lines.append("")
        lines.append("Повнота лише для маси MCS, що містять хоч один зв'язок (сер., %):")
        for k in KS:
            lines.append(f"{k:3d}  " + "  ".join(f"{n} {100 * rt[n][k]['edge_recall_mean']:.1f}" for n in rt)
                         + f"  (графів {rt['GNN'][k]['edge_graphs']})")
        if os.path.exists(RESTR):
            rr = [json.loads(l) for l in open(RESTR)]
            out["restricted_time"] = {}
            lines.append("")
            lines.append("Час обмеженого пошуку K=3 (GNN top-k%) відносно повного на тих самих графах:")
            for k in KS_TIME:
                ts = [(r["t3"], t_full[r["seed"]]) for r in rr if r["k"] == k and r["t3"] is not None
                      and t_full.get(r["seed"])]
                if not ts:
                    continue
                ratio = [a / b for a, b in ts]
                d = {"graphs": len(ts), "t_median": float(np.median([a for a, _ in ts])),
                     "t_full_median": float(np.median([b for _, b in ts])),
                     "ratio_median": float(np.median(ratio)), "ratio_max": float(max(ratio))}
                out["restricted_time"][k] = d
                lines.append(f"k={k}%: графів {d['graphs']}, медіана {d['t_median']:.1f} с проти {d['t_full_median']:.1f} с, "
                             f"відношення мед {d['ratio_median']:.3f}, макс {d['ratio_max']:.3f}")
    if os.path.exists("results/e9_variant.json"):
        out["variant"] = json.load(open("results/e9_variant.json"))
    json.dump(out, open("results/e9_scale.json", "w"), indent=1, ensure_ascii=False)
    open("results/e9_scale.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"run": run, "dense": dense, "restricted": restricted, "variant": variant, "tables": tables}[sys.argv[1]]()
