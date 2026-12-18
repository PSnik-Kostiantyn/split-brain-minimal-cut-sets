import glob, json, os, random, sys, time
from core import generate, valid_cluster
from e3b_baselines import add_site_events, apply_plan, mcs_risk
from e3d_reeval import CRN32
from infra import actions, from_cluster


def main(worker=0, nworkers=1, samples=1000000, n=18, seed=21):
    e3c = {x["cluster"]: x for f in glob.glob("results/e3c_w*.json") for x in json.load(open(f))}
    prefix = os.environ.get("E3F_PREFIX", "e3f")
    have = {x["cluster"] for f in glob.glob("results/e3f*_w*.json") for x in json.load(open(f))
            if not f.startswith(f"results/{prefix}_w")}
    rng = random.Random(seed)
    done, out, t0 = 0, [], time.time()
    while done < n:
        c = generate(rng, n_dc=(4, 4), srv_per_dc=(2, 3), inst_per_srv=(2, 3), p_in=0.6, p_out=0.08)
        if not valid_cluster(c):
            continue
        done += 1
        if (done - 1) % nworkers != worker or done not in e3c or done in have:
            continue
        inf = from_cluster(c)
        by = {a[0]: a for a in actions(inf)}
        crn, crn_s = CRN32(300000 + done, samples), CRN32(400000 + done, samples)
        cache = {}
        rec = {"cluster": done, "budgets": {}}
        for B, res in e3c[done]["budgets"].items():
            vals = {}
            for name, v in res.items():
                if not isinstance(v, dict) or "plan" not in v:
                    continue
                key = tuple(sorted(v["plan"]))
                if key not in cache:
                    x = apply_plan(inf, [by[a] for a in v["plan"]])
                    cache[key] = {"p": crn.estimate(x), "p_site": crn_s.estimate(add_site_events(x, c)), "R": mcs_risk(x)}
                vals[name] = cache[key]
            rec["budgets"][B] = vals
            print(f"кластер {done} B={B}: " + ", ".join(f"{k} R {1e3*v['R']:.4f} p {1e3*v['p']:.4f}" for k, v in vals.items()), flush=True)
        out.append(rec)
        json.dump(out, open(f"results/{prefix}_w{worker}.json", "w"), indent=1)
        print(f"  {time.time()-t0:.0f} с", flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]), int(a[2]))
