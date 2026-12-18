import json, random, sys, time
import numpy as np
from core import generate, valid_cluster
from e3b_baselines import add_site_events, apply_plan, mcs_risk, s_random
from e3d_reeval import CRN32
from infra import actions, from_cluster

BUDGETS = (4, 6, 8)
DRAWS = 20


def main(worker=0, nworkers=1, samples=1000000, n=18, seed=21):
    rng = random.Random(seed)
    done, out, t0 = 0, [], time.time()
    while done < n:
        c = generate(rng, n_dc=(4, 4), srv_per_dc=(2, 3), inst_per_srv=(2, 3), p_in=0.6, p_out=0.08)
        if not valid_cluster(c):
            continue
        done += 1
        if (done - 1) % nworkers != worker:
            continue
        inf = from_cluster(c)
        acts = actions(inf)
        crn, crn_s = CRN32(300000 + done, samples), CRN32(400000 + done, samples)
        rng_plan = random.Random(900 + done)
        rec = {"cluster": done, "units": len(inf.units), "p_none": crn.estimate(inf), "budgets": {}}
        for B in BUDGETS:
            ps, pss, rs, plans = [], [], [], []
            for _ in range(DRAWS):
                plan = s_random(acts, B, rng_plan)
                x = apply_plan(inf, plan)
                ps.append(crn.estimate(x)); pss.append(crn_s.estimate(add_site_events(x, c))); rs.append(mcs_risk(x))
                plans.append(sorted(a[0] for a in plan))
            rec["budgets"][B] = {"p": float(np.mean(ps)), "p_site": float(np.mean(pss)), "R": float(np.mean(rs)),
                                 "p_all": ps, "p_site_all": pss, "plans": plans}
            print(f"кластер {done} B={B}: random p {1e3*np.mean(ps):.4f} (none {1e3*rec['p_none']:.4f}), "
                  f"p_site {1e3*np.mean(pss):.4f}, R {1e3*np.mean(rs):.4f}", flush=True)
        out.append(rec)
        json.dump(out, open(f"results/e3l_w{worker}.json", "w"), indent=1)
        print(f"  {time.time()-t0:.0f} с", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
