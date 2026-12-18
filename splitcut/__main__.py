import argparse
import json
import time

import numpy as np

from .model import load
from .risk import duplicate_gain, enumerate_mcs, fussell_vesely, monte_carlo, risk, set_prob


def main(argv=None):
    ap = argparse.ArgumentParser(prog="splitcut", description="Minimal cut sets and split-brain risk for a cluster model.")
    ap.add_argument("model")
    ap.add_argument("--k", type=int, default=3, help="largest cut set size (1-3)")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--mc", type=int, default=0, help="Monte Carlo samples for a check (0 = skip)")
    ap.add_argument("--json", help="write full results to this file")
    a = ap.parse_args(argv)
    if not 1 <= a.k <= 3:
        ap.error("--k must be 1, 2 or 3")

    m = load(a.model)
    q = [u.q for u in m.units]
    t0 = time.time()
    mcs = enumerate_mcs(m, a.k)
    dt = time.time() - t0
    R = risk(mcs, q)
    sizes = {k: sum(1 for c in mcs if len(c) == k) for k in range(1, a.k + 1)}
    print(f"{m.g.number_of_nodes()} nodes, {m.g.number_of_edges()} edges, {len(m.units)} units, "
          f"types {', '.join(m.types)}")
    print(f"minimal cut sets up to size {a.k}: {len(mcs)} {sizes}, {dt:.2f} s")
    print(f"distance to split: {min((len(c) for c in mcs), default=f'>{a.k}')}")
    print(f"split risk, sum over cut sets: {R:.3e}")

    print(f"\nmost likely split scenarios")
    ranked = sorted(mcs, key=lambda c: -set_prob(c, q))
    for c in ranked[:a.top]:
        p = set_prob(c, q)
        print(f"  {p:.2e}  {100 * p / R if R else 0:5.1f}%  " + " + ".join(m.units[j].name for j in c))

    fv = fussell_vesely(mcs, q)
    dup = duplicate_gain(mcs, q)
    print(f"\nunits by Fussell-Vesely importance, and risk if the unit gets an identical backup")
    for j in np.argsort(-fv)[:a.top]:
        if fv[j] <= 0:
            break
        print(f"  FV {fv[j]:.3f}  risk with backup {dup[j]:.2e} ({100 * dup[j] / R:.0f}%)  {m.units[j].name}")

    mc = None
    if a.mc:
        mc = monte_carlo(m, a.mc)
        print(f"\nMonte Carlo check, {a.mc} samples: {mc:.3e} (sum over cut sets {R:.3e})")

    if a.json:
        out = {"units": [{"name": u.name, "q": u.q} for u in m.units],
               "cut_sets": [{"units": [m.units[j].name for j in c], "prob": set_prob(c, q)} for c in ranked],
               "risk": R, "fussell_vesely": {m.units[j].name: float(fv[j]) for j in range(len(q))},
               "risk_with_backup": {m.units[j].name: float(dup[j]) for j in range(len(q))},
               "monte_carlo": mc, "seconds": dt}
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
