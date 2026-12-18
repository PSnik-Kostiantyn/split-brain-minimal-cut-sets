import json
import os

import numpy as np

import infra
from e8r_scada import RES, Q, build, is_split, label, mcs, no_control, q_class, rsum, to_infra

MTTR = {"edge_lan": 1.0, "edge_wan": 1.0, "channel_leased": 13.0, "channel_fibre": 13.0,
        "server": 24.0, "server_ps": 24.0, "power": 5.0, "power_ps": 5.0}


def mttr_of(c, inf, j):
    kind, key = inf.units[j]
    base = {"channel2": "channel", "power2": "power"}.get(kind, kind)
    return MTTR[q_class(c, base, key)]


def freq(c, inf, sets):
    f = 0.0
    for s in sets:
        p = float(np.prod([inf.q[j] for j in s]))
        f += p * sum(1.0 / mttr_of(c, inf, j) for j in s)
    return f * 8760.0


def report(c, inf, name, K):
    sp = mcs(inf, is_split, K)
    nc = mcs(inf, no_control, K)
    r_sp, r_nc = rsum(sp, inf.q), rsum(nc, inf.q)
    f_sp, f_nc = freq(c, inf, sp), freq(c, inf, nc)
    out = {"name": name, "K": K, "split_sets": len(sp),
           "split_by_size": {k: sum(1 for s in sp if len(s) == k) for k in range(1, K + 1)},
           "split_risk": r_sp, "split_per_year": f_sp, "split_mean_h": r_sp * 8760 / f_sp if f_sp else None,
           "noctl_sets": len(nc), "noctl_by_size": {k: sum(1 for s in nc if len(s) == k) for k in range(1, K + 1)},
           "noctl_risk": r_nc, "noctl_per_year": f_nc, "noctl_mean_h": r_nc * 8760 / f_nc if f_nc else None,
           "noctl_top": [[float(np.prod([inf.q[j] for j in s])), [label(inf, j) for j in sorted(s)]]
                         for s in sorted(nc, key=lambda s: -np.prod([inf.q[j] for j in s]))[:5]]}
    print(json.dumps(out, indent=1), flush=True)
    return out


def main():
    res = []
    c = build()
    base = to_infra(c)
    res.append(report(c, base, "base", 3))
    res.append(report(c, base, "base", 4))
    two = infra.dup_channel(base, (0, 1))
    res.append(report(c, two, "second carrier", 4))
    ca = build(arbiter=True)
    arb = to_infra(ca)
    res.append(report(ca, arb, "arbiter (2 of 3 votes)", 3))
    json.dump(res, open(os.path.join(RES, "e8r_extra.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
