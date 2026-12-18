import json, os, sys
import numpy as np
import infra
from e8r_scada import RES, Q, build, to_infra, is_split, no_control, mcs, rsum

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 7
MULT = 10.0
CH = 10 ** 6
c = build(); base = to_infra(c)
plans = {"none": base,
         "feed S1": infra.dual_feed(base, (2, "sw"), other_feed_q=Q["power_ps"]),
         "feed S1+S2": infra.dual_feed(infra.dual_feed(base, (2, "sw"), other_feed_q=Q["power_ps"]), (3, "sw"), other_feed_q=Q["power_ps"]),
         "carrier": infra.dup_channel(base, (0, 1))}
ids = []
for p in plans.values():
    for u in p.units:
        if u not in ids:
            ids.append(u)
qcol = np.zeros(len(ids))
for p in plans.values():
    for j, u in enumerate(p.units):
        qcol[ids.index(u)] = min(p.q[j] * MULT, 0.5)
cols = {k: np.array([ids.index(u) for u in p.units]) for k, p in plans.items()}
rng = np.random.default_rng(20261203)
hits = {k: {"split": np.zeros(0, bool), "noctl": np.zeros(0, bool)} for k in plans}
memo = {k: {} for k in plans}
S = {k: [] for k in plans}; Nc = {k: [] for k in plans}
done = 0
while done < N:
    n = min(CH, N - done)
    F = rng.random((n, len(ids))) < qcol
    for k, p in plans.items():
        Fk = F[:, cols[k]]
        idx = np.nonzero(Fk.sum(1) >= 3)[0]
        sp = np.zeros(n, bool); nc = np.zeros(n, bool)
        for i in idx:
            key = frozenset(np.nonzero(Fk[i])[0].tolist())
            r = memo[k].get(key)
            if r is None:
                r = memo[k][key] = (is_split(p, key), no_control(p, key))
            sp[i], nc[i] = r
        S[k].append(sp); Nc[k].append(nc)
    done += n
    print("done", done, flush=True)
out = {"N": N, "mult": MULT}
sp0 = np.concatenate(S["none"]); nc0 = np.concatenate(Nc["none"])
for k, p in plans.items():
    sp = np.concatenate(S[k]); nc = np.concatenate(Nc[k])
    pq = p.copy(); pq.q = np.minimum(p.q * MULT, 0.5)
    r_sp = rsum(mcs(pq, is_split, 3), pq.q); r_nc = rsum(mcs(pq, no_control, 3), pq.q)
    d = sp.astype(int) - sp0.astype(int)
    out[k] = {"split_mc": float(sp.mean()), "split_se": float(sp.std() / np.sqrt(N)), "split_sum1_K3": r_sp,
              "noctl_mc": float(nc.mean()), "noctl_se": float(nc.std() / np.sqrt(N)), "noctl_sum1_K3": r_nc,
              "split_vs_none_added": int((d > 0).sum()), "split_vs_none_removed": int((d < 0).sum()),
              "split_vs_none_z": float(d.sum() / np.sqrt(max((d != 0).sum(), 1)))}
    print(k, json.dumps(out[k]), flush=True)
json.dump(out, open(os.path.join(RES, "e8t_mc.json"), "w"), indent=1)
