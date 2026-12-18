import json, os, sys
import numpy as np
import infra
import e8s_segregated as SG
import e8r_scada as R
from e8r_scada import RES, Q, build, to_infra, mcs, rsum, island_masks, FULL, VOTE_MAIN, VOTE_BACKUP
from e8rb_uncertainty import apply

out = {}
pr = lambda k, v: (out.__setitem__(k, v), print(k, json.dumps(v), flush=True))

c = build(); base = to_infra(c); two = infra.dup_channel(base, (0, 1))
for name, x in (("ring none", base), ("ring carrier", two)):
    s4 = mcs(x, R.is_split, 4)
    q10 = np.minimum(x.q * 10, 0.5)
    pr(name + " K4", {"sets": len(s4), "by_size": {k: sum(len(s) == k for s in s4) for k in (1, 2, 3, 4)},
                      "sum_nominal": rsum(s4, x.q), "sum_tenfold": rsum(s4, q10),
                      "sum_tenfold_K3": rsum([s for s in s4 if len(s) <= 3], q10)})


def ctrl_bias(inf, failed):
    n = 0
    for m in island_masks(inf, failed):
        if m & FULL == FULL and (m & VOTE_MAIN or (m & VOTE_BACKUP and m & 8)):
            n += 1
    return n


ca = build(arbiter=True); arb = to_infra(ca)
for K in (3, 4):
    sp = mcs(arb, lambda i, f: ctrl_bias(i, f) >= 2, K)
    nc = mcs(arb, lambda i, f: ctrl_bias(i, f) == 0, K)
    pr(f"ring arbiter bias K{K}", {"split_sets": len(sp), "split": rsum(sp, arb.q),
                                   "noctl_sets": len(nc), "noctl": rsum(nc, arb.q),
                                   "noctl_by_size": {k: sum(len(s) == k for s in nc) for k in range(1, K + 1)}})

SG.DC = [ca.g.nodes[v]["dc"] for v in ca.g.nodes]


def seg_bias(inf, failed):
    dead = SG._dead(inf, failed)
    lan = {0, 1, 6}
    f2 = SG._uf(inf, failed, dead, lambda a, b: SG.DC[a] in lan and SG.DC[b] in lan)
    cmd = []
    for d in (0, 1):
        f1 = SG._uf(inf, failed, dead, lambda a, b, o=1 - d: SG.DC[a] != o and SG.DC[b] != o)
        m = {}
        for v in range(inf.n):
            if not dead[v] and SG.DC[v] != 1 - d:
                m[f1(v)] = m.get(f1(v), 0) | inf.mask[v]
        ok = False
        for v in range(inf.n):
            if not dead[v] and SG.DC[v] == d and inf.mask[v] & 1 and m[f1(v)] & 7 == 7:
                if d == 1 and not any(not dead[u] and inf.mask[u] & 8 and f2(u) == f2(v) for u in range(inf.n)):
                    continue
                ok = True
                break
        cmd.append(ok)
    a0 = [v for v in range(inf.n) if not dead[v] and SG.DC[v] == 0 and inf.mask[v] & 1]
    a1 = [v for v in range(inf.n) if not dead[v] and SG.DC[v] == 1 and inf.mask[v] & 1]
    return cmd, bool({f2(v) for v in a0} & {f2(v) for v in a1})


sp = mcs(arb, lambda i, f: (lambda s: s[0][0] and s[0][1] and not s[1])(seg_bias(i, f)), 3)
nc = mcs(arb, lambda i, f: not any(seg_bias(i, f)[0]), 3)
top = lambda S, x: [[float(np.prod([x.q[j] for j in s])), [R.label(x, j) for j in sorted(s)]]
                    for s in sorted(S, key=lambda s: -np.prod([x.q[j] for j in s]))[:6]]
pr("segregated arbiter bias K3", {"split_sets": len(sp), "split": rsum(sp, arb.q), "split_top": top(sp, arb),
                                  "noctl_sets": len(nc), "noctl": rsum(nc, arb.q), "noctl_top": top(nc, arb)})

SG.DC = [c.g.nodes[v]["dc"] for v in c.g.nodes]
r0 = rsum(mcs(base, SG.is_split, 3), base.q)
for beta in (0.0, 0.01, 0.05, 0.1, 0.2):
    x, cls, mult = apply(c, base, (("dup channel", (0, 1), 3),), beta)
    x.q = np.array([Q[cl] * mu for cl, mu in zip(cls, mult)])
    s = mcs(x, SG.is_split, 3)
    pr(f"segregated carrier beta {beta}", {"split": rsum(s, x.q), "of_initial": rsum(s, x.q) / r0, "sets": len(s)})

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 7
ids = list(dict.fromkeys(list(base.units) + list(two.units)))
qcol = np.zeros(len(ids))
for x in (base, two):
    for j, u in enumerate(x.units):
        qcol[ids.index(u)] = x.q[j]
cols = {k: np.array([ids.index(u) for u in x.units]) for k, x in (("none", base), ("carrier", two))}
rng = np.random.default_rng(20261204)
hits = {"none": 0, "carrier": 0}; memo = {"none": {}, "carrier": {}}
done = 0
while done < N:
    n = min(10 ** 6, N - done)
    F = rng.random((n, len(ids))) < qcol
    for k, x in (("none", base), ("carrier", two)):
        Fk = F[:, cols[k]]
        for i in np.nonzero(Fk.any(1))[0]:
            key = frozenset(np.nonzero(Fk[i])[0].tolist())
            r = memo[k].get(key)
            if r is None:
                r = memo[k][key] = SG.is_split(x, key)
            hits[k] += r
    done += n
for k, x in (("none", base), ("carrier", two)):
    p = hits[k] / N
    pr(f"segregated MC {k}", {"N": N, "split_mc": p, "se": float(np.sqrt(p * (1 - p) / N)),
                              "sum1_K3": rsum(mcs(x, SG.is_split, 3), x.q)})
json.dump(out, open(os.path.join(RES, "e8u_extra.json"), "w"), indent=1)
