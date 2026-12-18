import json, os, sys
import numpy as np
import infra
import e8r_extra as E
from e8r_scada import RES, Q, build, to_infra, mcs, rsum, label

DC = None


def _dead(inf, failed):
    return [any(all(j in failed for j in grp) for grp in gs) for gs in inf.node_groups]


def _uf(inf, failed, dead, keep):
    parent = list(range(inf.n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (a, b), gs in zip(inf.edges, inf.edge_groups):
        if dead[a] or dead[b] or not keep(a, b) or any(all(j in failed for j in grp) for grp in gs):
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return find


def state(inf, failed):
    dead = _dead(inf, failed)
    arb = any(m & 8 for m in inf.mask)
    lan = {0, 1, 6}
    f2 = _uf(inf, failed, dead, lambda a, b: DC[a] in lan and DC[b] in lan)
    cmd = []
    for d in (0, 1):
        f1 = _uf(inf, failed, dead, lambda a, b, o=1 - d: DC[a] != o and DC[b] != o)
        m = {}
        for v in range(inf.n):
            if not dead[v] and DC[v] != 1 - d:
                r = f1(v)
                m[r] = m.get(r, 0) | inf.mask[v]
        ok = False
        for v in range(inf.n):
            if not dead[v] and DC[v] == d and inf.mask[v] & 1 and m[f1(v)] & 7 == 7:
                if arb:
                    votes = {d}
                    for u in range(inf.n):
                        if not dead[u] and f2(u) == f2(v):
                            if inf.mask[u] & 8:
                                votes.add(6)
                            if inf.mask[u] & 1 and DC[u] in (0, 1):
                                votes.add(DC[u])
                    if len(votes) < 2:
                        continue
                ok = True
                break
        cmd.append(ok)
    a0 = [v for v in range(inf.n) if not dead[v] and DC[v] == 0 and inf.mask[v] & 1]
    a1 = [v for v in range(inf.n) if not dead[v] and DC[v] == 1 and inf.mask[v] & 1]
    contact = bool({f2(v) for v in a0} & {f2(v) for v in a1})
    return cmd, contact


def is_split(inf, failed):
    cmd, contact = state(inf, failed)
    return cmd[0] and cmd[1] and not contact


def no_control(inf, failed):
    cmd, _ = state(inf, failed)
    return not cmd[0] and not cmd[1]


def report(c, inf, name, K):
    sp = mcs(inf, is_split, K)
    nc = mcs(inf, no_control, K)
    r_sp, r_nc = rsum(sp, inf.q), rsum(nc, inf.q)
    f_sp, f_nc = E.freq(c, inf, sp), E.freq(c, inf, nc)
    top = lambda S: [[float(np.prod([inf.q[j] for j in s])), [label(inf, j) for j in sorted(s)]]
                     for s in sorted(S, key=lambda s: -np.prod([inf.q[j] for j in s]))[:8]]
    out = {"name": name, "K": K, "split_sets": len(sp),
           "split_by_size": {k: sum(1 for s in sp if len(s) == k) for k in range(1, K + 1)},
           "split_risk": r_sp, "split_per_year": f_sp, "split_mean_h": r_sp * 8760 / f_sp if f_sp else None,
           "noctl_sets": len(nc), "noctl_by_size": {k: sum(1 for s in nc if len(s) == k) for k in range(1, K + 1)},
           "noctl_risk": r_nc, "noctl_per_year": f_nc, "noctl_mean_h": r_nc * 8760 / f_nc if f_nc else None,
           "split_top": top(sp), "noctl_top": top(nc)}
    print(json.dumps(out), flush=True)
    return out


def main():
    global DC
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    res = []
    c = build(); DC = [c.g.nodes[v]["dc"] for v in c.g.nodes]
    base = to_infra(c)
    res.append(report(c, base, "segregated base", K))
    two = infra.dup_channel(base, (0, 1))
    res.append(report(c, two, "segregated, second carrier", K))
    ca = build(arbiter=True); DC = [ca.g.nodes[v]["dc"] for v in ca.g.nodes]
    res.append(report(ca, to_infra(ca), "segregated, arbiter (2 of 3)", K))
    json.dump(res, open(os.path.join(RES, f"e8s_segregated_K{K}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
