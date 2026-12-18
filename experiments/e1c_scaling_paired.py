import random
import sys
import time

import numpy as np

import mcs
import mcs_fast
from core import channel_units, edge_units, generate, power_units, server_units, valid_cluster

SIZES = [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4, 6, 8, 12, 16, 24]
rng = random.Random(11)
print("сервери/DC  вузлів  одиниць  перебір,с  швидкий,с  перевірок(шв.)  MCS  збіг", flush=True)
for spd in SIZES:
    rows = []
    while len(rows) < 3:
        c = generate(rng, n_dc=(4, 4), srv_per_dc=(spd, spd), inst_per_srv=(2, 4),
                     deg_in=4, deg_out=1.0)
        if not valid_cluster(c):
            continue
        u = edge_units(c) + channel_units(c) + server_units(c) + power_units(c)
        f = mcs_fast.FastMCS(c.g, u)
        tfs = []
        for _ in range(5):
            f = mcs_fast.FastMCS(c.g, u)
            t = time.perf_counter()
            fast = f.enumerate(3)
            tfs.append(time.perf_counter() - t)
        tf = min(tfs)
        tb, same = float("nan"), None
        if len(u) <= 200:
            t = time.perf_counter()
            brute = mcs.minimal_cut_sets(c.g, u, K=3)
            tb = time.perf_counter() - t
            same = {frozenset(x) for x in brute} == {frozenset(x) for x in fast}
        rows.append((c.g.number_of_nodes(), len(u), tb, tf, f.checks, len(fast), same))
        print(f"  кластер spd={spd}: вузлів {c.g.number_of_nodes()} одиниць {len(u)} перебір {tb:.3f} с швидкий {tf:.4f} с перевірок {f.checks} MCS {len(fast)} збіг {same} відношення {tb / tf:.1f}", flush=True)
    a = np.array([r[:6] for r in rows], float)
    sm = [r[6] for r in rows if r[6] is not None]
    print(f"{spd:10d}  {a[:,0].mean():6.0f}  {a[:,1].mean():7.0f}  {np.nanmean(a[:,2]) if sm else float('nan'):9.1f}  "
          f"{a[:,3].mean():9.2f}  {a[:,4].mean():14.0f}  {a[:,5].mean():3.0f}  "
          f"{(str(sum(sm)) + '/' + str(len(sm))) if sm else '-'}", flush=True)
