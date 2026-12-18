import random, time
from core import generate, valid_cluster, edge_units, channel_units, server_units, power_units
import mcs, mcs_fast

rng = random.Random(11)
ok = tot = 0
t_old = t_new = 0.0
while tot < 120:
    c = generate(rng, n_dc=(2, 3), srv_per_dc=(1, 3), inst_per_srv=(1, 3), p_in=0.6, p_out=0.12)
    if not valid_cluster(c, max_nodes=22):
        continue
    for units in (edge_units(c), edge_units(c) + channel_units(c) + server_units(c) + power_units(c)):
        t = time.time(); a = {frozenset(x) for x in mcs.minimal_cut_sets(c.g, units, 3)}; t_old += time.time() - t
        t = time.time(); b = {frozenset(x) for x in mcs_fast.minimal_cut_sets(c.g, units, 3)}; t_new += time.time() - t
        tot += 1; ok += a == b
        if a != b:
            print("MISMATCH", len(a), len(b), sorted(map(sorted, a ^ b))[:5])
print(f"збіг {ok}/{tot}; час перебір {t_old:.1f} с, швидкий {t_new:.1f} с")
