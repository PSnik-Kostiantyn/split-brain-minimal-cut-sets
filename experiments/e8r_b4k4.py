import json, os
import infra
from e8r_scada import Q, RES, build, to_infra, is_split, mcs, rsum
c = build(); base = to_infra(c); two = infra.dup_channel(base, (0, 1))
out = []
for k in (2, 3, 4, 5):
    p = infra.dual_feed(two, (k, "sw"), other_feed_q=Q["power_ps"])
    sp = mcs(p, is_split, 4); r = rsum(sp, p.q)
    out.append([k, len(sp), r]); print(k, len(sp), r, flush=True)
json.dump(out, open(os.path.join(RES, "e8r_b4k4.json"), "w"))
