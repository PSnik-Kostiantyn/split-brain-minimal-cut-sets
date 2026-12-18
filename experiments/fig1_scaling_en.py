import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
pat = re.compile(r"вузлів (\d+) одиниць (\d+) перебір (\S+) с швидкий (\S+) с")
rows = [tuple(m.groups()) for m in pat.finditer(open(os.path.join(HERE, "results", "e1c_idle.txt")).read())]
units = [int(r[1]) for r in rows]
brute = [(int(r[1]), float(r[2])) for r in rows if r[2] != "nan"]
fast = [float(r[3]) for r in rows]

plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot([u for u, _ in brute], [t for _, t in brute], "s", mfc="white", mec="black", ms=5,
        label="brute force with superset skipping")
ax.plot(units, fast, "o", color="black", ms=4, label="proposed algorithm")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("failure units m")
ax.set_ylabel("time to enumerate cut sets (K = 3), s")
ax.grid(True, which="both", alpha=0.3)
ax.legend(loc="upper left", frameon=False)
fig.tight_layout()
out = os.path.join(HERE, "..", "figures", "fig1_scaling_en")
fig.savefig(out + ".png", dpi=300)
fig.savefig(out + ".pdf")
print(len(rows), "clusters,", len(brute), "with brute force")
