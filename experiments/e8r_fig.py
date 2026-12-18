import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "fig_scada_en")

plt.rcParams.update({"font.family": "serif", "font.size": 9})
fig, ax = plt.subplots(figsize=(10, 6.4))


def box(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc="#f2f2f2", ec="black", lw=0.9))
    ax.text(x + w / 2, y + h + 0.12, title, ha="center", va="bottom", fontsize=9.5)


def node(x, y, t, name):
    style = {"A": dict(marker="s", mfc="black", mec="black"),
             "B": dict(marker="D", mfc="black", mec="black"),
             "C": dict(marker="^", mfc="black", mec="black"),
             "F": dict(marker="o", mfc="white", mec="black")}[t]
    ax.plot([x], [y], ms=11, ls="", zorder=3, **style)
    ax.text(x, y - 0.33, name, ha="center", va="top", fontsize=8, zorder=3)


def line(p, q, **kw):
    ax.plot([p[0], q[0]], [p[1], q[1]], zorder=1, **kw)


MCC = {"SCADA-1": (0.6, 4.6), "SCADA-2": (2.4, 4.6), "FEP-1": (0.3, 3.2), "FEP-2": (1.2, 3.2),
       "HMI-1": (2.1, 3.2), "HMI-2": (3.0, 3.2)}
BCC = {"SCADA-1": (10.6, 4.6), "SCADA-2": (12.4, 4.6), "FEP-1": (10.3, 3.2), "FEP-2": (11.3, 3.2),
       "HMI-1": (12.4, 3.2)}
box(-0.2, 2.6, 3.6, 2.4, "Main centre (two UPS feeds)")
box(9.9, 2.6, 2.9, 2.4, "Backup centre (two UPS feeds)")
for d in (MCC, BCC):
    s1, s2 = d["SCADA-1"], d["SCADA-2"]
    line(s1, s2, color="0.55", lw=0.8)
    for k, p in d.items():
        if not k.startswith("SCADA"):
            line(s1, p, color="0.55", lw=0.8)
            line(s2, p, color="0.55", lw=0.8)
for k, p in MCC.items():
    node(*p, {"S": "A", "F": "F", "H": "C"}[k[0]], k)
for k, p in BCC.items():
    node(*p, {"S": "A", "F": "F", "H": "C"}[k[0]], k)

SUB = {"S1": (5.0, 0.9), "S2": (8.0, 0.9), "S3": (8.0, 6.3), "S4": (5.0, 6.3)}
SW = {}
for s, (x, y) in SUB.items():
    top = y > 3
    gy = y + 0.75 if top else y - 0.75
    box(x - 0.55, min(y, gy) - 0.5, 1.1, 1.75 if True else 0, "")
    ax.text(x + 0.7, (y + gy) / 2, f"Substation {s}", ha="left", va="center", fontsize=9.5)
    SW[s] = (x, y)
    node(x, y, "F", "")
    ax.text(x + 0.22, y + (0.3 if top else -0.3), "SW", ha="left", va="center", fontsize=8)
    node(x, gy, "B", "")
    ax.text(x + 0.25, gy, "GW", ha="left", va="center", fontsize=8)
    line((x, y), (x, gy), color="0.55", lw=0.8)

mcc_edge, bcc_edge = (3.45, 2.8), (9.85, 2.8)
mcc_top, bcc_top = (3.45, 4.88), (9.85, 4.88)
fib = dict(color="black", lw=2.0)
line(mcc_edge, SW["S1"], **fib)
line(SW["S1"], SW["S2"], **fib)
line(SW["S2"], bcc_edge, **fib)
line(bcc_top, SW["S3"], **fib)
line(SW["S3"], SW["S4"], **fib)
line(SW["S4"], mcc_top, **fib)
ax.annotate("", xy=(10.6, 4.6), xytext=(2.4, 4.6), zorder=1,
            arrowprops=dict(arrowstyle="-", color="black", lw=1.6, ls=(0, (6, 3)), shrinkA=8, shrinkB=8))
ax.text(6.5, 4.75, "leased channel (replication, heartbeat)", ha="center", va="bottom", fontsize=8.5)
ax.add_patch(FancyBboxPatch((5.9, 2.95), 1.2, 0.7, boxstyle="round,pad=0.06", fc="white", ec="black", lw=0.8, ls=":"))
ax.plot([6.5], [3.3], marker="*", ms=12, color="black", ls="")
ax.text(6.5, 2.75, "arbiter (variant)", ha="center", va="top", fontsize=8)
ax.text(6.5, 1.0, "own fibre ring", ha="center", va="bottom", fontsize=8.5)

hs = [plt.Line2D([], [], marker="s", ls="", ms=8, color="black", label="A  SCADA server"),
      plt.Line2D([], [], marker="D", ls="", ms=8, color="black", label="B  substation gateway (field access)"),
      plt.Line2D([], [], marker="^", ls="", ms=8, color="black", label="C  operator workstation"),
      plt.Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec="black", label="transit: FEP, substation switch"),
      plt.Line2D([], [], color="black", lw=2.0, label="fibre segment (one channel unit)"),
      plt.Line2D([], [], color="black", lw=1.6, ls=(0, (6, 3)), label="leased channel (one unit)"),
      plt.Line2D([], [], color="0.55", lw=0.8, label="link inside a site")]
ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8, frameon=False)
ax.set_xlim(-0.6, 13.2)
ax.set_ylim(-0.6, 7.9)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight")
fig.savefig(OUT + ".pdf", bbox_inches="tight")
print(OUT)
