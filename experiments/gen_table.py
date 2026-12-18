import random
from core import generate, valid_cluster, edge_units, channel_units, server_units, power_units
U = lambda c: len(edge_units(c) + channel_units(c) + server_units(c) + power_units(c))
def rng_stats(cs, name):
    n = [c.g.number_of_nodes() for c in cs]; u = [U(c) for c in cs]
    print(f"{name}: {len(cs)} кластерів, вузлів {min(n)}–{max(n)}, одиниць {min(u)}–{max(u)}, "
          f"одиниць на вузол {min(a/b for a,b in zip(u,n)):.1f}–{max(a/b for a,b in zip(u,n)):.1f}")
rng = random.Random(11); cs = []
while len(cs) < 60:
    c = generate(rng, n_dc=(2, 3), srv_per_dc=(1, 3), inst_per_srv=(1, 3), p_in=0.6, p_out=0.12)
    if valid_cluster(c, max_nodes=22): cs.append(c)
rng_stats(cs, "точність")
from e3e_greedy_fix import clusters
rng_stats([c for k, c, inf, acts in clusters()], "резервування малі")
import e3f_reeval_large as f
import inspect; print(inspect.getsource(f).split("def ")[1][:400])
