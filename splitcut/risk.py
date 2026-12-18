import numpy as np

from . import fast
from .model import is_split


def enumerate_mcs(model, K=3):
    return fast.minimal_cut_sets(model.g, model.units, K, model.types)


def set_prob(cs, q):
    return float(np.prod([q[j] for j in cs]))


def risk(mcs, q):
    return float(sum(set_prob(cs, q) for cs in mcs))


def fussell_vesely(mcs, q):
    total = risk(mcs, q)
    fv = np.zeros(len(q))
    for cs in mcs:
        p = set_prob(cs, q)
        for j in cs:
            fv[j] += p
    return fv / total if total > 0 else fv


def duplicate_gain(mcs, q):
    out = []
    for j in range(len(q)):
        q2 = list(q)
        q2[j] = q[j] ** 2
        out.append(risk(mcs, q2))
    return np.array(out)


def monte_carlo(model, samples=100000, seed=1):
    rnd = np.random.default_rng(seed)
    q = np.array([u.q for u in model.units])
    cache, hits = {}, 0
    for _ in range(samples):
        idx = np.flatnonzero(rnd.random(len(q)) < q)
        if idx.size == 0:
            continue
        key = idx.tobytes()
        if key not in cache:
            cache[key] = is_split(model, idx.tolist())
        hits += cache[key]
    return hits / samples
