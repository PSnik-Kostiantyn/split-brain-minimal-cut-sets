import itertools

from .model import is_split


def minimal_cut_sets(model, K=3):
    found = []
    for k in range(1, K + 1):
        for combo in itertools.combinations(range(len(model.units)), k):
            s = frozenset(combo)
            if any(f <= s for f in found):
                continue
            if is_split(model, combo):
                found.append(s)
    return [tuple(sorted(f)) for f in found]
