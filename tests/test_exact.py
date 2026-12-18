import itertools
import random

from splitcut import bruteforce, enumerate_mcs, from_dict


def random_spec(rnd):
    nodes, nd = [], rnd.randint(2, 3)
    for site in range(nd):
        for h in range(rnd.randint(1, 3)):
            for i in range(rnd.randint(1, 3)):
                nodes.append({"id": f"n{len(nodes)}", "type": rnd.choice("ABC"), "site": f"s{site}",
                              "host": f"s{site}h{h}", "feeder": f"s{site}f{h % 2}"})
    edges = []
    for a, b in itertools.combinations(nodes, 2):
        p = 0.6 if a["site"] == b["site"] else 0.12
        if rnd.random() < p:
            edges.append([a["id"], b["id"]])
    return {"types": ["A", "B", "C"], "nodes": nodes, "edges": edges}


def valid(m):
    from splitcut.model import islands
    counts = [sum(1 for _, d in m.g.nodes(data=True) if d["t"] == t) for t in m.types]
    return islands(m.g, m.types) == 1 and min(counts) >= 2 and m.g.number_of_nodes() <= 22


def test_fast_equals_bruteforce(n_models=40, seed=11):
    rnd = random.Random(seed)
    done = 0
    while done < n_models:
        spec = random_spec(rnd)
        for auto in ({"link": 0.01}, {"link": 0.01, "channel": 0.02, "host": 0.02, "feeder": 0.03}):
            m = from_dict({**spec, "auto_units": auto})
            if not valid(m):
                break
            a = {frozenset(c) for c in bruteforce.minimal_cut_sets(m, 3)}
            b = {frozenset(c) for c in enumerate_mcs(m, 3)}
            assert a == b, (len(a), len(b))
        else:
            done += 1


if __name__ == "__main__":
    test_fast_equals_bruteforce()
    print("ok")
