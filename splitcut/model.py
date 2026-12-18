import json
from dataclasses import dataclass, field

import networkx as nx


@dataclass(frozen=True)
class Unit:
    name: str
    q: float
    edges: frozenset = frozenset()
    nodes: frozenset = frozenset()


@dataclass
class Model:
    g: nx.Graph
    units: list
    types: tuple = ("A", "B", "C")
    meta: dict = field(default_factory=dict)


def load(path):
    with open(path, encoding="utf-8") as fh:
        spec = json.load(fh)
    return from_dict(spec)


def from_dict(spec):
    g = nx.Graph()
    for nd in spec["nodes"]:
        g.add_node(nd["id"], t=nd["type"], site=nd.get("site"), host=nd.get("host"),
                   feeder=nd.get("feeder"))
    for a, b in spec["edges"]:
        if a not in g or b not in g:
            raise ValueError(f"edge {a}-{b} refers to an unknown node")
        g.add_edge(a, b)
    types = tuple(spec.get("types") or sorted({d["t"] for _, d in g.nodes(data=True)}))
    units = []
    auto = spec.get("auto_units", {})
    over = spec.get("q_override", {})

    def add(name, q, edges=(), nodes=()):
        units.append(Unit(name, float(over.get(name, q)),
                          frozenset(frozenset(e) for e in edges), frozenset(nodes)))

    if "link" in auto:
        ql = auto["link"]
        for a, b in g.edges:
            inter = g.nodes[a]["site"] != g.nodes[b]["site"]
            q = ql if not isinstance(ql, dict) else ql["inter" if inter else "intra"]
            add(f"link {a}-{b}", q, edges=[(a, b)])
    if "channel" in auto:
        by = {}
        for a, b in g.edges:
            sa, sb = g.nodes[a]["site"], g.nodes[b]["site"]
            if sa != sb:
                by.setdefault(tuple(sorted((str(sa), str(sb)))), []).append((a, b))
        for (sa, sb), es in sorted(by.items()):
            add(f"channel {sa}-{sb}", auto["channel"], edges=es)
    if "host" in auto:
        by = {}
        for v, d in g.nodes(data=True):
            if d["host"] is not None:
                by.setdefault(d["host"], []).append(v)
        for h, vs in sorted(by.items()):
            add(f"host {h}", auto["host"], nodes=vs)
    if "feeder" in auto:
        by = {}
        for v, d in g.nodes(data=True):
            if d["feeder"] is not None:
                by.setdefault(d["feeder"], []).append(v)
        for f, vs in sorted(by.items()):
            add(f"feeder {f}", auto["feeder"], nodes=vs)
    for u in spec.get("units", []):
        add(u["name"], u["q"], edges=[tuple(e) for e in u.get("edges", [])], nodes=u.get("nodes", []))
    names = [u.name for u in units]
    if len(set(names)) != len(names):
        raise ValueError("duplicate unit names")
    return Model(g, units, types, spec.get("meta", {}))


def islands(g, types):
    need = set(types)
    return sum(1 for comp in nx.connected_components(g)
               if {g.nodes[v]["t"] for v in comp} >= need)


def is_split(model, failed):
    h = model.g.copy()
    for j in failed:
        u = model.units[j]
        h.remove_edges_from(tuple(e) for e in u.edges)
        h.remove_nodes_from(u.nodes)
    return islands(h, model.types) >= 2
