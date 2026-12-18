import sys

DEFAULT_TYPES = ("A", "B", "C")

sys.setrecursionlimit(10000)


class FastMCS:
    def __init__(self, g, units, types=DEFAULT_TYPES):
        nodes = list(g.nodes)
        idx = {v: i for i, v in enumerate(nodes)}
        self.n = len(nodes)
        tbit = {t: 1 << k for k, t in enumerate(types)}
        self.mask = [tbit[g.nodes[v]["t"]] for v in nodes]
        self.full = (1 << len(types)) - 1
        self.edges = [(idx[a], idx[b]) for a, b in g.edges]
        eidx = {frozenset((a, b)): k for k, (a, b) in enumerate(g.edges)}
        self.adj = [[] for _ in range(self.n)]
        for k, (a, b) in enumerate(self.edges):
            self.adj[a].append((b, k))
            self.adj[b].append((a, k))
        self.u_edges = [frozenset(eidx[e] for e in u.edges if e in eidx) for u in units]
        self.u_nodes = [frozenset(idx[v] for v in u.nodes if v in idx) for u in units]
        self.m = len(units)
        self.single_edge_unit = {}
        self.other = []
        for j in range(self.m):
            if len(self.u_edges[j]) == 1 and not self.u_nodes[j]:
                (e,) = self.u_edges[j]
                self.single_edge_unit.setdefault(e, []).append(j)
            else:
                self.other.append(j)
        self.checks = 0

    def _dead(self, js):
        de, dn = set(), set()
        for j in js:
            de |= self.u_edges[j]
            dn |= self.u_nodes[j]
        return de, dn

    def split(self, js):
        self.checks += 1
        de, dn = self._dead(js)
        parent = list(range(self.n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for k, (a, b) in enumerate(self.edges):
            if k in de or a in dn or b in dn:
                continue
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        m = {}
        for v in range(self.n):
            if v not in dn:
                r = find(v)
                m[r] = m.get(r, 0) | self.mask[v]
        return sum(1 for x in m.values() if x == self.full) >= 2

    def bridges(self, js):
        de, dn = self._dead(js)
        n = self.n
        tin = [-1] * n
        low = [0] * n
        out = []
        timer = 0
        for s in range(n):
            if s in dn or tin[s] >= 0:
                continue
            tin[s] = low[s] = timer
            timer += 1
            stack = [(s, -1, iter(self.adj[s]))]
            while stack:
                v, pe, it = stack[-1]
                advanced = False
                for to, k in it:
                    if k == pe or k in de or to in dn:
                        continue
                    if tin[to] >= 0:
                        low[v] = min(low[v], tin[to])
                    else:
                        tin[to] = low[to] = timer
                        timer += 1
                        stack.append((to, k, iter(self.adj[to])))
                        advanced = True
                        break
                if not advanced:
                    stack.pop()
                    if stack:
                        p = stack[-1][0]
                        low[p] = min(low[p], low[v])
                        if low[v] > tin[p]:
                            out.append(pe)
        return out

    def candidates(self, js):
        c = list(self.other)
        for e in self.bridges(js):
            c.extend(self.single_edge_unit.get(e, ()))
        return c

    def enumerate(self, K=3):
        found = []
        s1 = set()
        for j in range(self.m):
            if self.split((j,)):
                found.append((j,))
                s1.add(j)
        if K < 2:
            return found
        s2 = set()
        rest = [j for j in range(self.m) if j not in s1]
        for a in rest:
            for c in self.candidates((a,)):
                if c <= a or c in s1:
                    continue
                if self.split((a, c)):
                    found.append((a, c))
                    s2.add((a, c))
        if K < 3:
            return found
        trip = set()

        def try3(t):
            t = tuple(sorted(t))
            if t in trip or len(set(t)) < 3:
                return
            a, b, c = t
            if a in s1 or b in s1 or c in s1 or (a, b) in s2 or (a, c) in s2 or (b, c) in s2:
                return
            if self.split(t):
                trip.add(t)
            else:
                trip.add(t)
                self._neg.add(t)

        self._neg = set()
        oth = [o for o in self.other if o not in s1]
        for x in range(len(oth)):
            for y in range(x + 1, len(oth)):
                o1, o2 = oth[x], oth[y]
                if (min(o1, o2), max(o1, o2)) in s2:
                    continue
                for c in self.candidates((o1, o2)):
                    try3((o1, o2, c))
        for o in oth:
            self._edge_pairs((o,), try3)
        for e_a, js_a in self.single_edge_unit.items():
            for a in js_a:
                if a not in s1:
                    self._edge_pairs((a,), try3)
        found.extend(sorted(t for t in trip if t not in self._neg))
        return found

    def _edge_pairs(self, js, try3):
        a = js[0]
        groups = {}
        for e, lab in self.cycle_labels(js).items():
            if e in self.single_edge_unit:
                groups.setdefault(lab, []).append(e)
        for es in groups.values():
            for i in range(len(es)):
                for k in range(i + 1, len(es)):
                    for b in self.single_edge_unit[es[i]]:
                        for c in self.single_edge_unit[es[k]]:
                            try3((a, b, c))

    def cycle_labels(self, js, seed=12345):
        import random
        rnd = random.Random(seed)
        de, dn = self._dead(js)
        n = self.n
        parent_e = [-1] * n
        order = []
        seen = [False] * n
        x = [0] * n
        lab = {}
        for s in range(n):
            if s in dn or seen[s]:
                continue
            seen[s] = True
            st = [s]
            while st:
                v = st.pop()
                order.append(v)
                for to, k in self.adj[v]:
                    if k in de or to in dn or k == parent_e[v]:
                        continue
                    if not seen[to]:
                        seen[to] = True
                        parent_e[to] = k
                        st.append(to)
        tree = set(k for k in parent_e if k >= 0)
        for k, (a, b) in enumerate(self.edges):
            if k in de or a in dn or b in dn or k in tree:
                continue
            r = rnd.getrandbits(64)
            lab[k] = r
            x[a] ^= r
            x[b] ^= r
        for v in reversed(order):
            k = parent_e[v]
            if k >= 0:
                lab[k] = x[v]
                a, b = self.edges[k]
                p = a if b == v else b
                x[p] ^= x[v]
        return lab

def minimal_cut_sets(g, units, K=3, types=DEFAULT_TYPES):
    return FastMCS(g, units, types).enumerate(K)
