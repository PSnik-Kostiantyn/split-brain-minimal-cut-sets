import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(8)
CRIT = -6.9


def load(name):
    return pickle.load(open(f"results/gnn_{name}.pkl", "rb"))


def norm_x(X):
    X = X.copy()
    X[:, 3:6] = np.log1p(X[:, 3:6])
    return X


def norm_e(EF):
    EF = EF.copy()
    EF[:, 1] = np.log1p(EF[:, 1])
    EF[:, 3] = np.log1p(EF[:, 3])
    EF[:, 5] = np.sqrt(EF[:, 5])
    return EF


def edge_table(r):
    X, EI, EF = norm_x(r["X"]), r["EI"], norm_e(r["EF"])
    a, b = X[EI[0]], X[EI[1]]
    return np.concatenate([EF, a + b, np.abs(a - b)], axis=1)


class GINE(nn.Module):
    def __init__(self, dx=10, de=6, h=64, layers=4):
        super().__init__()
        self.inp = nn.Linear(dx, h)
        self.edge = nn.ModuleList([nn.Linear(de, h) for _ in range(layers)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
                                  for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(h) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(3 * h + de, h), nn.ReLU(), nn.Linear(h, 2))

    def forward(self, X, EI, EF):
        h = self.inp(X)
        src = torch.cat([EI[0], EI[1]])
        dst = torch.cat([EI[1], EI[0]])
        for lin, mlp, nrm in zip(self.edge, self.mlp, self.norm):
            e = lin(EF)
            msg = torch.relu(h[src] + torch.cat([e, e]))
            agg = torch.zeros_like(h).index_add_(0, dst, msg)
            h = nrm(h + mlp(h + agg))
        a, b = h[EI[0]], h[EI[1]]
        out = self.head(torch.cat([a + b, torch.abs(a - b), a * b, EF], 1))
        return out[:, 0], out[:, 1]


def to_t(r):
    return (torch.tensor(norm_x(r["X"])), torch.tensor(r["EI"]), torch.tensor(norm_e(r["EF"])),
            torch.tensor(r["y"]))


def batch(rs):
    Xs, EIs, EFs, ys, off = [], [], [], [], 0
    for r in rs:
        X, EI, EF, y = to_t(r)
        Xs.append(X); EIs.append(EI + off); EFs.append(EF); ys.append(y)
        off += X.shape[0]
    return torch.cat(Xs), torch.cat(EIs, 1), torch.cat(EFs), torch.cat(ys)


def train_gnn(tr, va, epochs=60, bs=32):
    model = GINE()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    pos = sum(int((r["y"] > CRIT).sum()) for r in tr)
    tot = sum(len(r["y"]) for r in tr)
    pw = torch.tensor((tot - pos) / max(pos, 1))
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        idx = np.random.permutation(len(tr))
        for k in range(0, len(idx), bs):
            X, EI, EF, y = batch([tr[i] for i in idx[k:k + bs]])
            logit, reg = model(X, EI, EF)
            crit = (y > CRIT).float()
            loss = bce(logit, crit)
            if crit.sum() > 0:
                loss = loss + ((reg - y)[crit > 0] ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        ap = evaluate(lambda r: predict_gnn(model, r), va)["ap"]
        if ap > best:
            best, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  епоха {ep}: val AP {ap:.3f}", flush=True)
    model.load_state_dict(best_state)
    return model


def predict_gnn(model, r):
    model.eval()
    with torch.no_grad():
        X, EI, EF, _ = to_t(r)
        logit, reg = model(X, EI, EF)
    return logit.numpy(), reg.numpy()


def evaluate(pred, data):
    aps, rps, sps, ts = [], [], [], []
    for r in data:
        crit = r["y"] > CRIT
        t = time.perf_counter()
        s, reg = pred(r)
        ts.append(time.perf_counter() - t)
        if crit.sum() == 0:
            continue
        aps.append(average_precision_score(crit, s))
        k = int(crit.sum())
        top = np.argsort(-s)[:k]
        rps.append(crit[top].mean())
        if reg is not None and k >= 3:
            sps.append(spearmanr(reg[crit], r["y"][crit]).correlation)
    sps = [x for x in sps if not np.isnan(x)]
    return {"ap": float(np.mean(aps)), "rprec": float(np.mean(rps)),
            "spearman": float(np.mean(sps)) if sps else float("nan"),
            "ms": 1000 * float(np.mean(ts)), "graphs": len(aps)}


if __name__ == "__main__":
    tr, va, te = load("train"), load("val"), load("test")
    print(f"навчання {len(tr)} графів, валідація {len(va)}, тест {len(te)} "
          f"(вузлів {min(r['n'] for r in te)}-{max(r['n'] for r in te)})")
    pos = np.mean([np.mean(r["y"] > CRIT) for r in te])
    print(f"частка критичних зв'язків у тесті {100 * pos:.1f}%; "
          f"точний MCS на тестовому графі в середньому {np.mean([r['t_mcs'] for r in te]):.1f} с")
    res = {}
    res["betweenness"] = evaluate(lambda r: (r["EF"][:, 5], r["EF"][:, 5]), te)
    res["cut-rule"] = evaluate(lambda r: (2 * r["EF"][:, 0] + (r["EF"][:, 1] > 0) + 1e-3 * r["EF"][:, 5], None), te)
    Xg = np.concatenate([edge_table(r) for r in tr])
    yg = np.concatenate([r["y"] > CRIT for r in tr])
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight="balanced").fit(Xg, yg)
    res["GBM"] = evaluate(lambda r: (gbm.predict_proba(edge_table(r))[:, 1], None), te)
    print("навчання GNN", flush=True)
    model = train_gnn(tr, va)
    torch.save(model.state_dict(), "results/gnn_model.pt")
    res["GNN"] = evaluate(lambda r: predict_gnn(model, r), te)
    res["GNN (val, той самий масштаб)"] = evaluate(lambda r: predict_gnn(model, r), va)
    print("\nметод              PR-AUC  R-prec  Спірмен(I_e)  мс/граф")
    for k, v in res.items():
        print(f"{k:28s} {v['ap']:.3f}  {v['rprec']:.3f}  {v['spearman']:.3f}  {v['ms']:.1f}")
    import json
    json.dump(res, open("results/gnn_results.json", "w"), indent=1, ensure_ascii=False)
