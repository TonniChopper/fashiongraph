"""
Temporal GNN for runway trends: does a graph over concepts help predict next season?

Series: for every visual concept (fg.kg.temporal, 197 concepts) the market-wide mean z of all
shows in a season (spring = spring + resort, fall = fall + pre-fall), 1996–2023 (~56 seasons).
Model: fg.models.temporal_gnn.TemporalFashionGNN (GCN per season -> GRU + global time attention
-> next-season score), on the last `--window` seasons. Targets are scaled to [0, 1] per concept with
training-period statistics (the model ends in a sigmoid).

Rolling origin: for every test season from 2010 on, the model is trained only on windows whose
target is earlier. Compared on the same seasons:
  persistence           next = last
  same season last year next = the value two seasons ago (seasonality alone)
  ridge                 next from last season, same season a year ago, last 3 and long-run mean
  GNN, no edges         TemporalFashionGNN with self-loops only (temporal model alone)
  GNN, KG edges         edges between concepts linked in the non-visual KG
  GNN, visual edges     each concept's 10 most co-expressed concepts in training shows

Metrics: MAE relative to persistence, Spearman between predicted and actual change across concepts.

    pip install torch_geometric
    python experiments/trend_gnn.py                 # ~5–15 min on CPU / MPS
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from experiments.trend_backtest import kg_graph, visual_graph  # noqa: E402
from fg.kg.temporal import load  # noqa: E402

OUT = "experiments/out/trend_gnn_results.json"


def season_series(Z, shows):
    key = []
    for s in shows:
        if s["year"] <= 0:
            key.append(None); continue
        half = 1 if (s["season"] == "fall" or s["type"] == "pre-fall") else 0
        key.append(s["year"] * 2 + half)
    ks = sorted({k for k in key if k is not None})
    pos = {k: i for i, k in enumerate(ks)}
    S = np.zeros((len(ks), Z.shape[1])); n = np.zeros(len(ks))
    for i, k in enumerate(key):
        if k is not None:
            S[pos[k]] += Z[i]; n[pos[k]] += 1
    return S / n[:, None], np.array(ks), n


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def edge_index_from(A):
    import torch
    A = ((A + A.T) > 0).astype(float)
    np.fill_diagonal(A, 1)
    r, c = np.nonzero(A)
    return torch.tensor(np.stack([r, c]), dtype=torch.long)


def train_gnn(M, t_end, window, edge_index, epochs, seed, hidden=32):
    """Fit on windows predicting seasons 1..t_end-1 (all strictly before the test season t_end)."""
    import torch
    from fg.models.temporal_gnn import TemporalFashionGNN
    torch.manual_seed(seed)
    lo, hi = M[:t_end].min(0), M[:t_end].max(0)
    sc = lambda x: (x - lo) / (hi - lo + 1e-8)          # noqa: E731
    X = torch.tensor(sc(M), dtype=torch.float32)
    model = TemporalFashionGNN(num_nodes=M.shape[1], hidden_dim=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    targets = list(range(window, t_end))
    for _ in range(epochs):
        for t in np.random.default_rng(seed + _).permutation(targets):
            pred = model([X[i] for i in range(t - window, t)], edge_index)
            loss = torch.mean((pred - X[t]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = model([X[i] for i in range(t_end - window, t_end)], edge_index).numpy()
    return lo + p * (hi - lo)


def ridge_pred(M, t_end, l2=1.0):
    # last season, same season a year ago (seasonality), last 3 seasons, long-run mean
    feats = lambda t: np.c_[M[t - 1], M[t - 2], M[t - 3:t].mean(0), M[:t].mean(0)]   # noqa: E731
    X = np.concatenate([feats(t) for t in range(3, t_end)]); y = np.concatenate([M[t] for t in range(3, t_end)])
    Xb = np.c_[np.ones(len(X)), X]
    w = np.linalg.solve(Xb.T @ Xb + l2 * np.eye(Xb.shape[1]), Xb.T @ y)
    return np.c_[np.ones(M.shape[1]), feats(t_end)] @ w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-test-year", type=int, default=2010)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    Z, terms, types, shows = load()
    M, ks, n = season_series(Z, shows)
    keep = n >= 10                                     # seasons with enough shows
    M, ks = M[keep], ks[keep]
    A_kg, covered = kg_graph(terms)
    E_none = edge_index_from(np.zeros((len(terms), len(terms))))
    E_kg = edge_index_from(A_kg)
    print(f"{len(ks)} seasons {ks[0] // 2}–{ks[-1] // 2}, {len(terms)} concepts, KG edges {int(A_kg.sum() / 2)}")
    res = {m: {"mae_ratio": [], "spearman_change": []} for m in
           ("same season last year", "ridge", "GNN, no edges", "GNN, KG edges", "GNN, visual edges")}
    for t_end in range(len(ks)):
        if ks[t_end] // 2 < a.first_test_year or t_end < a.window + 4:
            continue
        year = ks[t_end] // 2
        tr = np.array([0 < s["year"] < year for s in shows])
        E_vis = edge_index_from(visual_graph(Z[tr]))
        act = M[t_end] - M[t_end - 1]
        mae_p = np.abs(act).mean()
        preds = {"same season last year": M[t_end - 2], "ridge": ridge_pred(M, t_end)}
        for name, E in (("GNN, no edges", E_none), ("GNN, KG edges", E_kg), ("GNN, visual edges", E_vis)):
            preds[name] = np.mean([train_gnn(M, t_end, a.window, E, a.epochs, s) for s in range(a.seeds)], 0)
        line = []
        for name, p in preds.items():
            res[name]["mae_ratio"].append(float(np.abs(M[t_end] - p).mean() / mae_p))
            res[name]["spearman_change"].append(spearman(p - M[t_end - 1], act))
            line.append(f"{name} {res[name]['spearman_change'][-1]:+.2f}")
        print(f"{year} {'fall' if ks[t_end] % 2 else 'spring'}: " + " | ".join(line), flush=True)
    summary = {m: {k: (round(float(np.mean(v)), 3), round(float(np.std(v)), 3)) for k, v in d.items()}
               for m, d in res.items()}
    for x in ("GNN, KG edges", "GNN, visual edges"):
        d = np.array(res[x]["spearman_change"]) - np.array(res["GNN, no edges"]["spearman_change"])
        summary[f"paired {x} - no edges"] = (round(float(d.mean()), 4), round(float(d.std()), 4))
    print(json.dumps(summary, indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
