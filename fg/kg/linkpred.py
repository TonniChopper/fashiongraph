"""Link prediction with knowledge-graph embeddings (TransE and DistMult), in plain numpy.

Every node and relation gets a vector; training makes true triples score higher than corrupted ones (head or
tail replaced by a random node). Evaluation follows the standard filtered protocol: for each held-out triple,
rank the true tail (and head) among all nodes, ignoring other known true answers; report MRR and Hits@1/3/10.
A popularity baseline (rank objects by how often they appear with that relation) shows whether the
embeddings learn more than "popular answers are popular".

Predictions are not added to the graph. ``predict`` writes the best new candidates for a few relations,
type-checked against the ontology, to the table ``predicted`` with their score and rank; the RDF export puts
them in their own named graph.

    python -m fg.kg.linkpred eval                # train on 90%, early stopping on 5% validation, report on 5% test
    python -m fg.kg.linkpred predict             # train on everything, write table `predicted`
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from fg.kg.ontology import RELATIONS

DB = Path("data/kg/fashion_kg.sqlite")
#: Relations worth predicting: style signatures, influences, outfit pairs, street pairings.
TARGETS = ("known_for", "influenced_by", "goes_with", "worn_with", "has_aesthetic")


def load(db: Path = DB):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT subject_key, subject_type, relation, object_key, object_type FROM triples").fetchall()
    con.close()
    ents, rels, types = {}, {}, {}
    trip = []
    for s, st, r, o, ot in rows:
        for k, t in ((s, st), (o, ot)):
            if k not in ents:
                ents[k] = len(ents)
                types[k] = t
        rels.setdefault(r, len(rels))
        trip.append((ents[s], rels[r], ents[o]))
    return np.array(trip, dtype=np.int64), ents, rels, types


class Model:
    def __init__(self, kind: str, n_e: int, n_r: int, dim: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.kind, self.rng = kind, rng
        self.E = rng.normal(0, 0.1, (n_e, dim)).astype(np.float32)
        self.R = rng.normal(0, 0.1, (n_r, dim)).astype(np.float32)
        self.gE, self.gR = np.zeros_like(self.E) + 1e-8, np.zeros_like(self.R) + 1e-8

    def score(self, h, r, t):
        if self.kind == "transe":
            return -np.sum((self.E[h] + self.R[r] - self.E[t]) ** 2, axis=-1)
        return np.sum(self.E[h] * self.R[r] * self.E[t], axis=-1)

    def grads(self, h, r, t, g):
        """d score / d (h, r, t), scaled by the loss gradient g (one per triple)."""
        g = g[:, None]
        if self.kind == "transe":
            d = self.E[h] + self.R[r] - self.E[t]
            return -2 * d * g, -2 * d * g, 2 * d * g
        return self.R[r] * self.E[t] * g, self.E[h] * self.E[t] * g, self.E[h] * self.R[r] * g

    def step(self, pos, n_neg: int, lr: float, l2: float):
        h, r, t = pos[:, 0], pos[:, 1], pos[:, 2]
        k = len(pos) * n_neg
        nh, nr, nt = np.repeat(h, n_neg), np.repeat(r, n_neg), np.repeat(t, n_neg)
        corrupt = self.rng.integers(0, len(self.E), k)
        head = self.rng.random(k) < 0.5
        nh = np.where(head, corrupt, nh)
        nt = np.where(head, nt, corrupt)
        sp, sn = self.score(h, r, t), self.score(nh, nr, nt)
        # logistic loss: softplus(-s_pos) + mean softplus(s_neg); d/ds
        gp = -1 / (1 + np.exp(sp.clip(-30, 30)))
        gn = (1 / (1 + np.exp(-sn.clip(-30, 30)))) / n_neg
        loss = np.mean(np.logaddexp(0, -sp)) + np.mean(np.logaddexp(0, sn)) * 1.0
        for (a, b, c), gg in (((h, r, t), gp), ((nh, nr, nt), gn)):
            dh, dr, dt = self.grads(a, b, c, gg)
            for idx, grad, P, G in ((a, dh, self.E, self.gE), (c, dt, self.E, self.gE), (b, dr, self.R, self.gR)):
                grad = grad + l2 * P[idx]
                np.add.at(G, idx, grad ** 2)
                np.add.at(P, idx, -lr * grad / np.sqrt(G[idx]))
        if self.kind == "transe":
            self.E /= np.maximum(1, np.linalg.norm(self.E, axis=1, keepdims=True))
        return loss


def train(trip, n_e, n_r, kind="distmult", dim=64, epochs=60, batch=1024, n_neg=8, lr=0.1, l2=1e-4, seed=0,
          val=None, known=None, verbose=True):
    """Adagrad on the logistic loss. With ``val`` (and ``known`` = (known_t, known_h)), the validation MRR is
    checked every 10 epochs and the best weights are kept (early stopping)."""
    m = Model(kind, n_e, n_r, dim, seed)
    rng = np.random.default_rng(seed)
    best = (-1.0, m.E.copy(), m.R.copy(), 0)
    for ep in range(epochs):
        idx = rng.permutation(len(trip))
        loss = np.mean([m.step(trip[idx[i:i + batch]], n_neg, lr, l2) for i in range(0, len(idx), batch)])
        if val is not None and (ep + 1) % 10 == 0:
            mrr = metrics(ranks(m.score, val, *known, n_e))["mrr"]
            if mrr > best[0]:
                best = (mrr, m.E.copy(), m.R.copy(), ep + 1)
            if verbose:
                print(f"  {kind} epoch {ep + 1}: loss {loss:.3f}, validation MRR {mrr:.3f}")
    if val is not None:
        m.E, m.R = best[1], best[2]
        m.best_epoch = best[3]
    return m


def ranks(score_fn, test, known_t, known_h, n_e):
    """Filtered ranks of the true tail and the true head for every test triple."""
    out = []
    allv = np.arange(n_e)
    for h, r, t in test:
        s = score_fn(np.full(n_e, h), np.full(n_e, r), allv)
        mask = np.zeros(n_e, bool); mask[list(known_t[(h, r)] - {t})] = True
        out.append(1 + int(np.sum((s > s[t]) & ~mask)))
        s = score_fn(allv, np.full(n_e, r), np.full(n_e, t))
        mask = np.zeros(n_e, bool); mask[list(known_h[(r, t)] - {h})] = True
        out.append(1 + int(np.sum((s > s[h]) & ~mask)))
    return np.array(out)


def metrics(rk):
    return dict(mrr=float(np.mean(1 / rk)), hits1=float(np.mean(rk <= 1)), hits3=float(np.mean(rk <= 3)),
                hits10=float(np.mean(rk <= 10)), n=int(len(rk)))


def evaluate(db: Path = DB, out: str = "experiments/out/kg_linkpred.json", seed: int = 0, epochs: int = 60) -> dict:
    trip, ents, rels, _ = load(db)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(trip))
    n_test = len(trip) // 20
    test, val, train_ = trip[idx[:n_test]], trip[idx[n_test:2 * n_test]], trip[idx[2 * n_test:]]
    seen = set(train_[:, 0]) | set(train_[:, 2])
    test = np.array([x for x in test if x[0] in seen and x[2] in seen])
    val = np.array([x for x in val if x[0] in seen and x[2] in seen])[:400]
    known_t, known_h = defaultdict(set), defaultdict(set)
    for h, r, t in trip:
        known_t[(h, r)].add(t); known_h[(r, t)].add(h)
    # popularity baseline: how often a node is the object (subject) of the relation in training
    pop_o, pop_s = np.zeros((len(rels), len(ents))), np.zeros((len(rels), len(ents)))
    np.add.at(pop_o, (train_[:, 1], train_[:, 2]), 1)
    np.add.at(pop_s, (train_[:, 1], train_[:, 0]), 1)

    def pop(h, r, t):  # scores tails when h is fixed (all equal), heads when t is fixed
        return pop_o[r, t] if np.all(h == h[0]) and not np.all(t == t[0]) else pop_s[r, h]
    res = {"triples": int(len(trip)), "test": int(len(test)), "popularity": metrics(ranks(pop, test, known_t, known_h, len(ents)))}
    for kind, lr in (("transe", 0.05), ("distmult", 0.1)):
        t0 = time.time()
        m = train(train_, len(ents), len(rels), kind, epochs=epochs, lr=lr, seed=seed, val=val, known=(known_t, known_h))
        res[kind] = metrics(ranks(m.score, test, known_t, known_h, len(ents)))
        res[kind].update(seconds=round(time.time() - t0, 1), best_epoch=m.best_epoch)
        print(kind, res[kind])
    print("popularity", res["popularity"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    return res


def predict(db: Path = DB, kind: str = "transe", per_head: int = 1, min_pct: float = 0.9, epochs: int = 10,
            write_db: Path | None = None) -> list[tuple]:
    """Train on all triples; for each head of a TARGETS relation, the best type-valid tail not already linked.
    Kept if its score is above the ``min_pct`` quantile of the true triples' scores for that relation."""
    trip, ents, rels, types = load(db)
    inv = {v: k for k, v in ents.items()}
    m = train(trip, len(ents), len(rels), kind, epochs=epochs, lr=0.1 if kind == "distmult" else 0.05)
    known = defaultdict(set)
    for h, r, t in trip:
        known[(h, r)].add(t)
    out = []
    for rel in TARGETS:
        if rel not in rels:
            continue
        r = rels[rel]
        true = trip[trip[:, 1] == r]
        cut = np.quantile(m.score(true[:, 0], true[:, 1], true[:, 2]), min_pct)
        heads = sorted(set(true[:, 0]))
        ok_types = {o for _, o in RELATIONS[rel]}
        cand = np.array([i for i in range(len(ents)) if types[inv[i]] in ok_types])
        for h in heads:
            pairs = RELATIONS[rel]
            s = m.score(np.full(len(cand), h), np.full(len(cand), r), cand)
            for j in np.argsort(-s)[:10]:
                t = int(cand[j])
                if t == h or t in known[(h, r)] or (types[inv[h]], types[inv[t]]) not in pairs:
                    continue
                if s[j] >= cut:
                    out.append((inv[h], rel, inv[t], float(s[j])))
                break
    out.sort(key=lambda x: -x[3])
    if write_db:
        con = sqlite3.connect(write_db)
        con.execute("DROP TABLE IF EXISTS predicted")
        con.execute("CREATE TABLE predicted (subject_key TEXT, relation TEXT, object_key TEXT, score REAL, model TEXT)")
        con.executemany("INSERT INTO predicted VALUES (?,?,?,?,?)", [(*x, kind) for x in out])
        con.commit(); con.close()
    print(f"{len(out)} predicted triples")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    if a.cmd == "eval":
        evaluate(Path(a.db), epochs=a.epochs)
    else:
        for x in predict(Path(a.db), epochs=a.epochs, write_db=Path(a.db))[:30]:
            print(x)
