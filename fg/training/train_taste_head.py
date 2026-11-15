"""Train the body-blind taste head on Surrey pairwise judgments (numpy only).

Surrey has 266 studio photographs, each digitally altered into four body shapes. For every
base photograph the mean of its four sibling embeddings is the **outfit code** and each
image's deviation from that mean is its **body code**. We

1. take the top principal directions of the body codes as the *body subspace*,
2. fit a Bradley-Terry utility on outfit codes (PCA, Newton's method, all ten annotators
   pooled), and map it back to embedding space,
3. at inference project the body subspace out of an image embedding before scoring.

Before fitting on everything, the script cross-validates on held-out base photographs and
prints accuracy (all pairs and same-body pairs) and the mean score per body shape, which
should be flat for a body-blind head.

    python -m fg.training.train_taste_head
    python -m fg.training.train_taste_head --seeds 10 --k-outfit 200 --k-body 32

Needs ``data/embeddings/surrey_fashionsiglip.npz`` (``experiments/embed_surrey.py``) and the
raw dataset in ``data/raw/surrey-aesthetics``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from fg.config import settings
from fg.training.pair_sources import parse_surrey_pair_lines
from fg.vision.aesthetics import TasteHead

logger: logging.Logger = logging.getLogger(__name__)

BODY = ["apple", "column", "hourglass", "pear"]


def load_surrey(emb_path: Path, surrey_dir: Path) -> dict:
    """Embeddings, labels, base-photo ids and pooled votes of the Surrey dataset."""
    d = np.load(emb_path, allow_pickle=True)
    names = [str(n) for n in d["names"]]
    idx = {n: i for i, n in enumerate(names)}
    cfg = {}
    for i, line in enumerate((surrey_dir / "config_state_table.txt").read_text().splitlines()):
        p = line.split()
        if i and len(p) >= 4:
            cfg[p[0]] = (int(p[1]), int(p[2]), int(p[3]))
    cid = [n.split("_")[0] for n in names]
    k = np.array([int(n.split("_")[1].split(".")[0]) for n in names])
    lab = np.array([cfg[c] for c in cid])                      # (body, top, bottom), 1-based
    _, base = np.unique(lab[:, 1] * 10000 + lab[:, 2] * 1000 + k, return_inverse=True)
    A, B, Y = [], [], []
    for f in sorted((surrey_dir / "aesthetic_comparisons").glob("aesthetic_[0-9][0-9].txt")):
        for a, b, w in parse_surrey_pair_lines(f.read_text().splitlines()):
            A.append(idx[a]); B.append(idx[b]); Y.append(1.0 if w == 1 else 0.0)
    return dict(E=d["embeddings"].astype(np.float64), body=lab[:, 0] - 1, base=base,
                A=np.array(A), B=np.array(B), Y=np.array(Y))


def newton_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 30) -> np.ndarray:
    """L2-regularised logistic regression without intercept, solved to convergence."""
    n, dm = X.shape
    w = np.zeros(dm)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ w)))
        W = p * (1 - p) + 1e-9
        step = np.linalg.solve((X.T * W) @ X / n + l2 * np.eye(dm), X.T @ (p - y) / n + l2 * w)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def fit_head(E: np.ndarray, base: np.ndarray, A: np.ndarray, B: np.ndarray, Y: np.ndarray,
             train: np.ndarray, k_outfit: int = 200, k_body: int = 32, l2: float = 1e-2) -> TasteHead:
    """Fits the head on votes whose two images are both in ``train`` (boolean over images)."""
    nb = int(base.max()) + 1
    G = np.zeros((nb, E.shape[1]))
    np.add.at(G, base, E)
    G /= np.maximum(np.bincount(base, minlength=nb), 1)[:, None]
    outfit, bodycode = G[base], E - G[base]
    mean = E[train].mean(0)
    Vb = np.linalg.svd(bodycode[train] - bodycode[train].mean(0), full_matrices=False)[2][:k_body].T
    Xo = outfit - mean
    Xo = Xo - (Xo @ Vb) @ Vb.T if k_body else Xo              # outfit codes, body directions removed
    Vo = np.linalg.svd(Xo[train], full_matrices=False)[2][:k_outfit].T
    Z = Xo @ Vo
    sd = Z[train].std(0) + 1e-8
    Z = Z / sd
    m = train[A] & train[B]
    w_pca = newton_logistic(Z[A[m]] - Z[B[m]], Y[m], l2)
    w = Vo @ (w_pca / sd)                                       # back to embedding space
    head = TasteHead(mean, Vb, w, np.zeros(0))
    head.reference = np.sort(np.array([head.utility(e) for e in E[train]]))
    return head


def cross_validate(D: dict, seeds: int, k_outfit: int, k_body: int) -> dict:
    """Held-out base photographs: pair accuracy, same-body accuracy, mean score per body."""
    E, base, A, B, Y, body = D["E"], D["base"], D["A"], D["B"], D["Y"], D["body"]
    nb = int(base.max()) + 1
    acc, same, per_body = [], [], []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        tb = np.zeros(nb, bool)
        tb[rng.permutation(nb)[: nb // 5]] = True
        test = tb[base]
        head = fit_head(E, base, A, B, Y, ~test, k_outfit, k_body)
        u = np.array([head.utility(e) for e in E])
        m = test[A] & test[B]
        correct = ((u[A] - u[B]) > 0) == (Y > 0.5)
        acc.append(correct[m].mean())
        same.append(correct[m & (body[A] == body[B])].mean())
        sc = np.array([head.score(e) for e in E])
        per_body.append([sc[test & (body == b)].mean() for b in range(4)])
    pb = np.array(per_body)
    return dict(acc=(float(np.mean(acc)), float(np.std(acc))),
                same_body=(float(np.mean(same)), float(np.std(same))),
                score_by_body={BODY[b]: round(float(pb[:, b].mean()), 3) for b in range(4)})


def train(seeds: int = 5, k_outfit: int = 200, k_body: int = 32,
          emb_path: str | Path | None = None, surrey_dir: str | Path | None = None,
          out_path: str | Path | None = None) -> Path:
    """Cross-validates, then fits on all of Surrey and saves the head."""
    emb_path = Path(emb_path) if emb_path else settings.embeddings_dir / "surrey_fashionsiglip.npz"
    surrey_dir = Path(surrey_dir) if surrey_dir else settings.embeddings_dir.parent / "raw" / "surrey-aesthetics"
    D = load_surrey(emb_path, surrey_dir)
    logger.info("Surrey: %d images, %d base photos, %d votes", len(D["E"]), D["base"].max() + 1, len(D["Y"]))
    if seeds:
        cv = cross_validate(D, seeds, k_outfit, k_body)
        logger.info("held-out base photos (%d splits): votes %.3f ± %.3f, same-body pairs %.3f ± %.3f",
                    seeds, *cv["acc"], *cv["same_body"])
        logger.info("mean score by body shape on held-out looks (flat = body-blind): %s", cv["score_by_body"])
    head = fit_head(D["E"], D["base"], D["A"], D["B"], D["Y"], np.ones(len(D["E"]), bool), k_outfit, k_body)
    path = head.save(out_path)
    logger.info("Saved taste head → %s", path)
    return path


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Train the body-blind taste head.")
    p.add_argument("--seeds", type=int, default=5, help="cross-validation splits (0 = skip)")
    p.add_argument("--k-outfit", type=int, default=200)
    p.add_argument("--k-body", type=int, default=32)
    p.add_argument("--embeddings", default=None)
    p.add_argument("--surrey", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    train(a.seeds, a.k_outfit, a.k_body, a.embeddings, a.surrey, a.out)


if __name__ == "__main__":
    main()
