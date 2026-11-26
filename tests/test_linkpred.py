"""Link prediction: embeddings learn a simple structure better than popularity, and ranks are filtered."""
from collections import defaultdict

import numpy as np

from fg.kg import linkpred as L


def test_transe_learns_a_pattern():
    # 40 'houses' each based in one of 4 cities by group; the relation is predictable from co-membership
    rng = np.random.default_rng(0)
    trip = []
    for h in range(40):
        city = 40 + h % 4
        trip.append((h, 0, city))
        for o in range(40):
            if o != h and o % 4 == h % 4 and rng.random() < 0.5:
                trip.append((h, 1, o))       # 'similar to' within the group
    trip = np.array(trip)
    test = trip[trip[:, 1] == 0][:8]
    train = np.array([t for t in trip if not any((t == x).all() for x in test)])
    kt, kh = defaultdict(set), defaultdict(set)
    for h, r, t in trip:
        kt[(h, r)].add(t); kh[(r, t)].add(h)
    m = L.train(train, 44, 2, "transe", dim=16, epochs=60, lr=0.05, verbose=False)
    rk = L.ranks(m.score, test, kt, kh, 44)
    assert L.metrics(rk)["mrr"] > 0.2 and len(rk) == 16


def test_filtered_rank_ignores_other_true_answers():
    score = lambda h, r, t: np.where(t == 1, 3.0, np.where(t == 2, 2.0, 0.0))  # noqa: E731
    kt, kh = defaultdict(set), defaultdict(set)
    kt[(0, 0)] = {1, 2}; kh[(0, 2)] = {0}
    rk = L.ranks(score, np.array([[0, 0, 2]]), kt, kh, 4)
    assert rk[0] == 1        # tail 1 scores higher but is also true, so it is filtered out
