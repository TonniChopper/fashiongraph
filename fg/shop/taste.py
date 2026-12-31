"""Personal taste from likes and dislikes.

The Frozen Eye found that a person's own taste is not in the encoder and has to be elicited. This is
the smallest honest version of that: every ♥ / ✕ on a garment is remembered with its vector, and
results move towards what was liked and away from what was not. The weight grows with the number of
votes, so a single click nudges and a dozen steer. No training; votes survive the product leaving the shop.
"""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import numpy as np

from fg.config import settings
from fg.shop.heads import unit

MAX_WEIGHT = 0.8
PER_VOTE = 0.1


class Taste:
    """Votes in a small local SQLite file."""

    def __init__(self, path: str | Path | None = None) -> None:
        p = Path(path) if path else settings.data_dir / "shop" / "taste.sqlite"
        if str(p) != ":memory:":
            p.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(p), check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS votes (item_id INTEGER PRIMARY KEY, value INTEGER NOT NULL, "
                          "label TEXT, vector BLOB NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.conn.commit()

    def vote(self, item_id: int, value: int, vector: np.ndarray, label: str = "") -> None:
        """Stores +1 / −1 for an item; 0 takes the vote back."""
        with self._lock:
            if value == 0:
                self.conn.execute("DELETE FROM votes WHERE item_id = ?", (item_id,))
            else:
                self.conn.execute("INSERT OR REPLACE INTO votes (item_id, value, label, vector) VALUES (?, ?, ?, ?)",
                                  (item_id, 1 if value > 0 else -1, label,
                                   np.asarray(vector, np.float16).tobytes()))
            self.conn.commit()

    def clear(self) -> None:
        """Forgets every vote."""
        with self._lock:
            self.conn.execute("DELETE FROM votes")
            self.conn.commit()

    def votes(self) -> dict[int, int]:
        with self._lock:
            return dict(self.conn.execute("SELECT item_id, value FROM votes"))

    def scores(self, vectors: np.ndarray) -> np.ndarray:
        """A bonus per row of *vectors*, in standard deviations of the list, already weighted."""
        with self._lock:
            rows = self.conn.execute("SELECT value, vector FROM votes").fetchall()
        if not rows or len(vectors) < 2:
            return np.zeros(len(vectors), np.float32)
        raw = np.zeros(len(vectors), np.float32)
        for sign in (1, -1):
            liked = [np.frombuffer(v, np.float16).astype(np.float32) for val, v in rows if val == sign]
            if liked:
                raw += sign * (vectors @ unit(np.mean(liked, axis=0)))
        sd = float(raw.std())
        return (raw - raw.mean()) / sd * min(MAX_WEIGHT, PER_VOTE * len(rows)) if sd > 1e-6 else raw * 0
