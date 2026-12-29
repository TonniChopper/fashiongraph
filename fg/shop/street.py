"""48,000 street photos (Fashion144k) as references: what real people wear, already embedded.

File names say what is in the picture ("light-yellow-vintage-dress-brown-vintage-bag"), so plain words
find photos without any model; the image–text vectors add everything the names do not say.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from fg.config import settings
from fg.shop.heads import unit

_JUNK = re.compile(r"^\d+-|_\d+\.jpg$|\.jpg$")


class StreetPhotos:
    """Search and vectors; loaded on first use (about a second)."""

    def __init__(self, names: list[str], vectors: np.ndarray, folder: Path | None = None) -> None:
        self.names, self.V, self.folder = names, vectors, folder
        self.label = [_JUNK.sub("", _JUNK.sub("", n)).replace("-", " ") for n in names]
        self._mean = vectors.mean(0) if len(vectors) else 0

    @classmethod
    def load(cls) -> "StreetPhotos | None":
        path = settings.embeddings_dir / "fashion144k_fashionsiglip.npz"
        folder = settings.data_dir / "raw" / "fashion144k" / "Fashion144k_v1" / "photos"
        if not path.exists() or not folder.exists():
            return None
        z = np.load(path, allow_pickle=True)
        return cls([str(n) for n in z["names"]], z["embeddings"].astype(np.float32), folder)

    def path(self, i: int) -> Path | None:
        if self.folder is None or not 0 <= i < len(self.names):
            return None
        p = self.folder / self.names[i]
        return p if p.exists() else None

    def search(self, words: str = "", vector: np.ndarray | None = None, n: int = 24) -> list[dict]:
        """The best photos for *words* (literal, in the label) and *vector*; a fixed mix if both are empty."""
        wanted = [w for w in re.findall(r"[a-z]{3,}", words.lower())]
        score = np.zeros(len(self.names), np.float32)
        if wanted:
            score += np.array([sum(w in lab for w in wanted) for lab in self.label], np.float32) / len(wanted)
        if vector is not None:
            s = unit(self.V - self._mean) @ vector
            score += .5 * (s - s.mean()) / (s.std() + 1e-6)
        if not wanted and vector is None:
            score = np.random.default_rng(7).random(len(self.names))
        elif not score.max() > 0:
            return []
        out, posters = [], set()
        for i in np.argsort(-score, kind="stable")[:n * 6].tolist():
            if vector is None and wanted and score[i] <= 0:
                break
            who = self.names[i][:7]                      # one poster uploads the same outfit several times
            if who in posters:
                continue
            posters.add(who)
            out.append(self.photo(i))
            if len(out) == n:
                break
        return out

    def photo(self, i: int) -> dict:
        return dict(kind="image", role="wear", street=int(i), title=self.label[i][:90].capitalize(),
                    src=f"/street/{i}.jpg")
