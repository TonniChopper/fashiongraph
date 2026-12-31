"""The person using the app: sizes, who they dress for, a usual budget, a few words about their build.

One small JSON file (``data/profile.json``), because this is a single-user app that runs on one's own
machine. Everything is optional: an empty profile changes nothing. The shop reads the sizes and the
default gender, the agent reads all of it as context.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from fg.config import settings

#: Fields a profile may have, with their empty values.
FIELDS: dict[str, Any] = {
    "name": "",
    "gender": None,                                   # "women" / "men" / None
    "sizes": {"clothes": "", "shoes": "", "waist": ""},
    "budget": None,                                   # usual total for an outfit, EUR
    "body": "",                                       # in the person's own words: height, build, what they like to show
    "city": "",
    "learn": False,                                   # may the agent fold what it reads on the web into the graph?
    "freedom": "balanced",                            # strict / balanced / free: how far the stylist may go beyond the ask
}

_lock = threading.Lock()
_cache: dict[str, Any] = {"mtime": None, "data": None}


def path() -> Path:
    return settings.data_dir / "profile.json"


def _clean(data: dict) -> dict:
    out = json.loads(json.dumps(FIELDS))
    for k, v in (data or {}).items():
        if k not in FIELDS:
            continue
        if k == "sizes":
            out["sizes"].update({s: str(x).strip()[:12] for s, x in (v or {}).items() if s in out["sizes"] and x is not None})
        elif k == "gender":
            out[k] = v if v in ("women", "men") else None
        elif k == "budget":
            try:
                out[k] = max(50, min(20000, int(float(v)))) if v not in (None, "") else None
            except (TypeError, ValueError):
                out[k] = None
        elif k == "learn":
            out[k] = bool(v)
        elif k == "freedom":
            out[k] = v if v in ("strict", "balanced", "free") else "balanced"
        else:
            out[k] = str(v or "").strip()[:300]
    return out


def load() -> dict:
    """The profile (cached until the file changes); empty fields if there is none."""
    p = path()
    with _lock:
        mtime = p.stat().st_mtime if p.exists() else None
        if mtime != _cache["mtime"] or _cache["data"] is None:
            try:
                data = json.loads(p.read_text(encoding="utf-8")) if mtime else {}
            except (OSError, ValueError):
                data = {}
            _cache.update(mtime=mtime, data=_clean(data))
        return json.loads(json.dumps(_cache["data"]))


def save(update: dict) -> dict:
    """Merges *update* into the profile and writes it."""
    merged = load()
    for k, v in (update or {}).items():
        if k == "sizes" and isinstance(v, dict):
            merged["sizes"] = {**merged["sizes"], **v}
        else:
            merged[k] = v
    clean = _clean(merged)
    p = path()
    with _lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)
        _cache.update(mtime=p.stat().st_mtime, data=clean)
    return json.loads(json.dumps(clean))


def as_text(profile: dict | None = None) -> str:
    """The profile in one line for the agent; empty if nothing is filled in."""
    pr = profile if profile is not None else load()
    bits = []
    if pr.get("gender"):
        bits.append(f"dresses in {'womenswear' if pr['gender'] == 'women' else 'menswear'}")
    sizes = ", ".join(f"{k} {v}" for k, v in (pr.get("sizes") or {}).items() if v)
    if sizes:
        bits.append(f"sizes: {sizes}")
    if pr.get("budget"):
        bits.append(f"usual outfit budget {pr['budget']} EUR")
    if pr.get("body"):
        bits.append(f"about their build: {pr['body']}")
    if pr.get("city"):
        bits.append(f"lives in {pr['city']}")
    return "; ".join(bits)


# ---------------------------------------------------------------------------
# Sizes
# ---------------------------------------------------------------------------

_LETTERS = ["XXS", "XS", "S", "M", "L", "XL", "XXL", "XXXL"]
_ALIASES = {"2XS": "XXS", "2XL": "XXL", "3XL": "XXXL", "XXXXL": "XXXL", "4XL": "XXXL"}
_ONE = {"U", "UNI", "UNIC", "UNICA", "UNICO", "OS", "ONESIZE", "ONE SIZE", "TU", "TAGLIA UNICA"}
#: Letter size -> numeric clothing sizes in the systems shops use (DE/EU, FR, IT), womenswear and menswear.
_NUMERIC = {
    "women": {"XXS": {"DE": [30, 32], "FR": [32, 34], "IT": [36, 38]}, "XS": {"DE": [32, 34], "FR": [34, 36], "IT": [38, 40]},
              "S": {"DE": [36], "FR": [38], "IT": [42]}, "M": {"DE": [38], "FR": [40], "IT": [44]},
              "L": {"DE": [40], "FR": [42], "IT": [46]}, "XL": {"DE": [42], "FR": [44], "IT": [48]},
              "XXL": {"DE": [44], "FR": [46], "IT": [50]}, "XXXL": {"DE": [46], "FR": [48], "IT": [52]}},
    "men": {"XS": {"IT": [44]}, "S": {"IT": [46]}, "M": {"IT": [48, 50]}, "L": {"IT": [52]},
            "XL": {"IT": [54]}, "XXL": {"IT": [56]}, "XXXL": {"IT": [58]}},
}


def letter(size: str) -> str | None:
    s = re.sub(r"\s+", "", str(size or "").upper())
    s = _ALIASES.get(s, s)
    return s if s in _LETTERS else None


def _number(size: str) -> float | None:
    m = re.match(r"\s*(\d{1,2}(?:[.,]\d)?)(?:\s+(\d)/(\d))?", str(size))
    if not m:
        return None
    n = float(m[1].replace(",", "."))
    return n + int(m[2]) / int(m[3]) if m[2] else n


def _system(size: str) -> str:
    s = str(size).upper()
    return "IT" if " IT" in s else "FR" if " FR" in s else "DE"


def fits(sizes: tuple[str, ...] | list[str], slot: str, profile: dict | None = None) -> bool | None:
    """Whether a product offered in *sizes* comes in the person's size: ``None`` when it cannot be told
    (no sizes listed, or no size in the profile), ``True`` for one-size pieces."""
    pr = profile if profile is not None else load()
    want = pr.get("sizes") or {}
    listed = [str(x) for x in sizes or ()]
    if not listed:
        return None
    if any(re.sub(r"\s+", " ", x.upper()).strip() in _ONE for x in listed):
        return True
    if slot == "shoes":
        shoe = _number(want.get("shoes", ""))
        if shoe is None:
            return None
        nums = [n for n in map(_number, listed) if n is not None and 30 <= n <= 50]
        return any(abs(n - shoe) <= 0.5 for n in nums) if nums else None
    if slot in ("bag", "hat"):
        return None
    clothes = letter(want.get("clothes", "")) or None
    raw_num = _number(want.get("clothes", "")) if not clothes else None
    waist = _number(want.get("waist", ""))
    if not clothes and raw_num is None and waist is None:
        return None
    letters = {letter(x) for x in listed} - {None}
    if clothes and letters:
        return clothes in letters
    nums = [(n, _system(x), "/" in x) for x in listed if (n := _number(x)) is not None]
    if slot == "bottom" and waist is not None and any(w for *_, w in nums):
        return any(abs(n - waist) <= 0.5 for n, _, w in nums if w)
    if raw_num is not None and nums:
        return any(abs(n - raw_num) <= 0.5 for n, *_ in nums)
    if clothes and nums:
        table = _NUMERIC.get(pr.get("gender") or "women", _NUMERIC["women"]).get(clothes, {})
        ok = {(sys, v) for sys, vals in table.items() for v in vals}
        if pr.get("gender") != "men":                 # plain numbers in womenswear are DE/EU sizes
            ok |= {("DE", v) for v in table.get("DE", [])}
        men = pr.get("gender") == "men"                # plain numbers in menswear are Italian sizes
        plain = [(n, "IT" if men and sys == "DE" else sys) for n, sys, w in nums if not w]
        return any((sys, round(n)) in ok for n, sys in plain) if plain else None
    return None
