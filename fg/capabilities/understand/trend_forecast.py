"""Trend Forecasting — new-product sales trajectory ("predict / rate a trend").

The quantitative companion to :class:`TrendAnalyzer`. Given a product's
attributes (category, colour, fabric, season) it predicts the shape and relative
volume of its first weeks of demand, with a confidence band — the B2B
"will this sell / how strong is this trend" question.

Method — **attribute-conditioned nearest-neighbour trajectory** (no training, no
heavy model): retrieve past products from VISUELLE whose attributes match,
average their *normalised* sales curves (shape), take their total volumes
(magnitude), and report the mean trajectory with a ±1σ band. Interpretable and
honest ("based on N similar past products") — the KNN baseline the GTM-Transformer
paper itself compares against, not a reimplementation of it.

Degrades gracefully: if the (gated) VISUELLE dataset isn't present, the forecaster
reports ``ready=False`` instead of failing.

VISUELLE: request at https://humaticslab.github.io/forecasting/visuelle , extract
under ``data/raw/visuelle/``.
"""
from __future__ import annotations

import csv
import logging
import os
import statistics
from dataclasses import dataclass, field
from typing import Any

from fg.capabilities.base import Capability, CapabilityResult

logger: logging.Logger = logging.getLogger(__name__)

DEFAULT_DIR = "data/raw/visuelle"
HORIZON = 12  # VISUELLE forecasts the first 12 retail weeks

# tolerant column-name candidates (VISUELLE CSVs vary by release)
_CAT = ("category", "cat", "product_category")
_COLOR = ("color", "colour")
_FABRIC = ("fabric", "material")
_SEASON = ("season", "retail", "retail_week", "release_date", "release date")


@dataclass
class Product:
    """One past product with its normalised weekly-sales shape and total volume."""

    category: str = ""
    color: str = ""
    fabric: str = ""
    season: str = ""
    curve: list[float] = field(default_factory=list)   # normalised to sum 1.0
    total: float = 0.0                                  # raw total units (magnitude)

    def attrs(self) -> dict[str, str]:
        return {"category": self.category, "color": self.color,
                "fabric": self.fabric, "season": self.season}


def _first(row: dict, keys: tuple[str, ...]) -> str:
    for k in keys:
        for rk in row:
            if rk.strip().lower() == k:
                return str(row[rk]).strip()
    return ""


def _extract_curve(row: dict) -> list[float]:
    """Find the 12 weekly-sales values: columns '0'..'11', 'w0'.., or a list cell."""
    # numeric 0..11 columns
    vals: list[float] = []
    lower = {rk.strip().lower(): rk for rk in row}
    for i in range(HORIZON):
        for cand in (str(i), f"w{i}", f"week{i}", f"week_{i}", f"sales_{i}"):
            if cand in lower:
                try:
                    vals.append(float(row[lower[cand]]))
                except (TypeError, ValueError):
                    vals.append(0.0)
                break
        else:
            vals = []
            break
    if len(vals) == HORIZON:
        return vals
    # a single 'sales'/'sequence' cell holding a list-like string
    for key in ("sales", "sequence", "trajectory", "ts"):
        if key in lower:
            raw = str(row[lower[key]]).strip().strip("[]()")
            parts = [p for p in raw.replace(";", ",").replace(" ", ",").split(",") if p]
            try:
                nums = [float(p) for p in parts][:HORIZON]
                if nums:
                    return nums
            except ValueError:
                pass
    return []


#: Source CSVs in priority order. ``sales.csv`` carries RAW weekly units (true
#: demand magnitude); the ``stfore_*`` splits are globally-normalised. We read ONE
#: source so magnitudes stay comparable and products aren't duplicated across files.
_SOURCE_FILES = (("sales.csv",), ("stfore_train.csv", "stfore_test.csv"))
_CODE = ("external_code", "product", "code", "id")


def _pick_sources(path: str) -> list[str]:
    for group in _SOURCE_FILES:
        paths = [os.path.join(path, f) for f in group]
        if all(os.path.exists(p) for p in paths):
            return paths
    # fallback: any csv that is not an auxiliary (gtrends/weather/customer/price)
    aux = ("gtrends", "weather", "customer", "price", "restock", "labels")
    return [os.path.join(path, f) for f in sorted(os.listdir(path))
            if f.lower().endswith(".csv") and not any(a in f.lower() for a in aux)]


def load_visuelle(path: str = DEFAULT_DIR) -> list[Product]:
    """Load VISUELLE products, aggregated per product.

    Rows are per product × shop/week, so weekly sales are summed by product code
    into one curve with a true total volume. Prefers ``sales.csv`` (raw units);
    falls back to the ``stfore_*`` splits. Returns ``[]`` if the dataset is absent.
    """
    if not os.path.isdir(path):
        return []
    agg: dict[str, list[float]] = {}
    meta: dict[str, Product] = {}
    for fp in _pick_sources(path):
        try:
            with open(fp, newline="", encoding="utf-8", errors="ignore") as fh:
                for row in csv.DictReader(fh):
                    curve = _extract_curve(row)
                    if not curve or sum(curve) <= 0:
                        continue
                    code = _first(row, _CODE) or f"{fp}:{len(agg)}"  # unique if no code col
                    if code not in agg:
                        agg[code] = [0.0] * HORIZON
                        meta[code] = Product(
                            category=_first(row, _CAT), color=_first(row, _COLOR),
                            fabric=_first(row, _FABRIC), season=_first(row, _SEASON))
                    for i, v in enumerate(curve[:HORIZON]):
                        agg[code][i] += v
        except Exception as exc:  # noqa: BLE001
            logger.warning("skip %s (%s)", fp, exc)
    products: list[Product] = []
    for code, weekly in agg.items():
        total = sum(weekly)
        if total <= 0:
            continue
        p = meta[code]
        p.curve = [v / total for v in weekly]
        p.total = total
        products.append(p)
    return products


class TrendForecaster:
    """Attribute-conditioned KNN sales-trajectory forecaster.

    Args:
        products: Past products (see :func:`load_visuelle`).
    """

    #: attribute → weight in the neighbour-match score (category dominates)
    _WEIGHTS = {"category": 3.0, "color": 1.0, "fabric": 1.0, "season": 0.5}

    def __init__(self, products: list[Product] | None = None) -> None:
        self.products: list[Product] = products or []
        self._totals = sorted(p.total for p in self.products)

    @classmethod
    def load(cls, path: str = DEFAULT_DIR) -> "TrendForecaster":
        return cls(load_visuelle(path))

    @property
    def ready(self) -> bool:
        return len(self.products) >= 10

    def _match_score(self, q: dict[str, str], p: Product) -> float:
        s = 0.0
        pa = p.attrs()
        for attr, w in self._WEIGHTS.items():
            qv, pv = q.get(attr, "").strip().lower(), pa[attr].strip().lower()
            if qv and pv and qv == pv:
                s += w
        return s

    def _percentile(self, total: float) -> int:
        if not self._totals:
            return 0
        below = sum(1 for t in self._totals if t <= total)
        return round(100 * below / len(self._totals))

    def forecast(self, attributes: dict[str, str], *, k: int = 30) -> dict:
        """Predict a normalised 12-week trajectory + volume + confidence.

        Args:
            attributes: Any of ``category``/``color``/``fabric``/``season``.
            k: Neighbours to average.

        Returns:
            ``{ready, trajectory, band_low, band_high, peak_week, volume_index,
            demand, confidence, n_support, slope, matched_on}``.
        """
        if not self.ready:
            return {"ready": False}
        scored = [(self._match_score(attributes, p), p) for p in self.products]
        scored = [(s, p) for s, p in scored if s > 0]
        scored.sort(key=lambda sp: sp[0], reverse=True)
        neighbours = [p for _s, p in scored[:k]]
        if len(neighbours) < 3:  # too few attribute matches to be meaningful
            return {"ready": True, "n_support": len(neighbours), "trajectory": [],
                    "confidence": "insufficient", "matched_on": attributes}

        traj, band_lo, band_hi, sds = [], [], [], []
        for w in range(HORIZON):
            col = [p.curve[w] for p in neighbours if len(p.curve) > w]
            m = statistics.mean(col) if col else 0.0
            sd = statistics.pstdev(col) if len(col) > 1 else 0.0
            traj.append(round(m, 4))
            sds.append(sd)
            band_lo.append(round(max(0.0, m - sd), 4))
            band_hi.append(round(m + sd, 4))

        totals = sorted(p.total for p in neighbours)
        med_total = statistics.median(totals)
        vol_pct = self._percentile(med_total)
        demand = "high" if vol_pct >= 66 else "moderate" if vol_pct >= 33 else "low"
        # trajectory slope over the horizon: rising (building) vs front-loaded (fad)
        slope = round(traj[-1] - traj[0], 4) if traj else 0.0
        # confidence = coverage (enough similar products) × shape agreement (how
        # tight the neighbour curves are, relative to a uniform 1/HORIZON baseline).
        coverage = min(1.0, len(neighbours) / 20)
        agreement = max(0.0, 1 - (statistics.mean(sds) / (1 / HORIZON))) if sds else 0.0
        conf_score = max(0, min(100, round(100 * coverage * agreement)))
        confidence = "high" if conf_score >= 60 else "moderate" if conf_score >= 30 else "low"

        return {
            "ready": True,
            "trajectory": traj,
            "band_low": band_lo,
            "band_high": band_hi,
            "peak_week": max(range(HORIZON), key=lambda i: traj[i]) if traj else None,
            "volume_index": vol_pct,          # 0-100 percentile vs all products
            "demand": demand,
            "slope": slope,
            "shape": "building" if slope > 0.005 else "front-loaded" if slope < -0.005 else "steady",
            "confidence": confidence,
            "confidence_score": conf_score,
            "n_support": len(neighbours),
            "matched_on": {k2: v for k2, v in attributes.items() if v},
        }


_COLORS = {"black", "white", "red", "blue", "green", "yellow", "pink", "beige",
           "grey", "gray", "brown", "navy", "cream", "orange", "purple"}
_FABRICS = {"cotton", "wool", "silk", "leather", "denim", "linen", "cashmere",
            "velvet", "satin", "nylon", "polyester", "suede", "tweed"}
_SEASONS = {"ss": "SS", "aw": "AW", "spring": "SS", "summer": "SS",
            "autumn": "AW", "fall": "AW", "winter": "AW"}


def parse_forecast_query(text: str) -> dict[str, str]:
    """Best-effort attribute extraction from free text for the agent tool.

    Pulls known colour/fabric/season words; the remaining salient words become the
    category. Deliberately light — refine against VISUELLE's real category
    vocabulary once the dataset is installed.
    """
    import re
    words = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split()
    color = next((w for w in words if w in _COLORS), "")
    fabric = next((w for w in words if w in _FABRICS), "")
    season = next((_SEASONS[w] for w in words if w in _SEASONS), "")
    stop = _COLORS | _FABRICS | set(_SEASONS) | {
        "a", "an", "the", "for", "forecast", "rate", "trend", "will", "sell",
        "how", "much", "of", "my", "this", "new", "product", "and", "in", "on"}
    category = " ".join(w for w in words if w not in stop)
    return {"category": category.strip(), "color": color, "fabric": fabric, "season": season}


class TrendForecast(Capability):
    """Capability: forecast / rate a trend from product attributes (VISUELLE).

    Request (dict): ``{"category","color","fabric","season"}``. Produces a
    readable verdict plus a structured payload (trajectory for a sparkline).
    """

    name = "trend_forecast"
    intents = ("forecast", "trend_forecast", "rate_trend")

    def __init__(self, forecaster: TrendForecaster | None = None) -> None:
        self.forecaster = forecaster or TrendForecaster.load()

    def run(self, request: Any, contract: Any = None) -> CapabilityResult:
        attrs = request if isinstance(request, dict) else parse_forecast_query(str(request or ""))
        if not self.forecaster.ready:
            return CapabilityResult(
                text="Sales-forecast data (VISUELLE) isn't installed — request it at "
                     "humaticslab.github.io/forecasting/visuelle and extract under "
                     "data/raw/visuelle/.",
                data={"ready": False}, sources=[])
        fc = self.forecaster.forecast(attrs)
        if not fc.get("trajectory"):
            return CapabilityResult(
                text=f"Too few comparable past products for {attrs} to forecast reliably "
                     f"(found {fc.get('n_support', 0)}).",
                data=fc, sources=["visuelle"])
        desc = ", ".join(f"{k}={v}" for k, v in fc["matched_on"].items()) or "this product"
        text = (f"Forecast for {desc}: expected demand {fc['demand']} "
                f"(volume percentile {fc['volume_index']}), {fc['shape']} trajectory peaking "
                f"week {fc['peak_week']+1}. Confidence {fc['confidence']} "
                f"(from {fc['n_support']} similar past products).")
        return CapabilityResult(text=text, data=fc, sources=["visuelle"])
