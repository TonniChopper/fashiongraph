"""Pictures of anything, for moodboards: search the web and museum collections, fetch one picture safely.

Searches go out with the words the person typed and nothing else. Pictures are shown from their source
and stay on this machine; the link to where they come from travels with them.
"""
from __future__ import annotations

import io
import ipaddress
import logging
import socket
from functools import lru_cache
from urllib.parse import quote, urljoin, urlparse

logger: logging.Logger = logging.getLogger(__name__)

AGENT = {"User-Agent": "Mozilla/5.0 (Macintosh) FashionGraph moodboard (student project)"}
MAX_BYTES = 15_000_000
MAX_SIDE = 1100


def _picture(title: str, url: str, link: str = "", thumb: str = "", w: object = 0, h: object = 0) -> dict:
    """One result. ``src`` goes through this backend, so the browser may read its pixels (cutting, colours)."""
    def num(v: object) -> int:
        try:
            return int(v)  # type: ignore[call-overload]
        except (TypeError, ValueError):
            return 0
    return dict(kind="image", role="mood", title=(title or "").strip()[:120], src=f"/image?url={quote(url, safe='')}",
                thumb=f"/image?url={quote(thumb or url, safe='')}", link=link, w0=num(w), h0=num(h))


def search_web(query: str, n: int = 24) -> list[dict]:
    """Image search over the open web (no key needed)."""
    try:
        from ddgs import DDGS
        with DDGS() as d:
            rows = d.images(query, max_results=n)
        return [_picture(r.get("title", ""), r["image"], r.get("url", ""), r.get("thumbnail", ""), r.get("width"),
                         r.get("height")) for r in rows if r.get("image")]
    except Exception as exc:  # noqa: BLE001 — no network, no package, rate limit: other sources remain
        logger.warning("image search failed (%s)", exc)
        return search_open(query, n)


def search_open(query: str, n: int = 20) -> list[dict]:
    """Openly licensed photographs (Openverse); also what is left when the web search is not available."""
    try:
        import requests
        rows = requests.get("https://api.openverse.org/v1/images/", headers=AGENT, timeout=8,
                            params=dict(q=query, page_size=min(n, 20))).json().get("results", [])
        return [_picture(r.get("title", ""), r["url"], r.get("foreign_landing_url", ""), r.get("thumbnail") or "",
                         r.get("width"), r.get("height")) for r in rows if r.get("url")]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Openverse search failed (%s)", exc)
        return []


def search_art(query: str, n: int = 16) -> list[dict]:
    """Paintings, prints and objects of the Art Institute of Chicago."""
    try:
        import requests
        d = requests.get("https://api.artic.edu/api/v1/artworks/search", headers=AGENT, timeout=8,
                         params=dict(q=query, limit=n, fields="id,title,artist_title,image_id")).json()
        base = d.get("config", {}).get("iiif_url", "https://www.artic.edu/iiif/2")
        return [_picture(", ".join(x for x in (r.get("title"), r.get("artist_title")) if x),
                         f"{base}/{r['image_id']}/full/843,/0/default.jpg", f"https://www.artic.edu/artworks/{r['id']}",
                         f"{base}/{r['image_id']}/full/400,/0/default.jpg")
                for r in d.get("data", []) if r.get("image_id")]
    except Exception as exc:  # noqa: BLE001
        logger.warning("art search failed (%s)", exc)
        return []


def _public(url: str) -> bool:
    """Only the public web: a picture address must not reach into this machine or its network."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    try:
        found = {a[4][0] for a in socket.getaddrinfo(p.hostname, p.port or 443)}
    except OSError:
        return False
    return bool(found) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in found)


_failed: dict[str, float] = {}          # addresses that gave no picture, and when: not asked again for a while


def fetch_image(url: str) -> bytes:
    """``_fetch_image`` with a memory of failures: a dead host is not waited on again for every board."""
    import time
    if time.monotonic() - _failed.get(url, -1e9) < 600:
        raise ValueError("no picture there a moment ago")
    try:
        return _fetch_image(url)
    except Exception:
        _failed[url] = time.monotonic()
        raise


@lru_cache(maxsize=256)
def _fetch_image(url: str) -> bytes:
    """The picture at *url* as a JPEG (PNG if it is transparent), at most ``MAX_SIDE`` pixels.

    Raises:
        ValueError: not a public address, not a picture, or too large."""
    import requests
    from PIL import Image, ImageOps
    for _ in range(5):
        if not _public(url):
            raise ValueError("not a public address")
        with requests.get(url, headers=AGENT, timeout=12, stream=True, allow_redirects=False) as r:
            if r.is_redirect:
                url = urljoin(url, r.headers["location"])
                continue
            r.raise_for_status()
            raw = b""
            for part in r.iter_content(65536):
                raw += part
                if len(raw) > MAX_BYTES:
                    raise ValueError("picture too large")
            break
    else:
        raise ValueError("too many redirects")
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    except Exception as exc:
        raise ValueError("not a picture") from exc
    out, clear = io.BytesIO(), im.mode in ("RGBA", "LA") or "transparency" in im.info
    if clear:
        im.convert("RGBA").save(out, "PNG")
    else:
        im.convert("RGB").save(out, "JPEG", quality=88)
    return out.getvalue()
