"""Moodboards: pictures of anything, cutting, colours and how they reach the outfit. No network, no torch."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from fg.shop.street import StreetPhotos
from fg.shop.vocab import colour_name
from fg.tools import images
from fg.vision.cutout import cut_out
from fg.vision.garment_colours import worn
from tests.test_shop import D, look, make_heads, rows, shop  # noqa: F401 — fixtures


def figure(background="#f4f4f4", top="#d23b2a", bottom="#23408e") -> Image.Image:
    im = Image.new("RGB", (240, 360), background)
    d = ImageDraw.Draw(im)
    d.ellipse((104, 20, 136, 56), fill="#8a5f3c")
    d.rectangle((84, 56, 156, 180), fill=top)
    d.rectangle((88, 180, 152, 330), fill=bottom)
    return im


@pytest.mark.parametrize("hex_colour, name", [
    ("#161616", "black"), ("#ffffff", "white"), ("#8b8f92", "grey"), ("#d9c3a0", "beige"), ("#8b5a2b", "brown"),
    ("#d8371f", "red"), ("#c98a95", "pink"), ("#e98b3a", "orange"), ("#f2c230", "yellow"), ("#6b7a3a", "green"),
    ("#1f2a4d", "blue"), ("#7a4fa0", "purple")])
def test_colour_names(hex_colour, name):
    assert colour_name(hex_colour) == name


def test_cut_out_peels_a_studio_background():
    cut, how = cut_out(figure())
    alpha = np.asarray(cut)[:, :, 3]
    assert how == "background" and cut.mode == "RGBA"
    assert cut.width < 90 and cut.height > 280 and alpha[len(alpha) // 2, cut.width // 2] == 255


def test_cut_out_uses_the_segmenter_and_can_give_up():
    class Seg:
        def mask(self, im, clothes=False):
            m = np.zeros((im.height, im.width), bool)
            m[60:180 if clothes else 330, 84:156] = True
            return m
    assert cut_out(figure(), Seg(), "clothes")[1] == "segmenter"
    assert cut_out(figure(), None, "clothes") is None
    assert cut_out(Image.new("RGB", (200, 200), "#ffffff")) is None


def test_colours_are_read_where_they_are_worn():
    seen = worn(figure())
    assert max(seen["top"], key=seen["top"].get) == "red" and max(seen["bottom"], key=seen["bottom"].get) == "blue"
    assert worn(Image.new("RGB", (100, 150), "#ffffff")) == {}


@pytest.mark.parametrize("url", ["http://127.0.0.1/a.jpg", "http://192.168.1.5/a.jpg", "file:///etc/passwd",
                                 "http://169.254.169.254/latest", "ftp://example.com/a.jpg", "nonsense"])
def test_pictures_come_only_from_the_public_web(url):
    with pytest.raises(ValueError):
        images.fetch_image(url)


def test_street_photos_are_found_by_what_is_worn():
    names = ["1000001-red-zara-dress-black-boots_400.jpg", "2000002-blue-levis-jeans_400.jpg", "3000003-red-coat_400.jpg"]
    s = StreetPhotos(names, np.eye(3, D, dtype=np.float32))
    assert [p["street"] for p in s.search("red dress")] == [0, 2]
    assert s.photo(1)["title"] == "Blue levis jeans" and s.search("xyzzy") == [] and len(s.search()) == 3


def test_board_colours_lead_the_outfit(shop):  # noqa: F811
    plain = shop.make({"looks": [0]})
    assert {s["slot"]: s["options"][0]["colour"] for s in plain["slots"]} == {"top": "black", "bottom": "red", "shoes": "black"}
    shop.catalog.heads.a.update({f"{s}_worn_W": np.zeros((D, 2), np.float32) for s in ("top", "bottom", "shoes")},
                                **{f"{s}_worn_b": np.zeros(2, np.float32) for s in ("top", "bottom", "shoes")},
                                worn_heat=np.float32(1))
    source = [(shop.archive.V[0], "photo")]
    plan = shop._colour_plan(source, ["top", "bottom"], {"red": 1.0})
    assert plan["top"]["red"] > plan["top"]["black"] and plan["bottom"]["red"] > plan["bottom"]["black"]
    assert shop._colour_plan(source, ["top"], None)["top"]["red"] == pytest.approx(shop._colour_plan(source, ["top"], None)["top"]["black"], abs=1)
    alone = shop.make({"palette": ["#d8371f"]})                       # colours alone are enough to start from
    assert alone["type"] == "outfit" and alone["reference"]


def test_street_look_and_mood_picture_feed_the_outfit(shop):  # noqa: F811
    shop._street = StreetPhotos(["1-a_400.jpg"], look(dress="red", shoes="red")[None])
    card = shop.make({"street": [0]})
    assert {s["slot"] for s in card["slots"]} >= {"dress", "shoes"}
    assert shop.blend([0], moods=[look(bag="red")])["slots"]


@pytest.mark.parametrize("text, to, q", [
    ("moodboard: rainy Berlin", "moodboard", "rainy Berlin"), ("мудборд дождливый Берлин", "moodboard", "дождливый Берлин"),
    ("make me a moodboard about 70s sci-fi", "moodboard", "70s sci-fi"), ("new moodboard", "moodboard", ""),
    ("pictures of wet asphalt", "pictures", "wet asphalt"), ("найди картинки мокрый асфальт", "pictures", "мокрый асфальт")])
def test_boards_and_pictures_are_asked_for_in_words(text, to, q):
    from fg.shop.query import parse
    from fg.shop.route import route
    assert route(text, parse(text), current=True) == {"to": to, "q": q}


def test_api(shop, monkeypatch, tmp_path):  # noqa: F811
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from fg.api import app as api
    for k, v in dict(shopper=shop, embedder=None, segmenter=None, boards_dir=tmp_path).items():
        monkeypatch.setitem(api._state, k, v)
    shop._street = None
    pic = images._picture("fog", "https://example.com/a.jpg", "https://example.com", "", 300, 200)
    monkeypatch.setattr(images, "search_web", lambda q, n: [pic])
    monkeypatch.setattr(images, "search_art", lambda q, n: 1 / 0)
    c = TestClient(api.create_app())
    got = c.get("/inspire", params={"q": "sea fog"}).json()
    assert got["pictures"][0]["src"].startswith("/image?url=https%3A") and "art" in got["missing"]
    assert c.get("/image", params={"url": "http://127.0.0.1/x.png"}).status_code == 404
    raw = io.BytesIO()
    figure().save(raw, "PNG")
    file = ("a.png", raw.getvalue(), "image/png")
    assert c.post("/cutout", files={"file": file}).headers["content-type"] == "image/png"
    assert c.post("/cutout", files={"file": file}, data={"what": "clothes"}).status_code == 422
    card = c.post("/shop/look", files=[("files", file)], data={"recipe": '{"tones": ["#d23b2a"], "roles": ["mood"]}'}).json()
    assert card["type"] == "outfit" and "by colour only" in card["note"]       # without the vision model
    ids = [c.post("/boards", json={"name": n, "state": {}}).json()["id"] for n in ("Осень", "Берлин")]
    assert len(set(ids)) == 2 and len(c.get("/boards").json()) == 2             # they used to overwrite each other
