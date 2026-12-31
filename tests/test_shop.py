"""Tests for the shop layer: a tiny radar database, synthetic heads, no torch, no network."""
from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from fg.shop import catalog as cat_mod
from fg.shop.catalog import Catalog, clean_title
from fg.shop.crops import boxes
from fg.shop.heads import ShopHeads, parse_street_name, unit
from fg.shop.looks import LookArchive
from fg.shop.query import english, parse
from fg.shop.stylist import Shopper, _deal, _frontier
from fg.shop.taste import Taste
from fg.shop.vocab import SLOTS, colour_of, kind_of

D = 768
KINDS = ["jackets", "tshirts", "pants", "dresses", "shoes", "bags", "hats"]
SLOT_AXIS = {s: i for i, s in enumerate(["outer", "top", "bottom", "dress", "shoes", "bag", "hat"])}
COLOUR_AXIS = {"black": 20, "red": 21}


def vec(kind: str, colour: str, jitter: int) -> np.ndarray:
    """A product vector: one axis for what it is, one for its colour, one of its own."""
    v = np.zeros(D, np.float32)
    v[KINDS.index(kind)] = 1.0
    v[COLOUR_AXIS[colour]] = 0.8
    v[100 + jitter] = 0.5
    return unit(v)


def make_db(path, rows, day="2026-11-28 10:00:00"):
    """``rows``: dicts with id, shop, brand, title, kind, colour, price and optional overrides."""
    c = sqlite3.connect(path)
    c.executescript("""
        CREATE TABLE shops (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE brands (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE canonical_products (id INTEGER PRIMARY KEY, color TEXT);
        CREATE TABLE products (id INTEGER PRIMARY KEY, shop_id INT, brand_id INT, title TEXT, category TEXT,
            gender TEXT, colors TEXT, url TEXT, affiliate_url TEXT, image_url TEXT, last_seen TEXT, canonical_id INT);
        CREATE TABLE price_snapshots (id INTEGER PRIMARY KEY, product_id INT, price NUM, old_price NUM, currency TEXT,
            in_stock INT, sizes TEXT, scraped_at TEXT);
        CREATE TABLE product_embeddings (product_id INTEGER PRIMARY KEY, model TEXT, vector BLOB);
        INSERT INTO shops VALUES (1, 'One'), (2, 'Two');""")
    brands: dict[str, int] = {}
    for r in rows:
        b = brands.setdefault(r["brand"], len(brands) + 1)
        c.execute("INSERT OR IGNORE INTO brands VALUES (?, ?)", (b, r["brand"]))
        c.execute("INSERT OR IGNORE INTO canonical_products VALUES (?, NULL)", (r.get("canon", r["id"]),))
        c.execute("INSERT INTO products VALUES (?,?,?,?,?,?,?,?,NULL,?,?,?)", (
            r["id"], r.get("shop", 1), b, r["title"], r.get("cat", r["kind"]), r.get("gender", "women"),
            r.get("colors", f'["{r["colour"]}"]'), f"https://x/{r['id']}", r.get("image", "https://img/x.jpg"),
            r.get("seen", day), r.get("canon", r["id"])))
        for at, price in r.get("history", []):
            c.execute("INSERT INTO price_snapshots (product_id, price, currency, in_stock, sizes, scraped_at) "
                      "VALUES (?,?,?,1,'[]',?)", (r["id"], price, r.get("cur", "EUR"), at))
        c.execute("INSERT INTO price_snapshots (product_id, price, old_price, currency, in_stock, sizes, scraped_at) "
                  "VALUES (?,?,?,?,?,?,?)", (r["id"], r["price"], r.get("old"), r.get("cur", "EUR"),
                                            r.get("in_stock", 1), '["S", "M"]', r.get("seen", day)))
        v = r.get("vec", vec(r["kind"], r["colour"], r.get("jitter", r["id"])))
        c.execute("INSERT INTO product_embeddings VALUES (?, 'm', ?)", (r["id"], v.astype(np.float16).tobytes()))
    c.commit()
    c.close()
    return path


def make_heads() -> ShopHeads:
    """Heads for the synthetic space: a look names the colour of each slot on its own pair of axes."""
    a = {"product_mean": np.zeros(D, np.float32), "photo_mean": np.zeros(D, np.float32),
         "runway_mean": np.zeros(D, np.float32), "kind_classes": np.array(KINDS),
         "colour_classes": np.array(["black", "red"]), "gender_classes": np.array(["men", "women"]),
         "presence_classes": np.array(SLOTS), "look_gender_w": np.zeros(D, np.float32),
         "look_gender_b": np.float32(-3)}
    W = np.zeros((D, len(KINDS)), np.float32)
    W[range(len(KINDS)), range(len(KINDS))] = 1
    a["kind_W"], a["kind_b"] = W, np.zeros(len(KINDS), np.float32)
    C = np.zeros((D, 2), np.float32)
    C[20, 0] = C[21, 1] = 1
    a["colour_W"], a["colour_b"] = C, np.zeros(2, np.float32)
    a["gender_W"], a["gender_b"] = np.zeros((D, 2), np.float32), np.array([0, 1], np.float32)
    for s, i in SLOT_AXIS.items():
        M = np.zeros((D, D), np.float32)
        M[200 + 2 * i, 20] = M[201 + 2 * i, 21] = 1        # look axis (slot, colour) -> product colour axis
        a[f"{s}_W"], a[f"{s}_b"], a[f"{s}_mean"] = M, np.zeros(D, np.float32), np.zeros(D, np.float32)
    P = np.zeros((D, len(SLOTS)), np.float32)
    for j, s in enumerate(SLOTS):
        P[200 + 2 * SLOT_AXIS[s], j] = P[201 + 2 * SLOT_AXIS[s], j] = 40
    a["presence_W"], a["presence_b"] = P, np.full(len(SLOTS), -4, np.float32)
    return ShopHeads(a)


def look(**worn: str) -> np.ndarray:
    v = np.zeros(D, np.float32)
    for slot, colour in worn.items():
        v[200 + 2 * SLOT_AXIS[slot] + (colour == "red")] = 1
    return unit(v)


@pytest.fixture()
def rows():
    out, i = [], 0
    for kind in KINDS:
        for colour in ("black", "red"):
            for price in (50, 150, 400):
                i += 1
                out.append(dict(id=i, brand="Acme" if price < 400 else "Prada", title=f"{colour} {kind} {i}",
                                kind=kind, colour=colour, price=price, old=price * 2 if price == 150 else None))
    return out


@pytest.fixture()
def shop(tmp_path, rows):
    heads = make_heads()
    L = [look(top="black", bottom="red", shoes="black"), look(dress="red", shoes="red", bag="black"),
         look(outer="black", top="red", bottom="black", shoes="black")]
    meta = [dict(house="prada", show=f"fall 202{i} ready to wear", year=2020 + i, type="ready-to-wear")
            for i in range(3)]
    archive = LookArchive(np.stack(L), meta, heads)
    return Shopper(Catalog(make_db(tmp_path / "r.db", rows), heads), archive, taste=Taste(":memory:"))


# ---- catalogue ------------------------------------------------------------

def test_catalog_filters_and_converts(tmp_path):
    rows = [
        dict(id=1, brand="Acme", title="Coat", kind="jackets", colour="black", price=100, cur="GBP"),
        dict(id=2, brand="Acme", title="Sold out", kind="jackets", colour="black", price=100, in_stock=0),
        dict(id=3, brand="Acme", title="Delisted", kind="jackets", colour="black", price=100, seen="2026-11-01 10:00:00"),
        dict(id=4, brand="Acme", title="Kids coat", kind="jackets", colour="black", price=100, gender="kids"),
        dict(id=5, brand="Dior", title="Sauvage eau de parfum", kind="jackets", colour="black", price=100),
    ]
    c = Catalog(make_db(tmp_path / "r.db", rows), make_heads())
    assert [i.id for i in c.items] == [1]
    assert c.items[0].price == pytest.approx(117) and c.items[0].sizes == ("S", "M")
    assert c.as_of == "2026-11-28"


def test_catalog_fills_and_corrects_labels(tmp_path):
    rows = [dict(id=1, brand="Acme", title="Piece", kind="pants", cat=None, colour="red", colors="[]", price=60,
                 gender=None),
            dict(id=2, brand="Acme", title="Piece", kind="shoes", cat="tshirts", colour="black", price=60)]
    c = Catalog(make_db(tmp_path / "r.db", rows), make_heads())
    assert (c.items[0].kind, c.items[0].colour, c.items[0].gender) == ("pants", "red", "women")
    assert c.items[1].kind == "shoes"          # the vector clearly contradicts the shop's label


def test_offers_merge_only_when_vectors_agree(tmp_path):
    same = vec("bags", "black", 1)
    rows = [dict(id=1, brand="Acme", title="Bag", kind="bags", colour="black", price=90, shop=1, canon=7, vec=same),
            dict(id=2, brand="Acme", title="Bag", kind="bags", colour="black", price=80, shop=2, canon=7, vec=same),
            dict(id=3, brand="Acme", title="Bag", kind="bags", colour="red", price=70, shop=2, canon=7)]
    c = Catalog(make_db(tmp_path / "r.db", rows), make_heads())
    assert {i.id for i in c.items} == {2, 3}
    assert c.items[c.by_id[2]].also_at == [("One", 90.0)] and c.items[c.by_id[3]].also_at == []


def test_catalog_is_read_only_and_refreshes(tmp_path, rows, monkeypatch):
    path = make_db(tmp_path / "r.db", rows)
    c = Catalog(path, make_heads())
    n = len(c)
    with pytest.raises(sqlite3.OperationalError):
        cat_mod._open(path).execute("DELETE FROM products")
    db = sqlite3.connect(path)
    db.execute("UPDATE price_snapshots SET in_stock = 0 WHERE product_id = 1")
    db.commit()
    db.close()
    assert c.refresh() is False                # checked at most once a minute
    monkeypatch.setattr(cat_mod, "CHECK_EVERY_S", 0)
    assert c.refresh() is True and len(c) == n - 1
    assert c.refresh() is False                # nothing new


def test_missing_database_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(cat_mod, "resolve_db", lambda p=None: None)
    c = Catalog(heads=make_heads())
    assert not c.ready and c.status()["items"] == 0


def test_backup_is_used_when_live_db_is_empty(tmp_path, rows, monkeypatch):
    live, spare = make_db(tmp_path / "live.db", []), make_db(tmp_path / "backup.db", rows)
    monkeypatch.setattr(cat_mod.settings, "radar_db", live)
    monkeypatch.setattr(cat_mod, "_backup_path", lambda: spare)
    c = Catalog(heads=make_heads())
    assert c.ready and c.status()["source"] == "backup"


@pytest.mark.parametrize("title, brand, want", [
    ("Cyber Deal", "Halogen Midi Skirt", ("", "Halogen Midi Skirt")),
    ("Corridor", "Corridor Mini Stripe Shirt", ("Corridor", "Mini Stripe Shirt")),
    ("DOLCE &amp; GABBANA Bag", "Dolce & Gabbana", ("Dolce & Gabbana", "Bag")),
    ("RE-NYLON JACKET", "Prada", ("Prada", "Re-nylon jacket")),
    ("Jeans", "Diesel Women", ("Diesel", "Jeans"))])
def test_clean_title(title, brand, want):
    assert clean_title(title, brand) == want


# ---- language ---------------------------------------------------------------

def test_words():
    assert kind_of("a dress shirt")[0] == "shirts" and kind_of("T-shirt")[0] == "tshirts"
    assert kind_of("чёрные ботинки")[0] == "boots" and kind_of("something nice") is None
    assert colour_of("Rose Bag — Black", last=True) == "black" and colour_of("schwarze Jacke") == "black"
    assert parse_street_name("12-black-zara-boots-camel-h-m-coat-vintage-bag_400.jpg") == [
        ("boots", "black"), ("coats", "brown")]


def test_parse_queries():
    b, h = ["prada", "acne studios", "boss", "stone island"], ["prada", "saint laurent"]
    q = parse("black wool coat under 300, women", b, h)
    assert (q.kind, q.colour, q.gender, q.max_price) == ("coats", "black", "women", 300)
    q = parse("an outfit like Prada for 600", b, h)
    assert (q.house, q.brand, q.outfit, q.max_price) == ("prada", None, True, 600)
    q = parse("Prada bag 1.200 €", b, h)
    assert (q.brand, q.house, q.kind, q.max_price) == ("prada", None, "bags", 1200)
    q = parse("в духе Saint Laurent до 700", b, h)
    assert (q.house, q.max_price) == ("saint laurent", 700)
    q = parse("кожаная куртка мужская до 400", b, h)
    assert (q.kind, q.gender, q.max_price) == ("jackets", "men", 400) and "leather" in english(q)
    q = parse("stone island hoodie 40% off", b, h)
    assert (q.brand, q.kind, q.min_discount) == ("stone island", "hoodies", 0.4)
    assert parse("a jacket like a boss", b, h).brand is None
    assert parse("Boss coat", b, h).brand == "boss"


# ---- stylist ----------------------------------------------------------------

def _first(card):
    return {s["slot"]: s["options"][0] for s in card["slots"]}


def test_shop_look_matches_colour_per_slot(shop):
    got = _first(shop.shop_look(look(top="black", bottom="red", shoes="black")))
    assert {s: i["colour"] for s, i in got.items()} == {"top": "black", "bottom": "red", "shoes": "black"}


def test_budget_is_respected_and_optional_slots_go_first(shop):
    worn = look(outer="black", top="red", bottom="black", shoes="black", bag="red")
    full = shop.shop_look(worn, budget=300)
    assert set(_first(full)) == {"outer", "top", "bottom", "shoes", "bag"} and full["total"] <= 300
    for s in full["slots"]:                      # any single swap still fits
        rest = full["total"] - s["options"][0]["price"]
        assert all(rest + o["price"] <= 300 for o in s["options"])
    tight = shop.shop_look(worn, budget=160)
    assert set(_first(tight)) == {"top", "bottom", "shoes"} and "bag" in tight["note"]
    assert shop.shop_look(worn, budget=20)["slots"] == []


def test_spirit_leaves_the_house_itself_out(shop):
    card = shop.ask("an outfit like Prada")
    assert card["reference"]["title"].startswith("Prada") and card["recipe"]["variant"] == 0
    assert all(o["brand"] != "Prada" for s in card["slots"] for o in s["options"])
    assert "shop request" in card["text"]


def test_around_keeps_the_piece_and_uses_a_look_that_wears_it(shop):
    red_dress = next(i for i in shop.catalog.items if i.kind == "dresses" and i.colour == "red")
    card = shop.around(red_dress.id)
    kept = [s for s in card["slots"] if s["kept"]]
    assert card["reference"]["look"] == 1 and kept[0]["options"][0]["id"] == red_dress.id
    assert not {"top", "bottom"} & {s["slot"] for s in card["slots"]}


def test_search_filters_and_explains_empty(shop):
    items = shop.ask("black t-shirt under 200")["items"]
    assert items and all(i["kind"] == "tshirts" and i["colour"] == "black" and i["price"] <= 200 for i in items)
    assert "cheapest match is 50" in shop.ask("t-shirt under 20")["note"]
    assert {i["brand"] for i in shop.ask("Prada")["items"]} == {"Prada"}


def test_similar_and_cheaper(shop):
    it = next(i for i in shop.catalog.items if i.kind == "bags" and i.price == 400 and i.colour == "red")
    got = shop.similar(it.id, cheaper=True)["items"]
    assert got[0]["colour"] == "red" and all(i["price"] <= 320 and i["id"] != it.id for i in got)
    with pytest.raises(KeyError):
        shop.similar(999)


def test_pieces_of_a_styling_card(shop):
    card = shop.pieces([{"slot": "Top", "item": "red t-shirt"}, {"slot": "Aura", "item": "confidence"}])
    assert len(card["slots"]) == 1 and card["slots"][0]["options"][0]["colour"] == "red"
    assert card["note"].startswith("1 piece")


def test_votes_hide_and_steer(shop):
    first = shop.ask("t-shirt")["items"][0]
    shop.vote(first["id"], -1)
    assert first["id"] not in {i["id"] for i in shop.ask("t-shirt")["items"]}
    shop.vote(first["id"], 0)
    for it in [i for i in shop.catalog.items if i.colour == "red"][:8]:
        shop.vote(it.id, 1)
    reds = [i["colour"] for i in shop.ask("bag")["items"][:3]]
    assert reds == ["red"] * 3


def test_market_and_price_history(tmp_path, rows):
    rows[0]["history"] = [("2026-11-10 08:00:00", 90)]
    s = Shopper(Catalog(make_db(tmp_path / "r.db", rows), make_heads()))
    m = s.market("Prada")
    assert m["items"] == 14 and m["median"] == 400 and s.market("Nobody") is None
    assert s.catalog.history([1])[1] == [("2026-11-10", 90.0), ("2026-11-28", 50.0)]
    assert _deal([("2026-11-10", 90.0), ("2026-11-28", 50.0)], 50, 0) == "down from 90 €, seen 2026-11-10"
    assert _deal([("2026-11-28", 50.0)], 50, 0.4) == "the old price is the shop's own figure"


def test_frontier_keeps_cheaper_candidates():
    assert _frontier(np.array([9, 8, 10, 7, 7.5, 3]), keep=2) == [0, 1, 3, 5]


def test_crop_boxes_join_shoes_and_read_jackets():
    class R:
        def __init__(self, label, box):
            self.label, self.box = label, box
    found = boxes([R("Left-shoe", (0, 0, 2, 2)), R("Right-shoe", (3, 1, 5, 4)), R("Upper-clothes", (1, 1, 2, 2))], True)
    assert found == {"shoes": (0, 0, 5, 4), "outer": (1, 1, 2, 2)}


# ---- agent and API ------------------------------------------------------------

class _LLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = ""

    def chat(self, messages, **kw):
        self.seen = messages[-1].content
        return self.replies.pop(0)


def test_agent_shop_tool_emits_card(shop):
    from fg.brain.agent import ReActAgent
    llm = _LLM("Action: shop[black t-shirt under 200]", "Final: Take the Acme one.")
    res = ReActAgent(llm, shopper=shop).run("find me a black tee")
    assert res.cards[0]["type"] == "shop" and "€" in llm.seen
    llm = _LLM("Action: shop[black t-shirt]", "Final: I cannot shop right now.")
    assert ReActAgent(llm).run("find me a black tee").cards == [] and "do not name products" in llm.seen


def test_lineage_card_gets_the_market(shop):
    from fg.brain.agent import ReActAgent
    from fg.kg.schema import Triple
    from fg.kg.store import KnowledgeGraph
    kg = KnowledgeGraph(":memory:")
    kg.add_triples([Triple("Prada", "based_in", "Milan", "brand", "city", "wikidata")])
    llm = _LLM("Action: kg[Prada]", "Final: Milan.")
    res = ReActAgent(llm, kg=kg, shopper=shop).run("Prada?")
    assert res.cards[0]["market"]["items"] == 14 and "in the shops now" in llm.seen


def test_api(shop, monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from fg.api import app as api
    assert fastapi
    monkeypatch.setitem(api._state, "shopper", shop)
    c = TestClient(api.create_app())
    assert c.get("/shop/status").json()["items"] == 42
    card = c.post("/shop/ask", json={"text": "like Prada", "max_price": 300}).json()
    assert card["type"] == "outfit" and card["total"] <= 300
    assert c.post("/shop/outfit", json=card["recipe"] | {"variant": 1}).json()["reference"] != card["reference"]
    item = card["slots"][0]["options"][0]["id"]
    assert c.post("/shop/outfit", json={"item_id": item}).json()["slots"]
    assert c.post("/shop/vote", json={"item_id": item, "value": 1}).json()["ok"]
    assert c.post("/shop/similar", json={"item_id": 12345}).status_code == 404
    monkeypatch.setitem(api._state, "shopper", None)
    assert c.post("/shop/ask", json={"text": "x"}).status_code == 503


def test_colour_is_strict_and_says_when_it_is_missing(shop):
    from fg.shop.query import ShopQuery
    card = shop.search(ShopQuery(raw="green bag", kind="bags", colour="green"))
    assert card["items"] and card["note"].startswith("None in green")


def test_backup_never_replaces_a_fuller_copy(tmp_path, rows, monkeypatch):
    monkeypatch.setattr(cat_mod, "_backup_path", lambda: tmp_path / "shop" / "copy.db")
    path, n = cat_mod.backup(make_db(tmp_path / "live.db", rows))
    assert n == len(rows) and len(Catalog(path, make_heads())) == n
    with pytest.raises(ValueError):
        cat_mod.backup(make_db(tmp_path / "pruned.db", rows[:3]))
    assert cat_mod._count(path) == n


def test_shared_words_never_contradict_the_product_colour():
    from fg.shop.stylist import _Concepts

    class C:
        generation, items = 0, [type("I", (), dict(slot="top", colour="black"))]
        vectors, heads = np.array([[9.0, 9.0]]), type("H", (), dict(
            centre=staticmethod(lambda v, d: v), in_slot=staticmethod(lambda v, s: v)))
    k = _Concepts.__new__(_Concepts)
    k.c, k._gen, k.T, k.terms = C, 0, np.eye(2), ["red", "leather"]
    k.shape, k.look_mu, k.look_sd = np.zeros(2, bool), 0, 1
    k.stats = {"top": (0, 1)}
    assert k.shared(np.array([9.0, 9.0]), 0, "photo") == ["leather"]


# ---- recipes: changing the outfit on screen ----------------------------------

def test_recipe_keeps_pins_and_applies_changes(shop):
    card = shop.make({"look": 2, "budget": 900})
    assert card["recipe"]["look"] == 2 and card["reference"]["house_key"] == "prada"
    other = card["slots"][1]["options"][1]
    again = shop.make({"look": 2, "budget": 500, "pins": [other["id"]]})
    slot = next(s for s in again["slots"] if s["slot"] == other["slot"])
    assert slot["options"][0]["id"] == other["id"] and not slot["kept"] and again["total"] <= 500
    assert "shoes" not in _first(shop.make({"look": 2, "without": ["shoes"]}))
    reds = _first(shop.make({"look": 2, "colours": {"all": "red"}}))
    assert {i["colour"] for i in reds.values()} == {"red"}
    assert "no green top" in shop.make({"look": 2, "colours": {"top": "green"}})["note"].lower()
    with pytest.raises(KeyError):
        shop.make({"look": 999})


def test_wall_has_one_look_per_house(shop):
    assert [w["house"] for w in shop.wall()] == ["Prada"]


@pytest.mark.parametrize("text, current, to", [
    ("Prada", False, "house"), ("who founded Prada?", False, "house"), ("кто основал Prada", True, "house"),
    ("an outfit like Prada for 600", True, "shop"), ("Prada bags", False, "shop"), ("black boots", True, "shop"),
    ("is quiet luxury still trending?", False, "ask"), ("how are Prada and Dior connected?", False, "ask"),
    ("hello", False, "ask"), ("cheaper", False, "ask"), ("cheaper", True, "refine")])
def test_route(text, current, to):
    from fg.shop.route import route
    q = parse(text, ["prada", "dior"], ["prada", "dior"])
    assert route(text, q, current=current, houses={"prada", "dior"})["to"] == to


@pytest.mark.parametrize("text, change", [
    ("дешевле", {"factor": 0.75}), ("under 400", {"budget": 400}), ("for men", {"gender": "men"}),
    ("all black", {"colours": {"all": "black"}}), ("make the shoes red", {"colours": {"shoes": "red"}}),
    ("без сумки", {"without": ["bag"]}), ("swap the shoes", {"swap": "shoes"}), ("another look", {"another": True}),
    ("no leather", {"avoid": "leather"}), ("warmer", {"mood": "warmer"})])
def test_refinements(text, change):
    from fg.shop.route import refinement
    assert refinement(text, parse(text)) == change


def test_house_page_shows_only_checked_facts():
    from fg.brain.cards import build_lineage_card
    from fg.kg.house import house_keys, house_page, page_text
    from fg.kg.schema import Triple
    from fg.kg.store import KnowledgeGraph
    kg = KnowledgeGraph(":memory:")
    kg.add_triples([Triple("Prada", "founded_by", "Mario Prada", "brand", "person", "wikidata"),
                    Triple("Prada", "based_in", "Milan", "brand", "city", "wikidata"),
                    Triple("Prada", "founded_by", "Pierpaolo Piccioli", "brand", "designer", "web:https://x"),
                    Triple("Prada", "part_of", "LVMH group", "brand", "brand", "some article"),
                    Triple("Prada", "known_for", "nylon", "brand", "material", "some article")])
    page = house_page(kg, "prada")
    assert page["founders"] == ["Mario Prada"] and page["group"] == "" and page["unchecked"] == 3
    assert "LVMH" not in page_text(page) and house_keys(kg) == {"prada"} and house_page(kg, "Nobody") is None
    card = build_lineage_card(kg, "Prada")
    assert "part of" not in card["by_relation"] and card["by_relation"]["founded by"] == ["Mario Prada"]
    assert card["by_relation"]["known for"] == ["nylon"] and card["unchecked"] == 2


def test_blend_wears_pinned_garments_and_mixes_looks(shop):
    boots = next(i for i in shop.catalog.items if i.kind == "shoes" and i.colour == "red")
    card = shop.make({"looks": [0, 2], "items": [boots.id], "budget": 700})
    got = _first(card)
    assert got["shoes"]["id"] == boots.id and {"top", "bottom"} <= set(got) and card["total"] <= 700
    assert shop.make({"looks": [0]})["title"] == "In the spirit of Prada"
    alone = shop.make({"items": [boots.id]})                    # no picture: a look that wears it is found
    assert alone["reference"]["look"] == 1 and _first(alone)["shoes"]["id"] == boots.id
    assert shop.make({"items": [12345]})["type"] == "shop"


def test_library_finds_looks_by_house_and_time(shop):
    assert len(shop.library()) == 1 and len(shop.library("Prada")) == 3
    assert [x["look"] for x in shop.library("Prada 2021")] == [1]
    assert len(shop.library("prada 2020s")) == 3 and shop.library("Prada 1990s") == []


# ---- the person: sizes, taste ------------------------------------------------

def _me(**sizes):
    return lambda: {"gender": None, "budget": None, "sizes": {"clothes": "", "shoes": "", "waist": ""} | sizes}


def test_outfits_come_in_the_persons_size(shop):
    worn = look(top="black", bottom="red", shoes="black")
    shop._profile = _me(clothes="M")                 # every garment of the test shop comes in S and M
    card = shop.shop_look(worn)
    tops = next(s for s in card["slots"] if s["slot"] == "top")["options"]
    assert all(o["size_ok"] is True for o in tops)
    shop._profile = _me(clothes="XL")
    card = shop.shop_look(worn)
    assert "in your size" in card["note"]            # said, and the outfit is still shown
    assert all(o["size_ok"] is False for s in card["slots"] if s["slot"] == "top" for o in s["options"])
    shop._profile = _me()
    assert all(o["size_ok"] is None for s in shop.shop_look(worn)["slots"] for o in s["options"])


def test_profile_gender_and_budget_are_defaults(shop):
    shop._profile = lambda: {"gender": "men", "budget": None, "sizes": {}}
    assert shop.ask("t-shirt")["items"] == []         # the test shop only has womenswear
    assert shop.ask("women's t-shirt")["items"]       # named in the request: that wins
    shop._profile = lambda: {"gender": None, "budget": 200, "sizes": {}}
    assert shop.ask("an outfit like Prada")["total"] <= 200


def test_consultation_spreads_and_votes_count(shop):
    card = shop.consult(seed=1)
    ids = [i["id"] for i in card["items"]]
    assert card["type"] == "consult" and 10 <= len(ids) <= 20 and len(set(ids)) == len(ids)
    assert len({i["slot"] for i in card["items"]}) >= 4
    shop.vote(ids[0], 1)
    shop.vote(ids[1], -1)
    again = shop.consult(seed=2)
    assert again["votes"] == 2 and again["liked"] == 1
    assert [i["id"] for i in shop.liked()["items"]] == [ids[0]]
    shop.forget_taste()
    assert shop.liked()["items"] == [] and shop.consult(seed=3)["votes"] == 0


def test_api_profile_taste_uploads_and_health(shop, monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from fg.api import app as api
    from fg.config import settings
    monkeypatch.setitem(api._state, "shopper", shop)
    monkeypatch.setattr(settings, "data_dir", tmp_path)

    class LLM:
        def available(self):
            return {"up": False, "error": "connection refused"}
    monkeypatch.setitem(api._state, "llm", LLM())
    c = TestClient(api.create_app())
    h = c.get("/health").json()
    assert h["llm"]["up"] is False and h["shop"]["ready"] is True
    assert c.post("/profile", json={"sizes": {"clothes": "M"}, "gender": "women"}).json()["sizes"]["clothes"] == "M"
    assert c.get("/profile").json()["gender"] == "women"
    items = c.get("/taste/consult", params={"seed": 1}).json()["items"]
    assert items and all(i["size_ok"] is True for i in items if i["slot"] in ("top", "bottom", "dress", "outer"))
    c.post("/shop/vote", json={"item_id": items[0]["id"], "value": 1})
    assert [i["id"] for i in c.get("/shop/liked").json()["items"]] == [items[0]["id"]]
    assert c.delete("/taste").json()["votes"] == 0
    png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    url = c.post("/uploads", json={"data": png}).json()["url"]
    assert url.startswith("/uploads/") and c.get(url).status_code == 200
    assert c.post("/uploads", json={"data": "data:text/html;base64,PGI+"}).status_code == 422
    assert c.get("/uploads/../../etc/passwd").status_code == 404
    assert c.post("/agent/stop/nope").json() == {"stopped": False}
    assert len(c.get("/bootstrap/questions").json()) == 10
    monkeypatch.setitem(api._state, "kg", None)
    route = lambda text: c.post("/route", json={"text": text, "current": True}).json()["to"]
    assert route("rate my outfit") == "critique" and route("add pictures that fit my moodboard") == "board_pictures"
    assert route("style this moodboard") == "style_board" and route("cheaper") == "refine"
