"""Articles from data/raw/trafilatura: parsing, review -> collection, skip rules, read-back rules (no LLM)."""
import json

from fg.kg import articles as A
from fg.kg.ontology import RELATIONS
from fg.kg.schema import Triple

PROSE = "\n".join(f"In look {i}, Louise Trotter softens structured daywear with silk and fil coupé that mimics fur. "
                  f"The tailoring is precise and the accessories feel generational, a purse from a grandmother."
                  for i in range(8))


def _write(d, name, title, url, body):
    (d / name).write_text(f"TITLE: {title}\nAUTHOR: x\nDATE: 2026-03-01\nURL: {url}\n\n{body}")


def test_collection_names_from_headlines():
    assert A.collection_name("Loewe Fall 2026: Unserious Luxury, Serious Fun") == ("Loewe Fall 2026 Ready-to-Wear", "Loewe")
    assert A.collection_name("Burberry AW26: Daniel Lee takes us out")[0] == "Burberry Fall 2026 Ready-to-Wear"
    assert A.collection_name("Prada Women’s Fall 2026 Ready-to-Wear")[0] == "Prada Fall 2026 Ready-to-Wear"
    assert A.collection_name("Khaite’s Spring/Summer 2026 Show")[0] == "Khaite Spring 2026 Ready-to-Wear"
    assert A.collection_name("Rick Owens FW26", "paris-fashion-week-mens")[0] == "Rick Owens Fall 2026 Menswear"
    assert A.collection_name("Jacquemus Resort 2026")[0] == "Jacquemus Resort 2026"
    for t in ("MFW: How To Watch Gucci's Fall/Winter 2026 Show", "Street style AW26: The loudest looks",
              "Undercover and Dickies Team Up for SS26 Line", "Can A Perfume Make You Fall In Love?"):
        assert A.collection_name(t) is None, t
    assert A.listed_house_show("Pierpaolo Piccioli Channels His Euphoric Charge for Balenciaga FW26")[1] == "Balenciaga"


def test_parse_and_skip_rules(tmp_path):
    gallery = "Loewe Fall 2026 Ready-to-Wear Collection at Paris Fashion Week\n-\n" * 20
    _write(tmp_path, "a.txt", "Loewe Fall 2026: Serious Fun", "https://wwd.com/runway/fall-2026/paris/loewe/review/",
           gallery + PROSE)
    _write(tmp_path, "b.txt", "The Best Spas Around the World", "https://coveteur.com/spas", PROSE)
    _write(tmp_path, "c.txt", "Agnona Fall 2026", "https://wwd.com/gallery/agnona-1238640404/", gallery)
    _write(tmp_path, "d.txt", "2026 Fall Ready-to-Wear", "https://wwd.com/runway/fall-2026/",
           "\n".join(f"Brand {i} Fall 2026 Ready-to-Wear Collection and a few more words here" for i in range(30)))
    _write(tmp_path, "e.txt", "Copy", "https://wwd.com/runway/fall-2026/paris/loewe/review/", PROSE)
    arts, why = A.articles(tmp_path)
    assert [a["file"] for a in arts] == ["a.txt"]
    assert arts[0]["kind"] == "show" and arts[0]["collection"] == "Loewe Fall 2026 Ready-to-Wear"
    assert arts[0]["text"].count("at Paris Fashion Week") == 1          # repeated gallery captions once
    assert why == {"lifestyle": 1, "under 80 words": 1, "headlines or captions, no prose": 1, "duplicate url": 1}


def test_read_back_moves_look_facts_to_the_collection(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    url = "https://hypebeast.com/2026/3/bottega-veneta-winter-2026"
    _write(raw, "bv.txt", "Bottega Veneta Winter 2026 Explores Brutalism", url, PROSE)
    _write(raw, "news.txt", "Meryll Rogge takes Marni", "https://dazeddigital.com/rogge-marni", PROSE)
    out = tmp_path / "triples.jsonl"
    rows = [("Bottega Veneta", "brand", "uses_material", "silk", "material", url),
            ("Bottega Veneta", "brand", "creative_director", "Louise Trotter", "designer", url),
            ("Bottega Veneta FW26", "collection", "features", "trench coat", "garment", url)]
    out.write_text("\n".join(json.dumps({"subject": s, "subject_type": st, "relation": r, "object": o,
                                         "object_type": ot, "source": "web:" + u}) for s, st, r, o, ot, u in rows)
                   + "\n" + json.dumps({"done": url}) + "\n")
    got = {(d["subject"], d["relation"], d["object"]) for d in A.raw_rows(out, raw)}
    coll = "Bottega Veneta Fall 2026 Ready-to-Wear"
    assert got == {(coll, "uses_material", "silk"), ("Bottega Veneta", "creative_director", "Louise Trotter"),
                   (coll, "features", "trench coat")}
    tt = A.title_triples(raw)
    assert [(t.subject, t.relation, t.object) for t in tt] == [(coll, "part_of", "Bottega Veneta")]
    assert ("collection", "brand") in RELATIONS["part_of"]
    heads = A.headlines(raw)
    src = "web:https://dazeddigital.com/rogge-marni"
    assert A.in_headline(Triple("Marni", "creative_director", "Meryll Rogge", "brand", "designer", src), heads)
    assert not A.in_headline(Triple("Marni", "based_in", "Milan", "brand", "place", src), heads)


def test_review_keeps_only_a_creative_director_named_twice(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    url = "https://wwd.com/runway/fall-2026/paris/mugler/review/"
    body = PROSE + "\nMiguel Castro Freitas showed his second collection. Castro Freitas cut it close, as Celine did with Hedi Slimane."
    _write(raw, "mugler-review.txt", "Mugler Fall 2026: Power Trip", url, body)
    reviews, heads = A.review_houses(raw), A.headlines(raw)
    ok = lambda o: A.house_fact_ok(Triple("Mugler", "creative_director", o, "brand", "designer", "web:" + url),
                                   heads, reviews)
    assert ok("Miguel Castro Freitas") and not ok("Hedi Slimane")
    assert not A.house_fact_ok(Triple("Celine", "creative_director", "Hedi Slimane", "brand", "designer",
                                      "web:" + url), heads, reviews)
    assert A.eponymous_houses(raw) == set()
    out = tmp_path / "t.jsonl"
    out.write_text(json.dumps({"subject": "Mugler", "subject_type": "brand", "relation": "founded_by",
                               "object": "Miguel Castro Freitas", "object_type": "designer", "source": "web:" + url}) + "\n")
    assert A.raw_rows(out, raw) == []                  # founders are not taken from a review


def test_dated_collection_names_are_valid_entities():
    t = Triple("Loewe Fall 2026 Ready-to-Wear", "features", "leather trench", "collection", "garment", "web:x")
    assert t.is_valid()
    assert not Triple("ysl fall 1960 dior collection", "features", "trench coat", "garment", "garment", "x").is_valid()
