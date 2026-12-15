"""Brand list, alias merges, page selection, eponymous houses and the load step (no network, no LLM)."""
import json
import sqlite3
from dataclasses import asdict

from fg.kg import brands as B
from fg.kg.ontology import RELATIONS, TYPES, source_group
from fg.kg.schema import Triple, canonical_entity

LIST = [{"name": "Supreme", "tier": "street", "aliases": []},
        {"name": "Rick Owens", "tier": "archive", "aliases": ["DRKSHDW"]},
        {"name": "Comme des Garçons", "tier": "archive", "aliases": ["CDG"]}]


def test_brand_list_and_tiers():
    bs = B.read_brands()
    assert len(bs) >= 130 and {b["tier"] for b in bs} == {"luxury", "premium", "street", "archive", "niche"}
    t = B.tier_triples(bs[:1])[0]
    assert t.relation == "has_tier" and ("brand", "tier") in RELATIONS["has_tier"] and "tier" in TYPES
    assert source_group(t.source) == "curated" and source_group("web:https://hypebeast.com/x") == "web"


def test_aliases_merge_but_ambiguous_ones_do_not():
    assert canonical_entity("CDG") == canonical_entity("Comme des Garcons") == "comme des garcons"
    assert canonical_entity("BAPE") == "a bathing ape" and canonical_entity("YSL") == "saint laurent"
    assert canonical_entity("Essentials") == "essentials" and canonical_entity("BBC") == "bbc"


def test_pick_results_prefers_pages_about_the_brand():
    b = LIST[0]
    news = [{"url": f"https://hypebeast.com/2024/{i}/supreme-fall-drop-{i}", "title": f"Supreme drop {i}",
             "snippet": ""} for i in range(5)]
    res = news + [
        {"url": "https://www.supremecourt.gov/x", "title": "Supreme Court", "snippet": ""},
        {"url": "https://en.wikipedia.org/wiki/Supreme_(brand)", "title": "Supreme (brand)", "snippet": ""},
        {"url": "https://www.highsnobiety.com/p/supreme-history/", "title": "The history of Supreme", "snippet": ""},
        {"url": "https://www.supremenewyork.com/shop/jackets", "title": "Jackets", "snippet": ""},
        {"url": "https://www.supremenewyork.com/about", "title": "About", "snippet": ""},
        {"url": "https://www.vogue.com/article/x", "title": "Prada review", "snippet": "no mention"}]
    got = B.pick_results(res, b, max_news=2)
    assert [r["kind"] for r in got] == ["profile"] * 2 + ["news"] * 2
    assert {r["url"] for r in got[:2]} == {"https://www.highsnobiety.com/p/supreme-history/",
                                           "https://www.supremenewyork.com/about"}


def test_chunks_only_where_the_brand_is_named():
    text = ("filler " * 300) + "Rick Owens showed in Paris " + ("filler " * 300)
    ch = B.brand_chunks(text, LIST[1])
    assert len(ch) == 1 and "Rick Owens" in ch[0]


def test_load_splits_eponymous_designer_and_adds_tiers(tmp_path, monkeypatch):
    db = tmp_path / "kg.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE triples (id INTEGER PRIMARY KEY, subject_key TEXT, subject TEXT, subject_type TEXT, "
                "relation TEXT, object_key TEXT, object TEXT, object_type TEXT, source TEXT, "
                "UNIQUE(subject_key, relation, object_key))")
    con.execute("INSERT INTO triples (subject_key, subject, subject_type, relation, object_key, object, object_type,"
                " source) VALUES ('rick owens','Rick Owens','designer','based_in','paris','Paris','place','wiki')")
    con.execute("INSERT INTO triples (subject_key, subject, subject_type, relation, object_key, object, object_type,"
                " source) VALUES ('supreme','Supreme','designer','based_in','new york','New York','place','wiki')")
    con.commit(); con.close()
    cache = tmp_path / "web"; cache.mkdir()
    t = Triple("Supreme", "collaborated_with", "Nike", "brand", "brand", "web:https://hypebeast.com/a")
    (cache / "supreme.triples.jsonl").write_text(json.dumps(asdict(t)) + "\n" + json.dumps({"done": "x"}) + "\n")
    monkeypatch.setattr(B, "CACHE", cache)
    monkeypatch.setattr(B, "read_brands", lambda *a, **k: LIST)
    monkeypatch.setattr("fg.kg.ontology.clean", lambda db: None)
    monkeypatch.setattr(B, "stats", lambda db: {})
    B.load(db)
    rows = set(sqlite3.connect(db).execute("SELECT subject_key, relation, object_key FROM triples"))
    assert ("rick owens_designer", "based_in", "paris") in rows
    assert ("rick owens", "has_tier", "archive tier") in rows
    assert ("supreme", "collaborated_with", "nike") in rows
    assert sqlite3.connect(db).execute("SELECT subject_type FROM triples WHERE subject_key='supreme' AND "
                                       "relation='based_in'").fetchone()[0] == "brand"
