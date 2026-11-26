"""Free-text values move onto the vocabulary nodes they name."""
import sqlite3

import numpy as np

from fg.kg import vocab_link as V

COLS = "subject_key, subject, subject_type, relation, object_key, object, object_type, source"


def _db(path, rows):
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE triples ({COLS}, UNIQUE(subject_key, relation, object_key))")
    con.executemany("INSERT INTO triples VALUES (?,?,?,?,?,?,?,?)", rows)
    con.commit(); con.close()


def test_string_pass(tmp_path):
    rows = []
    for i in range(3):                                   # hubs: silk, satin, jeans, tights with degree 3
        for k, t in (("silk", "material"), ("satin", "material"), ("jeans", "garment"), ("tights", "garment")):
            rows.append((f"c{i}", f"C{i}", "collection", "uses_material" if t == "material" else "features",
                         k, k, t, "vision"))
    rows += [("chanel", "Chanel", "brand", "uses_material", "silk or satin", "Silk or satin", "material", "chanel"),
             ("levis", "Levis", "brand", "known_for", "bell bottom jeans", "bell-bottom jeans", "garment", "x"),
             ("dior", "Dior", "brand", "known_for", "very tight fit", "very tight fit", "garment", "x"),
             ("gucci", "Gucci", "brand", "uses_material", "light fabric", "light fabric", "material", "x")]
    _db(tmp_path / "kg.sqlite", rows)
    rep = V.run_string(tmp_path / "kg.sqlite", out=str(tmp_path / "r.json"))
    con = sqlite3.connect(tmp_path / "kg.sqlite")
    got = {(r[0], r[1]) for r in con.execute("SELECT subject_key, object_key FROM triples")}
    assert ("chanel", "silk") in got and ("chanel", "satin") in got
    assert ("levis", "jeans") in got
    assert ("dior", "very tight fit") in got          # 'tight' is not the garment 'tights'
    assert not any(s == "gucci" for s, _ in got)       # generic value dropped
    assert rep["nodes_linked"] == 2 and rep["nodes_dropped"] == 1


def test_embed_candidates_threshold_and_margin():
    vec = {"glossy": [1, 0, 0], "shiny": [0.99, 0.14, 0], "matte": [0, 1, 0], "lustrous": [0.7, 0.7, 0]}
    enc = lambda xs: np.array([np.array(vec[x]) / np.linalg.norm(vec[x]) for x in xs])  # noqa: E731
    names = {k: k for k in vec}
    got = V.embed_candidates(["glossy", "lustrous"], ["shiny", "matte"], names, enc, threshold=0.9)
    assert [g[:2] for g in got] == [("glossy", "shiny")]   # lustrous is equally close to both: no link
