"""Entity-resolution repair: person vs eponymous house, houses typed as designers, fragments."""
import sqlite3

from fg.kg import repair as R

COLS = "subject_key, subject, subject_type, relation, object_key, object, object_type, source"


def _db(path, rows):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE triples (subject_key TEXT, subject TEXT, subject_type TEXT, relation TEXT, "
                "object_key TEXT, object TEXT, object_type TEXT, source TEXT, UNIQUE(subject_key, relation, object_key))")
    con.executemany("INSERT INTO triples VALUES (?,?,?,?,?,?,?,?)", rows)
    con.commit(); con.close()


def _kg(path):
    con = sqlite3.connect(path)
    rows = {(r[0], r[1], r[2]) for r in con.execute("SELECT subject_key, relation, object_key FROM triples")}
    types = dict(con.execute("SELECT subject_key, subject_type FROM triples UNION SELECT object_key, object_type FROM triples"))
    return rows, types


def test_repair(tmp_path):
    # raw extraction: the founder folded into the house, a house typed as a designer, a surname-only node
    raw = [
        ("balenciaga", "Balenciaga", "brand", "founded_by", "balenciaga", "Cristóbal Balenciaga", "designer", "balenciaga"),
        ("balenciaga", "Balenciaga", "brand", "based_in", "paris", "Paris", "city", "balenciaga"),
        ("celine", "Celine", "brand", "creative_director", "phoebe philo", "Phoebe Philo", "designer", "celine brand"),
        ("dior", "Dior", "brand", "creative_director", "slimane", "Slimane", "designer", "dior"),
        ("prada s p a", "Prada S.p.A.", "brand", "based_in", "milan", "Milan", "city", "prada"),
        ("gucci", "Gucci", "brand", "creative_director", "alexander mcqueen", "Alexander McQueen", "designer", "x"),
    ]
    # current KG: celine typed designer by the majority vote; dataset rows kept as they are
    cur = [
        ("celine", "Celine", "designer", "known_for", "minimalism", "minimalism", "aesthetic", "x"),
        ("balenciaga", "Balenciaga", "brand", "based_in", "paris", "Paris", "place", "balenciaga"),
        ("hedi slimane", "Hedi Slimane", "designer", "collaborated_with", "karl lagerfeld", "Karl Lagerfeld", "designer", "x"),
        ("prada", "Prada", "brand", "based_in", "milan", "Milan", "place", "x"),
        ("alexander mcqueen", "Alexander McQueen", "brand", "based_in", "london", "London", "place", "x"),
        ("alexander mcqueen fall 2009", "Alexander McQueen Fall 2009", "collection", "part_of", "alexander mcqueen",
         "Alexander McQueen", "brand", "vision:vogue_top15"),
    ]
    _db(tmp_path / "raw.sqlite", raw)
    _db(tmp_path / "kg.sqlite", cur)
    rep = R.repair(tmp_path / "kg.sqlite", tmp_path / "raw.sqlite", out=str(tmp_path / "rep.json"))
    rows, types = _kg(tmp_path / "kg.sqlite")
    assert ("balenciaga", "founded_by", "cristobal balenciaga") in rows          # founder is a person now
    assert ("celine", "creative_director", "phoebe philo") in rows and types["celine"] == "brand"
    assert ("dior", "creative_director", "hedi slimane") in rows                # surname merged
    assert "prada s p a" not in types                                           # corporate form merged
    assert ("gucci", "creative_director", "alexander mcqueen_designer") in rows  # person beside the house
    assert types["alexander mcqueen"] == "brand"
    assert ("alexander mcqueen fall 2009", "part_of", "alexander mcqueen") in rows
    assert (tmp_path / "kg.before_repair.sqlite").exists() and rep["before"] == len(cur)
