"""Tenures (dates, show seasons, Wikidata rows) and the inference rules that use them."""
import sqlite3
from datetime import date

from fg.kg import infer as I
from fg.kg import tenures as T

COLS = "subject_key, subject, subject_type, relation, object_key, object, object_type, source"


def test_show_dates_and_bounds():
    assert T.show_date("spring", 2013) == date(2012, 9, 25)          # shown the previous September
    assert T.show_date("fall", 2013) == date(2013, 2, 25)
    assert T.parse_show("gucci pre fall 2024") == ("fall", 2024, "pre-fall")
    assert T.parse_show("dior fall 2010 menswear") is None
    assert T.parse_bound("1995", True) == date(1995, 12, 31)
    assert T.parse_bound("Resort 2020", False) == date(2019, 5, 20)


def test_wikidata_rows_roles():
    b = [{"house": {"value": "http://www.wikidata.org/entity/Q1"}, "personLabel": {"value": "Tom Ford"},
          "roleLabel": {"value": "creative director"}, "start": {"value": "1994-01-01T00:00:00Z"},
          "kind": {"value": "employer"}},
         {"house": {"value": "http://www.wikidata.org/entity/Q1"}, "personLabel": {"value": "Domenico De Sole"},
          "start": {"value": "1995-01-01T00:00:00Z"}, "kind": {"value": "ceo"}},
         {"house": {"value": "http://www.wikidata.org/entity/Q1"}, "personLabel": {"value": "Q999"},
          "start": {"value": "2000-01-01T00:00:00Z"}, "kind": {"value": "employer"}}]
    rows = T.wikidata_rows(b, {"Q1": "Gucci"})
    assert [(r["person"], r["role"]) for r in rows] == [("Tom Ford", "creative_director"), ("Domenico De Sole", "executive")]


def _db(path, rows):
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE triples ({COLS}, UNIQUE(subject_key, relation, object_key))")
    con.executemany("INSERT INTO triples VALUES (?,?,?,?,?,?,?,?)", rows)
    con.commit(); con.close()


def test_deepen(tmp_path):
    rows = [("gucci", "Gucci", "brand", "creative_director", "domenico de sole", "Domenico De Sole", "designer", "gucci"),
            ("gucci", "Gucci", "brand", "founded_by", "aldo gucci", "Aldo Gucci", "designer", "gucci"),
            ("gucci", "Gucci", "brand", "founded_by", "guccio gucci", "Guccio Gucci", "designer", "wikidata")]
    for y in range(1996, 2004):     # Tom Ford era, all with a hood; one later collection
        c = f"gucci fall {y} ready to wear"
        rows += [(c, c.title(), "collection", "part_of", "gucci", "Gucci", "brand", "vision:vogue_top15"),
                 (c, c.title(), "collection", "uses_technique", "hood", "hood", "technique", "vision:styling")]
    c = "gucci fall 2016 ready to wear"
    rows += [(c, c.title(), "collection", "part_of", "gucci", "Gucci", "brand", "vision:vogue_top15")]
    for i in range(30):              # other collections without a hood (so the hood is a signature)
        c = f"prada fall {1990 + i} ready to wear"
        rows += [(c, c.title(), "collection", "part_of", "prada", "Prada", "brand", "vision:vogue_top15")]
    _db(tmp_path / "kg.sqlite", rows)
    tl = [T.Tenure("Gucci", "Tom Ford", "creative_director", "women", date(1995, 2, 25), date(2004, 2, 25), "curated"),
          T.Tenure("Gucci", "Alessandro Michele", "creative_director", "women", date(2015, 2, 25), None, "curated")]
    rep = I.deepen(tmp_path / "kg.sqlite", out=str(tmp_path / "r.json"), tenure_list=tl,
                   execs=[{"person": "Domenico De Sole", "house": "Gucci", "role": "executive"}])
    con = sqlite3.connect(tmp_path / "kg.sqlite")
    got = {(r[0], r[1], r[2]) for r in con.execute("SELECT subject_key, relation, object_key FROM triples")}
    assert ("gucci", "executive", "domenico de sole") in got
    assert ("gucci", "creative_director", "domenico de sole") not in got
    assert ("gucci fall 1999 ready to wear", "by_designer", "tom ford") in got
    assert ("gucci fall 2016 ready to wear", "by_designer", "alessandro michele") in got
    assert ("alessandro michele", "successor_of", "tom ford") in got
    assert ("tom ford", "known_for", "hood") in got
    assert ("gucci", "founded_by", "aldo gucci") not in got      # Wikidata names the founder
    assert con.execute("SELECT COUNT(*) FROM tenures").fetchone()[0] == 2
    assert rep["added"]["by_designer"] == 9


class _Resp:
    def __init__(self, code, js=None):
        self.status_code, self._js, self.headers = code, js or {}, {}

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _Session:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def get(self, url, **kw):
        self.calls += 1
        return self.answers.pop(0)

    post = get


def test_resolve_qids_skips_non_fashion_hits_and_retries(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    hits = {"search": [{"id": "Q1", "description": "French singer"}, {"id": "Q2", "description": "French fashion house"}]}
    s = _Session([_Resp(429), _Resp(200, hits), _Resp(200, {"search": [{"id": "Q9", "description": "village"}]})])
    got = T.resolve_qids(["Celine", "Nowhere"], s, cache=tmp_path / "q.json")
    assert got == {"Celine": "Q2"} and s.calls == 3
    assert T.resolve_qids(["Celine", "Nowhere"], _Session([]), cache=tmp_path / "q.json") == {"Celine": "Q2"}  # cached
