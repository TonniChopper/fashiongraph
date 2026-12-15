"""KG question answering vs text retrieval on 20 hand-written questions (experiments/kg_qa/questions.json).

KG side: each question's entities are linked to graph nodes (by name and expected type), its SPARQL template is
run over data/kg/fashion_kg.ttl, and the returned labels are scored against the gold answers:
precision (returned answers that are right), recall (gold answers returned), F1.

Text side (flat RAG baseline): BM25 over the same text the KG was extracted from plus the fashion books
(data/raw/wikipedia, data/raw/fashion_books), top-k chunks for the question. Score = recall of gold answers
whose name appears in the retrieved chunks. This is an upper bound for a RAG pipeline: a reader LLM still has to
pick the right names out of k chunks; precision is not defined without that reader.

    python experiments/kg_qa_eval.py                 # writes experiments/out/kg_qa_results.{json,md}
    python experiments/kg_qa_eval.py --ttl data/kg/fashion_kg.before_repair.ttl --tag before_repair
    python experiments/kg_qa_eval.py --llm           # + LLM answers from each context (laptop: Ollama or API)
    python experiments/kg_qa_eval.py --questions experiments/kg_qa/questions_heldout.json --tag heldout
                                                     # 34 questions written later, without looking at the graph
    python experiments/kg_qa_eval.py --questions experiments/kg_qa/questions_brands.json --tag brands --web
                                                     # 20 questions on the brand list; --web: BM25 also over the
                                                     # 853 harvested articles (the fair text baseline here)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fg.kg.rdf_export import FG, load, node_iri, run  # noqa: E402
from fg.kg.schema import canonical_entity, normalize_entity  # noqa: E402

QFILE = Path("experiments/kg_qa/questions.json")
PREFIX = ("PREFIX fg: <https://fashiongraph.org/ontology#>\n"
          "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n")
TEXT_DIRS = [Path("data/raw/wikipedia"), Path("data/raw/fashion_books")]
PERSON_TEMPLATES = {"founded_by", "directors_of", "successor_of", "shared_director", "founder_of_house_directed_by"}


# ------------------------------------------------------------------ KG side
def node_index(g) -> tuple[dict, dict]:
    """key -> class name, and normalised label -> [keys]."""
    rows = run(g, PREFIX + "SELECT ?k ?c ?l WHERE { ?n fg:key ?k ; a ?c ; rdfs:label ?l }")
    types = {r["k"]: r["c"].split("#")[-1].lower() for r in rows}
    by_label: dict[str, list] = {}
    for r in rows:
        by_label.setdefault(normalize_entity(r["l"]), []).append(r["k"])
    return types, by_label


def link(mention: str, types: dict, by_label: dict) -> list[str]:
    """Node keys for 'Name|type': the canonical key, the plain key, the '<name>_designer' key of a person whose
    name is also a house, or any node with that label — kept only if the node has the expected type."""
    name, want = mention.split("|")
    plain = normalize_entity(name)
    cands = [canonical_entity(name), plain, plain + "_designer"] + by_label.get(plain, [])
    return list(dict.fromkeys(k for k in cands if types.get(k) == want))


def kg_answers(g, q: dict, templates: dict, types: dict, by_label: dict) -> tuple[list[str], dict]:
    linked = {s: [k for m in q.get(s, []) for k in link(m, types, by_label)] for s in ("A", "B") if s in q}
    if any(not v for v in linked.values()):
        return [], linked
    sparql = templates[q["template"]]
    for s, keys in linked.items():
        sparql = sparql.replace("{%s}" % s, " ".join(f"<{node_iri(k)}>" for k in keys))
    return [r["ans"] for r in run(g, PREFIX + sparql)], linked


def split_answers(labels: list[str], person: bool) -> list[str]:
    out = []
    for lab in labels:
        parts = re.split(r",|\band\b|&", lab) if person else [lab]
        out += [normalize_entity(p) for p in parts if normalize_entity(p)]
    return list(dict.fromkeys(out))


def matches(ans: str, aliases: list[str]) -> bool:
    """Exact name, or the name followed by more words ('paris france', 'hedi slimane tom ford')."""
    return any(ans == (a := normalize_entity(x)) or ans.startswith(a + " ") for x in aliases)


def score_kg(answers: list[str], q: dict) -> dict:
    gold, ok = q["gold"], q.get("also_ok", [])
    hit = [g for g in gold if any(matches(a, g) for a in answers)]
    right = [a for a in answers if any(matches(a, g) for g in gold)]
    neutral = [a for a in answers if a not in right and matches(a, ok)]
    wrong = [a for a in answers if a not in right and a not in neutral]
    p = len(right) / (len(right) + len(wrong)) if right or wrong else None
    r = len(hit) / len(gold)
    f1 = 2 * p * r / (p + r) if p and r else 0.0
    return dict(precision=p, recall=r, f1=f1, right=right, neutral=neutral, wrong=wrong,
                missed=[g[0] for g in gold if g not in hit])


# ------------------------------------------------------------------ text side (BM25)
_TOK = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of in on at to and or is was were be been has have had who which what where when how by for "
            "with as from that this it its his her their since both house houses".split())


def tokens(text: str) -> list[str]:
    return [t for t in _TOK.findall(normalize_entity(text)) if t not in _STOP]


def chunks(dirs=TEXT_DIRS, size: int = 200, step: int = 150, web: bool = False) -> list[tuple[str, str]]:
    """Text chunks for BM25; web=True adds the fashion-media pages harvested for the brand list
    (data/kg/web_brands/*.json), so the text baseline reads the same sources as the KG's article triples."""
    docs = [(f.name, f.read_text(errors="ignore")) for d in dirs for f in sorted(d.glob("*.txt"))]
    if web:
        for f in sorted(Path("data/kg/web_brands").glob("*.json")):
            docs += [(p["url"], p["text"]) for p in json.loads(f.read_text()).get("pages", [])]
    out = []
    for name, text in docs:
        words = text.split()
        for i in range(0, max(len(words) - 50, 1), step):
            out.append((name, " ".join(words[i:i + size])))
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}
        self.k1, self.b = k1, b

    def top(self, query: str, k: int) -> list[int]:
        q = set(tokens(query))
        def s(i):
            c, L = self.tf[i], self.len[i]
            return sum(self.idf[t] * c[t] * (self.k1 + 1) / (c[t] + self.k1 * (1 - self.b + self.b * L / self.avg))
                       for t in q if t in c)
        return sorted(range(len(self.tf)), key=s, reverse=True)[:k]


def text_names(item: list[str]) -> list[str]:
    """Names to look for in text: the multi-word ones (a bare surname or city-free word would match anything)."""
    multi = [a for a in item if len(a.split()) > 1]
    return multi or item[:1]


def in_text(name: str, text_norm: str) -> bool:
    return re.search(rf"\b{re.escape(normalize_entity(name))}\b", text_norm) is not None


def score_text(text: str, q: dict) -> dict:
    t = normalize_entity(text)
    hit = [g for g in q["gold"] if any(in_text(n, t) for n in text_names(g))]
    return dict(recall=len(hit) / len(q["gold"]), missed=[g[0] for g in q["gold"] if g not in hit])


# ------------------------------------------------------------------ optional LLM reader
def kg_context(g, keys: list[str]) -> str:
    lines = []
    for k in keys:
        iri = node_iri(k)
        rows = run(g, PREFIX + f"""SELECT ?s ?p ?o WHERE {{
            {{ <{iri}> ?r ?x . BIND(<{iri}> AS ?y) }} UNION {{ ?y ?r <{iri}> . BIND(<{iri}> AS ?x) }}
            FILTER(STRSTARTS(STR(?r), STR(fg:)) && ?r != fg:key)
            ?y rdfs:label ?s . ?x rdfs:label ?o . BIND(STRAFTER(STR(?r), "#") AS ?p) }}""")
        lines += [f"{r['s']} {r['p']} {r['o']}" for r in rows]
    return "\n".join(dict.fromkeys(lines))[:6000]


def llm_answer(llm, question: str, context: str) -> str:
    from fg.llm.base import Message
    system = "Answer the fashion question using ONLY the context. List names only, comma-separated. If unknown, say unknown."
    return llm.chat([Message("system", system), Message("user", f"Context:\n{context}\n\nQuestion: {question}")],
                    max_tokens=120)


# ------------------------------------------------------------------ main
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttl", default="data/kg/fashion_kg.ttl")
    ap.add_argument("--tag", default="")
    ap.add_argument("-k", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--web", action="store_true", help="text baseline also reads the harvested brand articles")
    ap.add_argument("--questions", default=str(QFILE), help="question file (templates may point to questions.json)")
    a = ap.parse_args()

    spec = json.loads(Path(a.questions).read_text())
    if not isinstance(spec["templates"], dict):                 # held-out set reuses the main templates
        spec["templates"] = json.loads(QFILE.read_text())["templates"]
    g = load(Path(a.ttl))
    types, by_label = node_index(g)
    corpus = chunks(web=a.web)
    bm = BM25([c[1] for c in corpus])
    llm = None
    if a.llm:
        from fg.llm.factory import get_llm
        llm = get_llm()

    results = []
    for q in spec["questions"]:
        labels, linked = kg_answers(g, q, spec["templates"], types, by_label)
        answers = split_answers(labels, q["template"] in PERSON_TEMPLATES)
        res = dict(id=q["id"], kind=q["kind"], q=q["q"], linked=linked, kg_raw=labels, kg=score_kg(answers, q))
        top = bm.top(q["q"], max(a.k))
        res["rag"] = {f"recall@{k}": score_text(" ".join(corpus[i][1] for i in top[:k]), q)["recall"] for k in a.k}
        res["rag"]["missed@5"] = score_text(" ".join(corpus[i][1] for i in top[:5]), q)["missed"]
        res["rag"]["top_docs"] = list(dict.fromkeys(corpus[i][0] for i in top[:5]))
        if llm:
            keys = [k for v in linked.values() for k in v]
            res["llm_kg"] = llm_answer(llm, q["q"], kg_context(g, keys))
            res["llm_rag"] = llm_answer(llm, q["q"], "\n---\n".join(corpus[i][1] for i in top[:5]))
            res["llm_kg_recall"] = score_text(res["llm_kg"], q)["recall"]
            res["llm_rag_recall"] = score_text(res["llm_rag"], q)["recall"]
        results.append(res)

    def agg(rows):
        d = dict(n=len(rows),
                 kg_precision=mean([r["kg"]["precision"] for r in rows]),
                 kg_recall=mean([r["kg"]["recall"] for r in rows]),
                 kg_f1=mean([r["kg"]["f1"] for r in rows]),
                 kg_hit=mean([float(r["kg"]["recall"] > 0) for r in rows]),
                 kg_answered=mean([float(bool(r["kg_raw"])) for r in rows]))
        for k in a.k:
            d[f"rag_recall@{k}"] = mean([r["rag"][f"recall@{k}"] for r in rows])
            d[f"rag_hit@{k}"] = mean([float(r["rag"][f"recall@{k}"] > 0) for r in rows])
        if llm:
            d["llm_kg_recall"] = mean([r["llm_kg_recall"] for r in rows])
            d["llm_rag_recall"] = mean([r["llm_rag_recall"] for r in rows])
        return d

    kinds = list(dict.fromkeys(r["kind"] for r in results))
    summary = {"all": agg(results), **{k: agg([r for r in results if r["kind"] == k]) for k in kinds}}
    tag = f"_{a.tag}" if a.tag else ""
    out = Path(f"experiments/out/kg_qa_results{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(ttl=a.ttl, chunks=len(corpus), summary=summary, results=results), open(out, "w"), indent=1,
              ensure_ascii=False)

    f = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
    md = [f"# KG QA vs text retrieval ({a.ttl}, {len(corpus)} text chunks)", "",
          "| group | n | KG precision | KG recall | KG F1 | KG hit | " + " | ".join(f"text recall@{k}" for k in a.k) + " |",
          "|---|---|---|---|---|---|" + "---|" * len(a.k)]
    for name, d in summary.items():
        md.append(f"| {name} | {d['n']} | {f(d['kg_precision'])} | {f(d['kg_recall'])} | {f(d['kg_f1'])} | "
                  f"{f(d['kg_hit'])} | " + " | ".join(f(d[f'rag_recall@{k}']) for k in a.k) + " |")
    md += ["", "| id | question | KG P | KG R | KG wrong answers | KG missed | text R@5 |", "|---|---|---|---|---|---|---|"]
    for r in results:
        md.append(f"| {r['id']} | {r['q']} | {f(r['kg']['precision'])} | {f(r['kg']['recall'])} | "
                  f"{', '.join(r['kg']['wrong']) or '—'} | {', '.join(r['kg']['missed']) or '—'} | {f(r['rag']['recall@5'])} |")
    Path(out.with_suffix(".md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
