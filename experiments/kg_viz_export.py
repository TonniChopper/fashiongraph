"""
Export the stored KG for the interactive viewer: nodes with a precomputed layout, edges, and summary numbers.

    python experiments/kg_viz_export.py          # -> data/processed/kg_viz/{nodes,edges}.json, meta.json
                                                 #    (+ experiments/paper/fig_ontology.svg refreshed)

Layouts: community map (Louvain communities placed by a spring layout, each laid out inside its disk), seeded —
one for every node (x, y), one without the runway collection nodes (x2, y2). Colour communities: Louvain, seeded.
nodes.json / edges.json are JSON arrays with one record per line.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, ".")
from fg.kg import ontology as O  # noqa: E402

OUT = Path("data/processed/kg_viz")
DB = "data/kg/fashion_kg.sqlite"


def source_group(src: str) -> str:
    s = (src or "").lower()
    if s.startswith(("vision:", "visual:", "vlm")):
        return "photos"
    if s.startswith("web:"):
        return "articles"
    if s.startswith(("wikidata", "dbpedia", "curated", "list:")):
        return "linked data"
    if s.startswith("rule:"):
        return "rules"
    if s in {"fashionpedia", "polyvore", "richwear", "visuelle2", "fashion_product_images", "fabric_ontology"}:
        return "datasets"
    return "texts"


def layout(G: nx.Graph, keep) -> dict:
    """Community map: Louvain communities of the kept nodes placed by a spring layout of the community graph
    (disks of radius ~ sqrt(size), pushed apart until they barely overlap), then each community laid out
    inside its disk. Clusters stay readable instead of collapsing into one hairball."""
    S = G.subgraph([n for n in G if keep(n)])
    comm = sorted(nx.community.louvain_communities(S, weight="weight", seed=1), key=len, reverse=True)
    of = {n: i for i, c in enumerate(comm) for n in c}
    Q = nx.Graph()
    Q.add_nodes_from(range(len(comm)))
    for a, b, d in S.edges(data=True):
        ca, cb = of[a], of[b]
        if ca != cb:
            Q.add_edge(ca, cb, weight=Q[ca][cb]["weight"] + d["weight"] if Q.has_edge(ca, cb) else d["weight"])
    size = np.array([len(c) for c in comm], float)
    rad = 0.035 * np.sqrt(size)
    cpos = nx.spring_layout(Q, weight="weight", seed=1, iterations=300, k=1.2 / np.sqrt(len(comm)))
    C = np.array([cpos[i] for i in range(len(comm))])
    for _ in range(400):                                   # resolve overlaps between community disks
        moved = False
        for a in range(len(comm)):
            d = C - C[a]; dist = np.linalg.norm(d, axis=1) + 1e-9
            need = rad + rad[a] + 0.01 - dist; need[a] = 0
            hit = need > 0
            if hit.any():
                moved = True
                C[hit] += (d[hit] / dist[hit, None]) * need[hit, None] * 0.5
                C[a] -= ((d[hit] / dist[hit, None]) * need[hit, None] * 0.5).sum(0) * 0.5
        C = C * 0.995 + C.mean(0) * 0.005 if moved else C
        if not moved:
            break
    pos = {}
    for i, c in enumerate(comm):
        if len(c) == 1:
            pos[next(iter(c))] = C[i]; continue
        sub = S.subgraph(c)
        lp = nx.spring_layout(sub, weight="weight", seed=1, iterations=80 if len(c) < 800 else 40)
        L = np.array([lp[n] for n in c]); L -= L.mean(0)
        L /= np.percentile(np.linalg.norm(L, axis=1), 97) + 1e-9
        for n, xy in zip(c, L):
            pos[n] = C[i] + xy * rad[i]
    P = np.array(list(pos.values())); cen = P.mean(0); r = np.percentile(np.linalg.norm(P - cen, axis=1), 99.5)
    return {n: (p - cen) / r for n, p in pos.items()}


def _owl_report() -> dict:
    """Counts from the last OWL 2 RL run (python -m fg.kg.owl reason), if there is one."""
    f = Path("experiments/out/kg_owl_report.json")
    if not f.exists():
        return {}
    r = json.loads(f.read_text())
    return {k: r[k] for k in ("input_triples", "inferred", "by_property", "disjointness_violations", "seconds") if k in r}


def write_lines(path: Path, rows: list) -> None:
    with open(path, "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n]\n")


def main() -> None:
    t0 = time.time()
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = con.execute("SELECT subject_key, subject, subject_type, relation, object_key, object, object_type, source "
                       "FROM triples").fetchall()
    extra = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
             for t in ("concept_trend", "house_signature", "technique_trend", "tenures", "predicted")
             if con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (t,)).fetchone()}
    con.close()
    names, types = defaultdict(Counter), {}
    for sk, s, st, _, ok, o, ot, _ in rows:
        names[sk][s] += 1; names[ok][o] += 1
        types[sk] = st; types[ok] = ot
    keys = sorted(types)
    idx = {k: i for i, k in enumerate(keys)}
    rels = sorted({r[3] for r in rows})
    groups = ["texts", "articles", "linked data", "datasets", "photos", "rules"]
    edges, seen = [], set()
    G = nx.Graph()
    G.add_nodes_from(range(len(keys)))
    for sk, _, _, rel, ok, _, _, src in rows:
        a, b = idx[sk], idx[ok]
        edges.append([a, b, rels.index(rel), groups.index(source_group(src))])
        if G.has_edge(a, b):
            G[a][b]["weight"] += 1
        else:
            G.add_edge(a, b, weight=1)
    deg = Counter()
    for a, b, *_ in edges:
        deg[a] += 1; deg[b] += 1
    print(f"{len(keys)} nodes, {len(edges)} edges, {G.number_of_edges()} node pairs ({time.time() - t0:.0f}s)", flush=True)

    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    comm = nx.community.louvain_communities(G, weight="weight", seed=1, resolution=1.0)
    comm = sorted(comm, key=len, reverse=True)
    comm_of = {n: i for i, c in enumerate(comm) for n in c}
    print(f"{len(comps)} components, largest {len(comps[0])}; {len(comm)} communities ({time.time() - t0:.0f}s)", flush=True)

    pos_all = layout(G, lambda n: True)
    pos_core = layout(G, lambda n: types[keys[n]] != "collection")
    print(f"layouts done ({time.time() - t0:.0f}s)", flush=True)

    nodes = []
    for i, k in enumerate(keys):
        n = dict(k=k, l=names[k].most_common(1)[0][0], t=types[k], d=deg[i], c=comm_of[i],
                 x=round(float(pos_all[i][0]), 4), y=round(float(pos_all[i][1]), 4))
        if i in pos_core:
            n["x2"], n["y2"] = round(float(pos_core[i][0]), 4), round(float(pos_core[i][1]), 4)
        nodes.append(n)
    OUT.mkdir(parents=True, exist_ok=True)
    write_lines(OUT / "nodes.json", nodes)
    write_lines(OUT / "edges.json", edges)

    rel_pairs = Counter((types[sk], r, types[ok]) for sk, _, _, r, ok, _, _, _ in rows)
    dv = np.array([deg[i] for i in range(len(keys))])
    bins = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 10 ** 6]
    hist = [int(((dv >= lo) & (dv < hi)).sum()) for lo, hi in zip(bins[:-1], bins[1:])]
    top_comm = []
    for i, cset in enumerate(comm[:12]):
        tc = Counter(types[keys[n]] for n in cset)
        hubs = sorted(cset, key=lambda n: -deg[n])[:6]
        top_comm.append(dict(i=i, size=len(cset), types=dict(tc.most_common(4)), hubs=[nodes[n]["l"] for n in hubs]))
    meta = dict(
        built=time.strftime("%Y-%m-%d"),
        triples=len(rows), nodes=len(keys), node_pairs=G.number_of_edges(),
        mean_degree=round(2 * len(edges) / len(keys), 2),
        density=round(2 * G.number_of_edges() / (len(keys) * (len(keys) - 1)), 5),
        components=len(comps), largest_component=len(comps[0]),
        communities=len(comm), modularity=round(nx.community.modularity(G, comm, weight="weight"), 3),
        types={t: dict(desc=O.TYPES[t], n=sum(1 for k in keys if types[k] == t)) for t in O.TYPES},
        relations=rels, rel_counts=dict(Counter(r[3] for r in rows).most_common()),
        rel_pairs=[[s, r, o, n] for (s, r, o), n in rel_pairs.most_common()],
        groups=groups, group_counts=dict(Counter(source_group(r[7]) for r in rows)),
        sources=dict(Counter(r[7] for r in rows).most_common(15)),
        degree_bins=bins[:-1], degree_hist=hist,
        top_nodes=[dict(l=nodes[i]["l"], t=nodes[i]["t"], d=int(dv[i])) for i in np.argsort(-dv)[:15]],
        communities_top=top_comm, tables=extra,
        tiers=dict(Counter(o for _, _, _, r, _, o, _, _ in rows if r == "has_tier")),
        owl=_owl_report(),
    )
    json.dump(meta, open(OUT / "meta.json", "w"), ensure_ascii=False, indent=1)
    try:
        O.diagram(DB)
    except FileNotFoundError:     # Graphviz missing (macOS: brew install graphviz); the viewer data is written
        print("ontology figure skipped: the `dot` command (Graphviz) is not installed")
    print(f"wrote {OUT}/nodes.json, edges.json, meta.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
