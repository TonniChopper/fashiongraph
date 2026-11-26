"""The KG ontology: 13 types, typed relations, vague relations resolved, junk dropped."""
from fg.kg import ontology as O
from fg.kg.schema import ENTITY_TYPES, Triple
from fg.kg.store import KnowledgeGraph


def test_twelve_types_and_every_relation_is_typed():
    assert len(O.TYPES) == 13 and ENTITY_TYPES == frozenset(O.TYPES)
    for rel, pairs in O.RELATIONS.items():
        assert pairs and all(s in O.TYPES and o in O.TYPES for s, o in pairs), rel
    assert O.VAGUE not in O.RELATIONS


def test_raw_types_are_mapped_or_dropped():
    assert O.map_type("sub-brand") == O.map_type("sub_brand") == "brand"
    assert O.map_type("Fabric") == "material" and O.map_type("trend") == "aesthetic"
    assert O.map_type("texture") == "property" and O.map_type("country") == "place"
    assert O.map_type("helicopter_model") is None and O.map_type("airline") is None
    assert O.map_type("person") is None and O.map_type("person", "creative_director", "o") == "designer"


def test_vague_relation_is_resolved_by_types():
    r = lambda s, o: O.conform("a", s, "associated_with", "b", o)  # noqa: E731
    assert r("collection", "garment")[1] == "features"
    assert r("collection", "colour")[1] == "has_colour"
    assert r("collection", "texture")[1:3] == ("has_texture", "property")
    assert r("brand", "aesthetic")[1] == "known_for"
    assert r("garment", "era")[1] == "from_era"
    assert r("garment", "technique")[1] == "uses_technique"
    assert r("brand", "airline") is None


def test_reversed_and_junk_triples():
    c = O.conform("alessandro michele", "designer", "creative_director", "gucci", "brand")
    assert c == ("brand", "creative_director", "designer", True)
    assert O.conform("bottega veneta", "brand", "founded_by", "not specified in text", "designer") is None


def test_store_conforms_on_insert(tmp_path):
    kg = KnowledgeGraph(tmp_path / "kg.sqlite")
    kg.add_triples([
        Triple("Prada", "based_in", "Milan", "brand", "city"),
        Triple("Gucci", "associated_with", "maximalism", "brand", "trend"),
        Triple("Alessandro Michele", "creative_director", "Gucci", "designer", "brand"),
        Triple("Gucci", "collaborated_with", "Some Airline", "brand", "airline"),
    ])
    rows = set(tuple(r) for r in kg.conn.execute("SELECT subject_key, subject_type, relation, object_key, object_type FROM triples"))
    assert ("prada", "brand", "based_in", "milan", "place") in rows
    assert ("gucci", "brand", "known_for", "maximalism", "aesthetic") in rows
    assert ("gucci", "brand", "creative_director", "alessandro michele", "designer") in rows
    assert len(rows) == 3


def test_clean_keeps_person_nodes():
    """A node already stored as `person` (executives) keeps its type when the KG is conformed again."""
    rows = [("gucci", "brand", "executive", "domenico de sole", "person")]
    assert O.node_types(rows)["domenico de sole"] == "person"
