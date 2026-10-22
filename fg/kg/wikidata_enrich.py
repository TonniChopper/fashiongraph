"""Back-compat shim.

The old class-discovery query (``?x wdt:P31 wd:Q3661311``) matched almost nothing
— the major houses are typed business/enterprise, not "fashion house" — so this
module now delegates to :mod:`fg.kg.enrich`, which resolves the brand *names*
already in the KG against DBpedia (default) or Wikidata.

    python -m fg.kg.enrich --only-existing            # preferred entry point
    python -m fg.kg.wikidata_enrich --only-existing   # still works, same behaviour
"""
from __future__ import annotations

from fg.kg.enrich import main

if __name__ == "__main__":
    main()
