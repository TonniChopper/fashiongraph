"""Shop — real, buyable garments behind the stylist.

FashionDealRadar (a separate project) scrapes ~35 shops into one SQLite database and embeds every
product with Marqo-FashionSigLIP, the same frozen encoder FashionGraph uses. So the two projects
already share a vector space: this package opens that database **read-only** and lets the stylist
answer with garments that exist, in stock, with a price and a link.

* ``catalog``  — the live, read-only view of the radar database;
* ``heads``    — small linear maps (product tags; whole look → what to look for in each slot);
* ``looks``    — the runway archive as a wardrobe of references, with thumbnails;
* ``query``    — free text ("black wool coat under 300, like Prada") → filters;
* ``stylist``  — search, shop a look within a budget, a house's spirit, build around one piece;
* ``taste``    — likes and dislikes that re-rank results.
"""
