"""Shared vocabulary of the shop layer: slots, kinds, colours (many languages, one table each)."""
from __future__ import annotations

import math
import re

#: Radar category -> part of an outfit. Categories that are not listed (underwear, socks, swimwear,
#: ties, watches…) can be searched for, but are never picked for an outfit.
SLOT_OF: dict[str, str] = {
    "jackets": "outer", "coats": "outer",
    "tshirts": "top", "shirts": "top", "hoodies": "top", "sweaters": "top",
    "pants": "bottom", "jeans": "bottom", "shorts": "bottom", "skirts": "bottom",
    "dresses": "dress",
    "sneakers": "shoes", "shoes": "shoes", "boots": "shoes",
    "bags": "bag", "hats": "hat",
}
#: Order in which an outfit is read, top layer first.
SLOTS: tuple[str, ...] = ("outer", "top", "bottom", "dress", "shoes", "bag", "hat")

COLOURS: dict[str, tuple[str, ...]] = {
    "black": ("black", "schwarz", "schwarze", "schwarzer", "schwarzes", "nero", "nera", "neri", "nere", "noir",
              "noire", "negro", "negra", "zwart", "onyx", "черн", "чёрн", "чорн"),
    "white": ("white", "weiss", "wei", "weiß", "weiße", "weißes", "bianco", "bianca", "bianchi", "bianche", "blanc",
              "blanche", "blanco", "blanca", "wit", "ecru", "cream", "ivory", "avorio", "crema", "бел", "біл", "молочн"),
    "grey": ("grey", "gray", "grau", "graue", "grigio", "grigia", "gris", "grijs", "anthracite", "charcoal",
             "сер", "сір"),
    "blue": ("blue", "blau", "blaue", "blu", "bleu", "azul", "blauw", "navy", "marine", "azzurro", "hellblau",
             "син", "голуб", "блакит"),
    "red": ("red", "rot", "rote", "rosso", "rossa", "rouge", "rojo", "roja", "rood", "burgundy", "bordeaux",
            "oxblood", "crimson", "красн", "бордов", "червон"),
    "green": ("green", "grün", "grun", "gruen", "verde", "vert", "groen", "olive", "khaki", "зелен", "зелён", "хаки", "олив"),
    "brown": ("brown", "braun", "braune", "marrone", "marron", "bruin", "camel", "tan", "chocolate", "cognac",
              "коричн", "шоколадн", "рыж"),
    "beige": ("beige", "sand", "taupe", "stone", "nude", "беж", "песочн"),
    "pink": ("pink", "rosa", "rose", "roze", "fuchsia", "розов", "рожев"),
    "yellow": ("yellow", "gelb", "giallo", "gialla", "jaune", "amarillo", "geel", "mustard", "желт", "жёлт", "жовт"),
    "orange": ("orange", "arancione", "naranja", "oranje", "оранж", "помаранч"),
    "purple": ("purple", "lila", "viola", "violet", "paars", "mauve", "фиолет", "сирен"),
}
_CYR = re.compile(r"[а-яёіїєґ]", re.I)
_COLOUR_WORD = {w: c for c, ws in COLOURS.items() for w in ws if not _CYR.search(w)}
_COLOUR_STEM = [(w, c) for c, ws in COLOURS.items() for w in ws if _CYR.search(w)]

#: Words people use -> radar category, and the English word the encoder understands. Order matters:
#: the first match wins ("dress shirt" must not be a dress, "t-shirt" must not be a shirt).
KIND_WORDS: tuple[tuple[str, str, str], ...] = (
    (r"t-?shirts?|tees?|tank tops?|футболк\w*|майк\w*|лонгслив\w*", "tshirts", "t-shirt"),
    (r"polos?|поло", "tshirts", "polo shirt"),
    (r"hoodies?|худи|толстовк\w*", "hoodies", "hoodie"),
    (r"sweat ?shirts?|свитшот\w*", "sweaters", "sweatshirt"),
    (r"cardigans?|кардиган\w*", "sweaters", "cardigan"),
    (r"sweaters?|jumpers?|knit(?:wear|s)?|pullovers?|turtlenecks?|roll ?necks?|свитер\w*|джемпер\w*|водолазк\w*",
     "sweaters", "sweater"),
    (r"(?:button[- ](?:up|down)|dress|poplin|oxford)? ?shirts?|blouses?|рубашк\w*|блуз\w*", "shirts", "shirt"),
    (r"trench(?: ?coats?)?|тренч\w*", "coats", "trench coat"),
    (r"(?:over|pea|top)?coats?|parkas?|пальто|парк[аиу]", "coats", "coat"),
    (r"blazers?|suit jackets?|пиджак\w*|жакет\w*", "jackets", "blazer"),
    (r"bombers?|бомбер\w*", "jackets", "bomber jacket"),
    (r"puffers?(?: jackets?)?|down jackets?|пуховик\w*", "jackets", "puffer jacket"),
    (r"jackets?|gilets?|vests?|waistcoats?|куртк\w*|ветровк\w*|жилет\w*", "jackets", "jacket"),
    (r"jeans|джинс\w*", "jeans", "jeans"),
    (r"shorts|шорт\w*", "shorts", "shorts"),
    (r"trousers?|pants|chinos?|slacks|joggers?|cargos?|брюк\w*|штан\w*", "pants", "trousers"),
    (r"skirts?|юбк\w*", "skirts", "skirt"),
    (r"dress(?:es)?|gowns?|плать\w*|сукн\w*", "dresses", "dress"),
    (r"sneakers?|trainers?|кроссовк\w*|кед\w*", "sneakers", "sneakers"),
    (r"boots?|chelseas?|booties?|ботин\w*|сапог\w*|челси", "boots", "boots"),
    (r"loafers?|лофер\w*", "shoes", "loafers"),
    (r"sandals?|mules?|slides?|босонож\w*|сандал\w*|мюли", "shoes", "sandals"),
    (r"heels?|pumps?|stilettos?|туфл\w*", "shoes", "heels"),
    (r"flats?|ballerinas?|derb(?:y|ies)|oxfords?|brogues?|shoes?|footwear|обув\w*", "shoes", "shoes"),
    (r"wallets?|card ?holders?|кошел\w*|кардхолдер\w*", "wallets", "wallet"),
    (r"backpacks?|рюкзак\w*", "bags", "backpack"),
    (r"totes?|shoppers?|шопер\w*", "bags", "tote bag"),
    (r"(?:hand)?bags?|clutch(?:es)?|purses?|crossbody|сумк\w*|клатч\w*", "bags", "bag"),
    (r"beanies?|шапк\w*|бини", "hats", "beanie"),
    (r"caps?|кепк\w*|бейсболк\w*", "hats", "cap"),
    (r"hats?|berets?|шляп\w*|панам\w*|берет\w*", "hats", "hat"),
    (r"belts?|ремень|ремн\w*|пояс\w*", "belts", "belt"),
    (r"scar(?:f|ves)|шарф\w*|плат(?:ок|ки)", "scarves", "scarf"),
    (r"(?:sun)?glasses|eyewear|очки|очков", "eyewear", "sunglasses"),
    (r"necklaces?|bracelets?|earrings?|rings?|jewell?ery|украшен\w*|кольц\w*|серьг\w*", "jewelry", "jewellery"),
    (r"gloves?|перчат\w*", "gloves", "gloves"),
)
_KIND_RX = [(re.compile(rf"(?<![\w-])(?:{rx})(?![\w-])", re.I), cat, en) for rx, cat, en in KIND_WORDS]


def colour_of(text: str, last: bool = False) -> str | None:
    """The basic colour named in *text* (any shop language). ``last`` prefers the final word: shop
    titles put the colour at the end ("Rose Bag — Black")."""
    hits = []
    for w in re.findall(r"[a-zà-ÿß]+|[а-яёіїєґ]+", text.lower()):
        c = _COLOUR_WORD.get(w) or next((c for s, c in _COLOUR_STEM if w.startswith(s) and len(w) > len(s)), None)
        if c:
            hits.append(c)
    return (hits[-1] if last else hits[0]) if hits else None


def kind_of(text: str) -> tuple[str, str] | None:
    """``(radar category, English word)`` for the garment named in *text*, or ``None``."""
    m = first_kind(text)
    return m[:2] if m else None


def first_kind(text: str) -> tuple[str, str, tuple[int, int]] | None:
    """Like :func:`kind_of`, with the matched span."""
    for rx, cat, en in _KIND_RX:
        m = rx.search(text)
        if m:
            return cat, en, m.span()
    return None


#: Reference points in OKLab hue (degrees) for clearly coloured swatches.
_HUES = ((8, "pink"), (30, "red"), (58, "orange"), (100, "yellow"), (145, "green"), (195, "green"), (245, "blue"),
         (275, "blue"), (310, "purple"), (345, "pink"), (368, "pink"))


def colour_name(hex_colour: str) -> str:
    """The basic colour a hex value belongs to ("#6b7a3a" → "green")."""
    v = [int(hex_colour.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    r, g, b = (x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in v)
    lms = ((.4122 * r + .5363 * g + .0515 * b), (.2119 * r + .6807 * g + .1074 * b), (.0883 * r + .2817 * g + .6300 * b))
    p, q, t = (x ** (1 / 3) for x in lms)
    light, a, bb = .2105 * p + .7936 * q - .0041 * t, 1.9780 * p - 2.4286 * q + .4506 * t, .0259 * p + .7828 * q - .8087 * t
    chroma, hue = math.hypot(a, bb), math.degrees(math.atan2(bb, a)) % 360
    if light < .27:
        return "black" if chroma < .06 else ("blue" if 200 < hue < 300 else "black")
    if chroma < .012 or (chroma < .028 and not (25 < hue < 112 and light > .74)):
        return "white" if light > .84 else "grey"
    if 25 < hue < 112 and (chroma < .095 or (chroma < .14 and light < .62)):       # muted warm tones
        if chroma < .02 and light > .9:
            return "white"
        return "beige" if light > .74 else ("green" if hue > 100 else "brown")
    if 25 < hue < 75 and light < .52:
        return "brown" if hue > 42 or chroma < .1 else "red"
    if 95 < hue < 125 and light < .75:
        return "green"                                        # olive
    if light > .72 and (hue < 40 or hue > 330):
        return "pink"
    return min(_HUES, key=lambda h: abs(h[0] - hue))[1]
