"""Occasions for the vote bot: concrete situations (setting, dress code, time, weather), English -> Russian.

Grouped so that an occasion pair can be asked under two *contrasting* situations (different groups):
the same two looks often swap order between, say, a board meeting and a techno club.
"""

OCCASIONS: dict[str, dict[str, str]] = {
    "work": {
        "a job interview at a bank": "собеседование в банке",
        "a job interview at a creative agency": "собеседование в креативном агентстве",
        "a first day at a tech startup": "первый день в IT-стартапе",
        "an important client presentation": "важная презентация для клиента",
        "a regular day in an open-plan office": "обычный день в опенспейсе",
        "a business-casual Friday": "бизнес-кэжуал пятница",
        "a networking event after work": "нетворкинг после работы",
        "a conference where you are a speaker": "конференция, где ты спикер",
        "a video call where only the top half is seen": "видеозвонок, где видно только верх",
    },
    "formal": {
        "a wedding as a guest, summer, outdoors": "свадьба в качестве гостя, лето, на природе",
        "a black-tie gala": "гала-вечер с дресс-кодом black tie",
        "a theatre or opera premiere": "премьера в театре или опере",
        "a graduation ceremony": "вручение дипломов",
        "a funeral": "похороны",
        "a christening or a religious service": "крестины или служба в церкви",
        "an award ceremony": "церемония награждения",
    },
    "social": {
        "a first date at a wine bar": "первое свидание в винном баре",
        "a dinner at a fine-dining restaurant": "ужин в дорогом ресторане",
        "meeting your partner's parents": "знакомство с родителями партнёра",
        "a birthday party at a friend's flat": "день рождения у друга дома",
        "a night at a techno club": "ночь в техно-клубе",
        "cocktails on a rooftop bar": "коктейли на крыше",
        "a gallery opening": "открытие выставки",
        "a house party": "домашняя вечеринка",
        "a brunch with friends": "бранч с друзьями",
        "a concert in a stadium": "концерт на стадионе",
    },
    "daytime": {
        "a weekend walk around the city": "прогулка по городу в выходные",
        "running errands on a Saturday": "дела по городу в субботу",
        "a lecture at university": "пара в университете",
        "a coffee meeting with a friend": "кофе с другом",
        "a flea market or vintage shopping": "блошиный рынок или винтажные магазины",
        "a picnic in the park": "пикник в парке",
        "a museum visit": "поход в музей",
    },
    "travel_outdoor": {
        "a long-haul flight": "долгий перелёт",
        "a city break in Paris": "поездка на выходные в Париж",
        "a beach holiday dinner": "ужин в отпуске на море",
        "a music festival in summer": "летний музыкальный фестиваль",
        "a ski resort après-ski": "апре-ски на горнолыжном курорте",
        "a countryside weekend": "выходные за городом",
    },
    "weather": {
        "a rainy autumn day in the city": "дождливый осенний день в городе",
        "a freezing winter day, −10 °C": "морозный зимний день, −10 °C",
        "a hot summer day, +32 °C": "жаркий летний день, +32 °C",
        "a windy spring evening": "ветреный весенний вечер",
    },
}

EN_RU: dict[str, str] = {en: ru for g in OCCASIONS.values() for en, ru in g.items()}
GROUP_OF: dict[str, str] = {en: g for g, items in OCCASIONS.items() for en in items}
# occasions used in the first version of the pairs file (kept so old votes still translate)
EN_RU.update({"a job interview": "собеседование", "a wedding (as a guest)": "свадьба (в качестве гостя)",
              "a night out": "вечер в городе", "a weekend in the city": "выходные в городе",
              "a regular day at the office": "обычный день в офисе", "a first date": "первое свидание",
              "a festival": "фестиваль"})


def contrasting_pair(rng) -> tuple[str, str]:
    """Two occasions from two different groups."""
    groups = list(OCCASIONS)
    g1, g2 = rng.choice(len(groups), 2, replace=False)
    a = list(OCCASIONS[groups[g1]]); b = list(OCCASIONS[groups[g2]])
    return a[int(rng.integers(len(a)))], b[int(rng.integers(len(b)))]
