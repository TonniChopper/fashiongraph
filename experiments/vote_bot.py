"""
Telegram bot for collecting "which look is better" votes from friends (English or Russian, chosen
by each rater on /start or /lang; everything stored and exported in English).

Runs from the laptop (long polling: no server, no public address). Everyone with the bot's link can
vote. Pairs come from a pairs file in the format of experiments/runway_pairs.py (left/right image,
optional occasion, repeats with sides swapped), so a new image source only needs a new pairs file.

Answers: left / right / "can't choose" (tie) / "both are bad" (both_bad — two looks the rater rejects).

Each rater sees:
  * the same core of pairs first (default 40) — for agreement between people and a ceiling,
  * then the rest of the pairs in a personal random order, 20 at a time ("20 more?"); sources are mixed
    by weight (default 70% runway, 15% RichWear, 15% Fashionpedia, Fashion144k only at the very end; --mix).
    The order is shared between raters (shuffled within blocks of 20), pairs that others voted on fewer than
    3 times come first, and the second occasion of a pair follows the first, so pairs collect several votes
    and occasion effects can be measured. The unseen part of
    every queue is re-mixed at each start, so new pairs and a new mix apply to people who already began,
  * after every 3rd vote: "what decided it?" — silhouette, colour, combination of pieces, styling
    details, shoes/accessories, hair/makeup, fit for the occasion, overall vibe, or own words.

Privacy: Telegram ids are stored only as salted hashes; no names or usernames are saved.

    # .env: TELEGRAM_BOT_TOKEN=...   (from @BotFather)   BOT_ADMIN_ID=<your telegram id, optional>
    python experiments/vote_bot.py run                     # start the bot (Ctrl-C to stop)
    python experiments/vote_bot.py stats                   # votes per rater, factors
    python experiments/vote_bot.py export                  # -> experiments/out/runway_votes_bot.jsonl
    python experiments/vote_bot.py export --translate      # + English translation of Russian free-text answers
                                                           #   (fg.llm backend; original text kept)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import sqlite3
import time
from collections import Counter
from pathlib import Path

import requests
import urllib3.util.connection as _conn

if os.environ.get("BOT_IPV6") != "1":
    _conn.HAS_IPV6 = False          # IPv4 only (set BOT_IPV6=1 to allow IPv6)

PAIRS = "experiments/out/runway_pairs.jsonl"
DB = "experiments/out/vote_bot.sqlite"
EXPORT = "experiments/out/runway_votes_bot.jsonl"
CACHE = Path("data/processed/vote_bot_images_v2")
CORE, BATCH, ASK_EVERY = 40, 20, 3
MIX = {"vogue": 0.7, "richwear": 0.15, "fashionpedia": 0.15, "fashion144k": 0.0, "other": 1.0}
TARGET = 3          # votes wanted per pair: pairs that already have 1..TARGET-1 votes are shown first   # share of each source in the queue
FACTOR_KEYS = ["sil", "col", "comb", "det", "acc", "hair", "occ", "vibe", "txt", "skip"]
FACTOR_EN = {"sil": "silhouette / fit", "col": "colour", "comb": "combination of pieces",
             "det": "details and techniques (draping, belt, asymmetry…)", "acc": "shoes / accessories",
             "hair": "hair / makeup", "occ": "fits the occasion", "vibe": "overall impression",
             "txt": "✍️ write my own", "skip": "skip"}
FACTOR_RU = {"sil": "Силуэт / посадка", "col": "Цвет", "comb": "Сочетание вещей",
             "det": "Детали и приёмы (драпировка, ремень, асимметрия…)", "acc": "Обувь / аксессуары",
             "hair": "Причёска / макияж", "occ": "Подходит к поводу", "vibe": "Общее впечатление",
             "txt": "✍️ Написать своё", "skip": "Пропустить"}
import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from occasions import EN_RU as OCC_RU  # noqa: E402
T = {
    "en": dict(
        welcome=("Hi! This is a study of taste in fashion.\n\n"
                 "I'll show you two looks — pick the better one. Sometimes I'll ask what decided it. "
                 "There are no right answers, your taste is what matters. One round is 20 pairs, about 2 minutes.\n\n"
                 "Only your answers and an anonymous number are stored — no name, no username. "
                 "The data is used in a university research project (LUH). Change language: /lang"),
        q="Which look is better?", q_occ="Which look is better for: {occ}?",
        left="◀ Left", right="Right ▶", tie="Can't choose", both_bad="Both are bad",
        picked={"left": "◀ left", "right": "right ▶", "tie": "can't choose", "both_bad": "both are bad"},
        why="What decided it this time?", write="Write briefly what decided it 👇",
        round="Round done, you have {n} answers. 20 more?", more="20 more", stop="That's it for today",
        bye="Thanks! You can continue any time: /start", done="All pairs done — huge thanks! 🙌",
        hint="Press /start to continue.", factors=FACTOR_EN),
    "ru": dict(
        welcome=("Привет! Это исследование вкуса в моде.\n\n"
                 "Я покажу два образа — выбери тот, что лучше. Иногда спрошу, что решило. "
                 "Правильных ответов нет, важен твой вкус. Один раунд — 20 пар, около 2 минут.\n\n"
                 "Сохраняются только ответы и анонимный номер, без имени и username. "
                 "Данные используются в учебном исследовании (LUH). Сменить язык: /lang"),
        q="Какой образ лучше?", q_occ="Какой образ лучше для повода: {occ}?",
        left="◀ Левый", right="Правый ▶", tie="Не могу выбрать", both_bad="Оба плохие",
        picked={"left": "◀ левый", "right": "правый ▶", "tie": "не могу выбрать", "both_bad": "оба плохие"},
        why="Что решило в этот раз?", write="Напиши коротко, что решило 👇",
        round="Раунд готов, у тебя {n} ответов. Ещё 20?", more="Ещё 20", stop="На сегодня всё",
        bye="Спасибо! Продолжить можно в любой момент: /start", done="Все пары пройдены — огромное спасибо! 🙌",
        hint="Нажми /start, чтобы продолжить.", factors=FACTOR_RU),
}
LANG_PROMPT = "Choose your language / Выбери язык:"
LANG_KB = {"inline_keyboard": [[{"text": "English", "callback_data": "lang|en"},
                                {"text": "Русский", "callback_data": "lang|ru"}]]}


def token():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    t = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not t:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN in .env (create a bot with @BotFather).")
    return t


class Bot:
    def __init__(self, tok, pairs_path=PAIRS, db=DB, mix=None):
        self.tok = tok
        self.mix = mix or dict(MIX)
        self.http = requests.Session()
        self.api = f"https://api.telegram.org/bot{tok}/"
        self.files = f"https://api.telegram.org/file/bot{tok}/"
        self.pairs = [json.loads(l) for l in open(pairs_path)]
        self.by_id = {p["id"]: p for p in self.pairs}
        self.salt = hashlib.sha256(tok.encode()).hexdigest()[:16]
        self.admin = os.environ.get("BOT_ADMIN_ID")
        self.db = sqlite3.connect(db)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS raters (rater TEXT PRIMARY KEY, created TEXT, ord TEXT, pos INTEGER,
                                               batch_left INTEGER, pending TEXT, shown REAL, await_text TEXT);
            CREATE TABLE IF NOT EXISTS votes (rater TEXT, id TEXT, choice TEXT, ms INTEGER, ts TEXT,
                                              factor TEXT, factor_text TEXT, UNIQUE(rater, id));
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);""")
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(raters)")}
        if "lang" not in cols:
            self.db.execute("ALTER TABLE raters ADD COLUMN lang TEXT")
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(votes)")}
        if "lang" not in cols:
            self.db.execute("ALTER TABLE votes ADD COLUMN lang TEXT")
        self.db.commit()
        CACHE.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- telegram
    def call(self, method, files=None, **params):
        """One Bot API call with retries; never raises on network trouble, never prints the token."""
        read_timeout = 70 if method == "getUpdates" else 30
        for attempt in range(4):
            try:
                if files:
                    for f in files.values():
                        f.seek(0)
                r = self.http.post(self.api + method, data=params if files else None,
                                   json=None if files else params, files=files, timeout=(10, read_timeout))
                out = r.json()
                if not out.get("ok"):
                    print("telegram error:", method, out.get("description"))
                    if out.get("error_code") == 429:                    # rate limit
                        time.sleep(out.get("parameters", {}).get("retry_after", 3)); continue
                return out.get("result")
            except (requests.RequestException, ValueError) as exc:
                msg = str(exc).replace(self.tok, "<token>")
                print(f"network ({method}, try {attempt + 1}/4): {type(exc).__name__}: {msg[:160]}")
                time.sleep(2 * (attempt + 1))
        return None

    def rater_of(self, user_id):
        return hashlib.sha256(f"{self.salt}:{user_id}".encode()).hexdigest()[:12]

    # ---------------------------------------------------------------- state
    # ---------------------------------------------------------------- order
    def mixed(self, ids, seed):
        """Originals interleaved so each source appears in proportion to its weight in self.mix."""
        rng = random.Random(seed)
        by_src = {}
        for i in ids:
            by_src.setdefault(self.by_id[i].get("source", "other"), []).append(i)
        for v in by_src.values():
            rng.shuffle(v)
        out = []
        while by_src:
            srcs = list(by_src)
            w = [self.mix.get(s, self.mix.get("other", 1.0)) for s in srcs]
            s = rng.choices(srcs, weights=w)[0] if sum(w) > 0 else srcs[0]
            out.append(by_src[s].pop())
            if not by_src[s]:
                del by_src[s]
        return out

    def queue(self, rater, exclude=()):
        """Unseen originals for one rater. Everyone follows the same shared order (so pairs collect votes
        from several people), shuffled only within blocks of 20; pairs others voted on fewer than TARGET
        times come first; the second occasion of an occasion pair follows the first within ~8 pairs."""
        ex = set(exclude)
        n = Counter(r[0] for r in self.db.execute("SELECT id FROM votes"))
        shared = self.mixed([p["id"] for p in self.pairs if not p["repeat_of"] and p["id"] not in ex], "shared")
        hot = lambda i: 0 < n[i] < TARGET and self.mix.get(self.by_id[i].get("source", "other"), 1.0) > 0  # noqa: E731
        base = [i for i in shared if hot(i)] + [i for i in shared if not hot(i)]
        rng, out = random.Random(rater), []
        for b in range(0, len(base), 20):
            blk = base[b:b + 20]; rng.shuffle(blk); out += blk
        sib = {}
        for p in self.pairs:
            if p["kind"] == "occasion" and not p["repeat_of"]:
                sib.setdefault(frozenset((p["left"], p["right"])), []).append(p["id"])
        other = {a: b for ids in sib.values() if len(ids) == 2 for a, b in (ids, ids[::-1])}
        res, moved, inserts = [], set(), []
        for i in out:
            if i in moved:
                continue
            res.append(i)
            o = other.get(i)
            if o and o not in ex and o not in moved and o not in res:
                moved.add(o); inserts.append((i, o))
        pos = {i: k for k, i in enumerate(res)}
        for i, o in sorted(inserts, key=lambda t: -pos[t[0]]):      # from the back, so positions stay valid
            res.insert(min(len(res), pos[i] + 8), o)
        return res

    def with_repeats(self, order, exclude=()):
        for rep in (p for p in self.pairs if p["repeat_of"] and p["id"] not in exclude):   # ~20 votes after original
            if rep["repeat_of"] in order:
                order.insert(min(len(order), order.index(rep["repeat_of"]) + 20), rep["id"])
        return order

    def core_ids(self):
        """The same first pairs for everyone. Drawn once and stored, so adding pairs later does not change it."""
        r = self.db.execute("SELECT value FROM meta WHERE key='core'").fetchone()
        core = [i for i in json.loads(r[0]) if i in self.by_id] if r else []
        if len(core) < CORE:
            originals = [p["id"] for p in self.pairs if not p["repeat_of"]]
            core = self.mixed(originals, "core")[:CORE]
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('core', ?)", (json.dumps(core),))
            self.db.commit()
        return core

    def reorder_all(self):
        """Re-mix the not-yet-seen part of every rater's queue (new pairs, new mix); seen part untouched."""
        for rater, ord_json, pos, pending in self.db.execute("SELECT rater, ord, pos, pending FROM raters").fetchall():
            seen = json.loads(ord_json)[:pos]
            if pending and pending in self.by_id:
                seen.append(pending)                              # keep the photo already on their screen next
            seen_set = set(seen)
            core = [i for i in self.core_ids() if i not in seen_set]
            tail = core + self.queue(rater, seen_set | set(core))
            order = self.with_repeats(seen + tail, exclude=seen_set)
            self.db.execute("UPDATE raters SET ord=? WHERE rater=?", (json.dumps(order), rater))
        self.db.commit()

    # ---------------------------------------------------------------- state
    def state(self, rater):
        r = self.db.execute("SELECT ord, pos, batch_left, pending, shown, await_text, lang FROM raters WHERE rater=?",
                            (rater,)).fetchone()
        if r is None:
            core = self.core_ids()
            order = self.with_repeats(core + self.queue(rater, set(core)))
            self.db.execute("INSERT INTO raters (rater, created, ord, pos, batch_left, pending, shown, await_text, lang) "
                            "VALUES (?,?,?,?,?,?,?,?,?)",
                            (rater, time.strftime("%Y-%m-%dT%H:%M:%S"), json.dumps(order), 0, BATCH, None, None, None, None))
            self.db.commit()
            return self.state(rater)
        return dict(order=json.loads(r[0]), pos=r[1], batch_left=r[2], pending=r[3], shown=r[4], await_text=r[5],
                    lang=r[6])

    def t(self, rater):
        return T.get(self.state(rater)["lang"] or "en", T["en"])

    def save_state(self, rater, **kw):
        sets = ", ".join(f"{k}=?" for k in kw)
        self.db.execute(f"UPDATE raters SET {sets} WHERE rater=?", (*kw.values(), rater))
        self.db.commit()

    # ---------------------------------------------------------------- images
    def composite(self, p):
        path = CACHE / f"{p['id']}.jpg"
        if not path.exists():
            from PIL import Image, ImageDraw
            h = 640; w = h * 2 // 3
            canvas = Image.new("RGB", (2 * w + 16, h + 40), (255, 255, 255))
            for k, side in enumerate(("left", "right")):
                im = Image.open(p[side]).convert("RGB"); im.thumbnail((w, h))
                canvas.paste(im, (k * (w + 16) + (w - im.width) // 2, 40 + (h - im.height) // 2))
                ImageDraw.Draw(canvas).text((k * (w + 16) + w // 2 - 20, 12), "LEFT" if k == 0 else "RIGHT",
                                            fill=(0, 0, 0))
            canvas.save(path, quality=88)
        return path

    # ---------------------------------------------------------------- flow
    def send_next(self, chat, rater):
        st = self.state(rater)
        tx = T.get(st["lang"] or "en", T["en"])
        done = {r[0] for r in self.db.execute("SELECT id FROM votes WHERE rater=?", (rater,))}
        while st["pos"] < len(st["order"]) and st["order"][st["pos"]] in done:
            st["pos"] += 1
        if st["pos"] >= len(st["order"]):
            self.save_state(rater, pos=st["pos"], pending=None)
            self.call("sendMessage", chat_id=chat, text=tx["done"])
            return
        if st["batch_left"] <= 0:
            self.save_state(rater, pos=st["pos"], pending=None)
            n = len(done)
            self.call("sendMessage", chat_id=chat, text=tx["round"].format(n=n),
                      reply_markup={"inline_keyboard": [[{"text": tx["more"], "callback_data": "more"},
                                                         {"text": tx["stop"], "callback_data": "stop"}]]})
            return
        p = self.by_id[st["order"][st["pos"]]]
        occ = p.get("occasion")
        if occ and st["lang"] == "ru":
            occ = OCC_RU.get(occ, occ)
        q = tx["q_occ"].format(occ=occ) if occ else tx["q"]
        kb = {"inline_keyboard": [[{"text": tx["left"], "callback_data": f"v|{p['id']}|left"},
                                   {"text": tx["right"], "callback_data": f"v|{p['id']}|right"}],
                                  [{"text": tx["tie"], "callback_data": f"v|{p['id']}|tie"},
                                   {"text": tx["both_bad"], "callback_data": f"v|{p['id']}|both_bad"}]]}
        with open(self.composite(p), "rb") as f:
            self.call("sendPhoto", files={"photo": f}, chat_id=chat, caption=f"{len(done) + 1}. {q}",
                      reply_markup=json.dumps(kb))
        self.save_state(rater, pos=st["pos"], pending=p["id"], shown=time.time())

    def on_vote(self, chat, rater, msg, pid, choice):
        st = self.state(rater)
        if choice not in ("left", "right", "tie", "both_bad"):
            return
        if st["pending"] != pid:
            return                                            # double tap / old message
        ms = int((time.time() - (st["shown"] or time.time())) * 1000)
        tx = T.get(st["lang"] or "en", T["en"])
        self.db.execute("INSERT OR IGNORE INTO votes (rater, id, choice, ms, ts, factor, factor_text, lang) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (rater, pid, choice, ms, time.strftime("%Y-%m-%dT%H:%M:%S"), None, None, st["lang"] or "en"))
        self.db.commit()
        label = tx["picked"][choice]
        self.call("editMessageReplyMarkup", chat_id=chat, message_id=msg, reply_markup={"inline_keyboard": [
            [{"text": f"✓ {label}", "callback_data": "noop"}]]})
        n = self.db.execute("SELECT COUNT(*) FROM votes WHERE rater=?", (rater,)).fetchone()[0]
        self.save_state(rater, pos=st["pos"] + 1, batch_left=st["batch_left"] - 1, pending=None)
        if choice in ("left", "right") and n % ASK_EVERY == 0:
            rows = [[{"text": tx["factors"][k], "callback_data": f"f|{pid}|{k}"}] for k in FACTOR_KEYS]
            self.call("sendMessage", chat_id=chat, text=tx["why"], reply_markup={"inline_keyboard": rows})
        else:
            self.send_next(chat, rater)

    def on_factor(self, chat, rater, msg, pid, key):
        self.call("editMessageReplyMarkup", chat_id=chat, message_id=msg, reply_markup={"inline_keyboard": []})
        if key == "txt":
            self.save_state(rater, await_text=pid)
            self.call("sendMessage", chat_id=chat, text=self.t(rater)["write"])
            return
        if key != "skip":
            self.db.execute("UPDATE votes SET factor=? WHERE rater=? AND id=?", (key, rater, pid))
            self.db.commit()
        self.send_next(chat, rater)

    def handle(self, upd):
        if "callback_query" in upd:
            cq = upd["callback_query"]
            self.call("answerCallbackQuery", callback_query_id=cq["id"])
            chat, msg, rater = cq["message"]["chat"]["id"], cq["message"]["message_id"], self.rater_of(cq["from"]["id"])
            parts = cq.get("data", "").split("|")
            if parts[0] == "v" and len(parts) == 3:
                self.on_vote(chat, rater, msg, parts[1], parts[2])
            elif parts[0] == "f" and len(parts) == 3:
                self.on_factor(chat, rater, msg, parts[1], parts[2])
            elif parts[0] == "lang" and len(parts) == 2 and parts[1] in T:
                self.call("editMessageReplyMarkup", chat_id=chat, message_id=msg, reply_markup={"inline_keyboard": []})
                st = self.state(rater)
                self.save_state(rater, lang=parts[1])
                if st["lang"] is None:                        # first choice: welcome + first pair
                    self.call("sendMessage", chat_id=chat, text=T[parts[1]]["welcome"])
                    self.save_state(rater, batch_left=BATCH, pending=None)
                self.send_next(chat, rater)
            elif parts[0] == "more":
                self.save_state(rater, batch_left=BATCH)
                self.send_next(chat, rater)
            elif parts[0] == "stop":
                self.call("sendMessage", chat_id=chat, text=self.t(rater)["bye"])
            return
        m = upd.get("message")
        if not m or "from" not in m:
            return
        chat, rater, text = m["chat"]["id"], self.rater_of(m["from"]["id"]), (m.get("text") or "").strip()
        st = self.state(rater)
        if st["await_text"] and text and not text.startswith("/"):
            self.db.execute("UPDATE votes SET factor='txt', factor_text=? WHERE rater=? AND id=?",
                            (text[:500], rater, st["await_text"]))
            self.db.commit()
            self.save_state(rater, await_text=None)
            self.send_next(chat, rater)
        elif text.startswith("/lang") or (text.startswith("/start") and st["lang"] is None):
            self.save_state(rater, pending=None)
            self.call("sendMessage", chat_id=chat, text=LANG_PROMPT, reply_markup=LANG_KB)
        elif text.startswith("/start"):
            self.call("sendMessage", chat_id=chat, text=T[st["lang"]]["welcome"])
            self.save_state(rater, batch_left=BATCH, pending=None)
            self.send_next(chat, rater)
        elif text.startswith("/stats") and self.admin and str(m["from"]["id"]) == self.admin:
            self.call("sendMessage", chat_id=chat, text=stats_text(self.db))
        else:
            self.call("sendMessage", chat_id=chat, text=self.t(rater)["hint"])

    def run(self):
        me = self.call("getMe")
        if not me:
            raise SystemExit("cannot reach api.telegram.org — check the internet connection / VPN")
        print(f"bot @{me['username']} is running — share https://t.me/{me['username']}  (Ctrl-C to stop)")
        offset = None
        while True:
            try:
                ups = self.call("getUpdates", timeout=50, **({"offset": offset} if offset else {})) or []
                for u in ups:
                    offset = u["update_id"] + 1
                    try:
                        self.handle(u)
                    except Exception as exc:  # noqa: BLE001
                        print("error handling update:", repr(exc).replace(self.tok, "<token>")[:300])
            except requests.RequestException as exc:
                print("network:", str(exc).replace(self.tok, "<token>")[:160]); time.sleep(5)


def stats_text(db):
    raters = db.execute("SELECT rater, COUNT(*) FROM votes GROUP BY rater ORDER BY 2 DESC").fetchall()
    total = sum(n for _, n in raters)
    fac = Counter(r[0] for r in db.execute("SELECT factor FROM votes WHERE factor IS NOT NULL"))
    names = FACTOR_EN
    lines = [f"{len(raters)} raters, {total} votes"] + [f"  {r}: {n}" for r, n in raters[:30]]
    lines += ["factors:"] + [f"  {names.get(k, k)}: {n}" for k, n in fac.most_common()]
    return "\n".join(lines)


def translate_texts(texts):
    """Russian free-text answers -> English with the project's LLM backend (one call per text)."""
    from fg.llm import get_llm
    from fg.llm.base import Message
    llm, out = get_llm(), {}
    for t in texts:
        out[t] = llm.chat([Message("system", "Translate the user's text from Russian to English. It is a short "
                                             "reason why someone preferred one outfit to another. Output only the "
                                             "translation."), Message("user", t)], temperature=0).strip()
    return out


def export(db_path=DB, out=EXPORT, pairs_path=None, translate=False):
    """Votes in English: factor codes + English labels, occasion in English, optional pair metadata."""
    db = sqlite3.connect(db_path)
    cols = {r[1] for r in db.execute("PRAGMA table_info(votes)")}
    lang = "lang" if "lang" in cols else "NULL"
    rows = db.execute(f"SELECT rater, id, choice, ms, ts, factor, factor_text, {lang} FROM votes").fetchall()
    pairs = {}
    if pairs_path and os.path.exists(pairs_path):
        pairs = {p["id"]: p for p in map(json.loads, open(pairs_path))}
    tr = {}
    if translate:
        ru = sorted({ft for *_, fa, ft, lg in rows if ft and lg == "ru"})
        if ru:
            try:
                tr = translate_texts(ru)
            except Exception as exc:  # noqa: BLE001
                print("translation unavailable:", exc)
    with open(out, "w") as f:
        for r, i, c, ms, ts, fa, ft, lg in rows:
            p = pairs.get(i, {})
            rec = dict(rater=f"tg-{r}", id=i, choice=c, ms=ms, ts=ts, lang=lg or "ru",
                       factor=fa, factor_label=FACTOR_EN.get(fa) if fa and fa != "txt" else None,
                       factor_text=ft, factor_text_en=(tr.get(ft, ft if lg != "ru" else None) if ft else None))
            if p:
                rec.update(source=p.get("source"), kind=p.get("kind"), occasion=p.get("occasion"),
                           repeat_of=p.get("repeat_of"), left=p.get("left"), right=p.get("right"), crowd=p.get("crowd"),
                           runway=p.get("runway"), gender=p.get("gender"))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} votes -> {out}" + (f" ({len(tr)} texts translated)" if tr else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "stats", "export"])
    ap.add_argument("--pairs", default=PAIRS)
    ap.add_argument("--db", default=DB)
    ap.add_argument("--mix", default=None, help='source weights, e.g. "vogue=0.7,fashionpedia=0.15,fashion144k=0.15"')
    ap.add_argument("--out", default=EXPORT)
    ap.add_argument("--translate", action="store_true", help="export: translate Russian free text to English")
    a = ap.parse_args()
    if a.cmd == "run":
        mix = dict(MIX)
        if a.mix:
            mix.update({k: float(v) for k, v in (x.split("=") for x in a.mix.split(","))})
        bot = Bot(token(), a.pairs, a.db, mix)
        bot.reorder_all()
        print("queue mix:", {k: v for k, v in mix.items() if k != "other"})
        bot.run()
    elif a.cmd == "stats":
        print(stats_text(sqlite3.connect(a.db)))
    else:
        export(a.db, a.out, a.pairs, a.translate)


if __name__ == "__main__":
    main()
