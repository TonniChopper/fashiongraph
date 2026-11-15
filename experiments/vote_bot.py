"""
Telegram bot for collecting "which look is better" votes from friends.

Runs from the laptop (long polling: no server, no public address). Everyone with the bot's link can
vote. Pairs come from a pairs file in the format of experiments/runway_pairs.py (left/right image,
optional occasion, repeats with sides swapped), so a new image source only needs a new pairs file.

Each rater sees:
  * the same core of pairs first (default 40) — for agreement between people and a ceiling,
  * then the rest of the pairs in a personal random order, 20 at a time ("ещё 20?"),
  * after every 3rd vote: "what decided it?" — silhouette, colour, combination of pieces, styling
    details, shoes/accessories, hair/makeup, fit for the occasion, overall vibe, or own words.

Privacy: Telegram ids are stored only as salted hashes; no names or usernames are saved.

    # .env: TELEGRAM_BOT_TOKEN=...   (from @BotFather)   BOT_ADMIN_ID=<your telegram id, optional>
    python experiments/vote_bot.py run                     # start the bot (Ctrl-C to stop)
    python experiments/vote_bot.py stats                   # votes per rater, factors
    python experiments/vote_bot.py export                  # -> experiments/out/runway_votes_bot.jsonl
                                                           #    (read by experiments/runway_eval.py)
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

PAIRS = "experiments/out/runway_pairs.jsonl"
DB = "experiments/out/vote_bot.sqlite"
EXPORT = "experiments/out/runway_votes_bot.jsonl"
CACHE = Path("data/processed/vote_bot_images")
CORE, BATCH, ASK_EVERY = 40, 20, 3
FACTORS = [("sil", "Силуэт / посадка"), ("col", "Цвет"), ("comb", "Сочетание вещей"),
           ("det", "Детали и приёмы (драпировка, ремень, асимметрия…)"), ("acc", "Обувь / аксессуары"),
           ("hair", "Причёска / макияж"), ("occ", "Подходит к поводу"), ("vibe", "Общее впечатление"),
           ("txt", "✍️ Написать своё"), ("skip", "Пропустить")]
OCC_RU = {"a job interview": "собеседование", "a wedding (as a guest)": "свадьба (в качестве гостя)",
          "a night out": "вечер в городе", "a weekend in the city": "выходные в городе",
          "a gallery opening": "открытие выставки", "a regular day at the office": "обычный день в офисе"}
WELCOME = ("Привет! Это исследование вкуса в моде.\n\n"
           "Я покажу два образа — выбери тот, что лучше. Иногда спрошу, что решило. "
           "Правильных ответов нет, важен твой вкус. Один раунд — 20 пар, около 2 минут.\n\n"
           "Сохраняются только ответы и анонимный номер, без имени и username. "
           "Данные используются в учебном исследовании (LUH).")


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
    def __init__(self, tok, pairs_path=PAIRS, db=DB):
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
                                              factor TEXT, factor_text TEXT, UNIQUE(rater, id));""")
        CACHE.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- telegram
    def call(self, method, files=None, **params):
        r = requests.post(self.api + method, data=params if files else None, json=None if files else params,
                          files=files, timeout=60)
        out = r.json()
        if not out.get("ok"):
            print("telegram error:", method, out.get("description"))
        return out.get("result")

    def rater_of(self, user_id):
        return hashlib.sha256(f"{self.salt}:{user_id}".encode()).hexdigest()[:12]

    # ---------------------------------------------------------------- state
    def state(self, rater):
        r = self.db.execute("SELECT ord, pos, batch_left, pending, shown, await_text FROM raters WHERE rater=?",
                            (rater,)).fetchone()
        if r is None:
            ids = [p["id"] for p in self.pairs]
            core = [i for i in ids if not self.by_id[i]["repeat_of"]][:CORE]
            rest = [i for i in ids if i not in core]
            originals = [i for i in rest if not self.by_id[i]["repeat_of"]]
            random.Random(rater).shuffle(originals)
            order = core + originals
            for rep in (p for p in self.pairs if p["repeat_of"]):            # repeat ~20 votes after original
                if rep["repeat_of"] in order:
                    order.insert(min(len(order), order.index(rep["repeat_of"]) + 20), rep["id"])
            self.db.execute("INSERT INTO raters VALUES (?,?,?,?,?,?,?,?)",
                            (rater, time.strftime("%Y-%m-%dT%H:%M:%S"), json.dumps(order), 0, BATCH, None, None, None))
            self.db.commit()
            return self.state(rater)
        return dict(order=json.loads(r[0]), pos=r[1], batch_left=r[2], pending=r[3], shown=r[4], await_text=r[5])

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
                ImageDraw.Draw(canvas).text((k * (w + 16) + w // 2 - 20, 12), "ЛЕВЫЙ" if k == 0 else "ПРАВЫЙ",
                                            fill=(0, 0, 0))
            canvas.save(path, quality=88)
        return path

    # ---------------------------------------------------------------- flow
    def send_next(self, chat, rater):
        st = self.state(rater)
        done = {r[0] for r in self.db.execute("SELECT id FROM votes WHERE rater=?", (rater,))}
        while st["pos"] < len(st["order"]) and st["order"][st["pos"]] in done:
            st["pos"] += 1
        if st["pos"] >= len(st["order"]):
            self.save_state(rater, pos=st["pos"], pending=None)
            self.call("sendMessage", chat_id=chat, text="Все пары пройдены — огромное спасибо! 🙌")
            return
        if st["batch_left"] <= 0:
            self.save_state(rater, pos=st["pos"], pending=None)
            n = len(done)
            self.call("sendMessage", chat_id=chat, text=f"Раунд готов, у тебя {n} ответов. Ещё 20?",
                      reply_markup={"inline_keyboard": [[{"text": "Ещё 20", "callback_data": "more"},
                                                         {"text": "На сегодня всё", "callback_data": "stop"}]]})
            return
        p = self.by_id[st["order"][st["pos"]]]
        occ = OCC_RU.get(p.get("occasion") or "", p.get("occasion"))
        q = f"Какой образ лучше для повода: {occ}?" if occ else "Какой образ лучше?"
        kb = {"inline_keyboard": [[{"text": "◀ Левый", "callback_data": f"v|{p['id']}|left"},
                                   {"text": "Правый ▶", "callback_data": f"v|{p['id']}|right"}],
                                  [{"text": "Не могу выбрать", "callback_data": f"v|{p['id']}|tie"}]]}
        with open(self.composite(p), "rb") as f:
            self.call("sendPhoto", files={"photo": f}, chat_id=chat, caption=f"{len(done) + 1}. {q}",
                      reply_markup=json.dumps(kb))
        self.save_state(rater, pos=st["pos"], pending=p["id"], shown=time.time())

    def on_vote(self, chat, rater, msg, pid, choice):
        st = self.state(rater)
        if st["pending"] != pid:
            return                                            # double tap / old message
        ms = int((time.time() - (st["shown"] or time.time())) * 1000)
        self.db.execute("INSERT OR IGNORE INTO votes VALUES (?,?,?,?,?,?,?)",
                        (rater, pid, choice, ms, time.strftime("%Y-%m-%dT%H:%M:%S"), None, None))
        self.db.commit()
        label = {"left": "◀ левый", "right": "правый ▶", "tie": "не могу выбрать"}[choice]
        self.call("editMessageReplyMarkup", chat_id=chat, message_id=msg, reply_markup={"inline_keyboard": [
            [{"text": f"✓ {label}", "callback_data": "noop"}]]})
        n = self.db.execute("SELECT COUNT(*) FROM votes WHERE rater=?", (rater,)).fetchone()[0]
        self.save_state(rater, pos=st["pos"] + 1, batch_left=st["batch_left"] - 1, pending=None)
        if choice != "tie" and n % ASK_EVERY == 0:
            rows = [[{"text": t, "callback_data": f"f|{pid}|{k}"}] for k, t in FACTORS]
            self.call("sendMessage", chat_id=chat, text="Что решило в этот раз?", reply_markup={"inline_keyboard": rows})
        else:
            self.send_next(chat, rater)

    def on_factor(self, chat, rater, msg, pid, key):
        self.call("editMessageReplyMarkup", chat_id=chat, message_id=msg, reply_markup={"inline_keyboard": []})
        if key == "txt":
            self.save_state(rater, await_text=pid)
            self.call("sendMessage", chat_id=chat, text="Напиши коротко, что решило 👇")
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
            elif parts[0] == "more":
                self.save_state(rater, batch_left=BATCH)
                self.send_next(chat, rater)
            elif parts[0] == "stop":
                self.call("sendMessage", chat_id=chat, text="Спасибо! Продолжить можно в любой момент: /start")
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
        elif text.startswith("/start"):
            self.call("sendMessage", chat_id=chat, text=WELCOME)
            self.save_state(rater, batch_left=BATCH, pending=None)
            self.send_next(chat, rater)
        elif text.startswith("/stats") and self.admin and str(m["from"]["id"]) == self.admin:
            self.call("sendMessage", chat_id=chat, text=stats_text(self.db))
        else:
            self.call("sendMessage", chat_id=chat, text="Нажми /start, чтобы продолжить.")

    def run(self):
        me = self.call("getMe")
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
                        print("error handling update:", repr(exc))
            except requests.RequestException as exc:
                print("network:", exc); time.sleep(5)


def stats_text(db):
    raters = db.execute("SELECT rater, COUNT(*) FROM votes GROUP BY rater ORDER BY 2 DESC").fetchall()
    total = sum(n for _, n in raters)
    fac = Counter(r[0] for r in db.execute("SELECT factor FROM votes WHERE factor IS NOT NULL"))
    names = dict(FACTORS)
    lines = [f"{len(raters)} raters, {total} votes"] + [f"  {r}: {n}" for r, n in raters[:30]]
    lines += ["factors:"] + [f"  {names.get(k, k)}: {n}" for k, n in fac.most_common()]
    return "\n".join(lines)


def export(db_path=DB, out=EXPORT):
    db = sqlite3.connect(db_path)
    rows = db.execute("SELECT rater, id, choice, ms, ts, factor, factor_text FROM votes").fetchall()
    with open(out, "w") as f:
        for r, i, c, ms, ts, fa, ft in rows:
            f.write(json.dumps(dict(rater=f"tg-{r}", id=i, choice=c, ms=ms, ts=ts, factor=fa, factor_text=ft),
                               ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} votes -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "stats", "export"])
    ap.add_argument("--pairs", default=PAIRS)
    ap.add_argument("--db", default=DB)
    a = ap.parse_args()
    if a.cmd == "run":
        Bot(token(), a.pairs, a.db).run()
    elif a.cmd == "stats":
        print(stats_text(sqlite3.connect(a.db)))
    else:
        export(a.db)


if __name__ == "__main__":
    main()
