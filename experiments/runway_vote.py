"""
Part 3, step 2: vote on runway pairs.

    python experiments/runway_vote.py serve --rater andrii      # open http://localhost:8765
    python experiments/runway_vote.py composites                # side-by-side JPEGs for model raters

Keys: ← left is better, → right is better, ↓ can't decide, Backspace undo the last vote.
Names of designers and shows are not shown. Votes are appended to
experiments/out/runway_votes.jsonl (one line per vote, resumable: already answered pairs are
skipped for the same rater). Standard library only (Pillow for `composites`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PAIRS = "experiments/out/runway_pairs.jsonl"
VOTES = "experiments/out/runway_votes.jsonl"
IMG_ROOT = Path("data/raw/vogue_runway").resolve()

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Runway pairs</title>
<style>
 body{margin:0;font-family:-apple-system,Helvetica,sans-serif;background:#f4f2ee;color:#1a1a1a}
 header{display:flex;justify-content:space-between;align-items:center;padding:10px 20px}
 #q{font-size:22px;font-weight:600;text-align:center;padding:4px 0 10px}
 #pair{display:flex;gap:16px;justify-content:center;padding:0 16px}
 .side{flex:1;max-width:46vw;text-align:center;cursor:pointer}
 .side img{max-height:76vh;max-width:100%;border:3px solid transparent;border-radius:4px}
 .side:hover img{border-color:#c8102e}
 footer{text-align:center;color:#666;font-size:13px;padding:8px}
 button{font-size:14px;padding:6px 14px}
</style></head><body>
<header><span id="prog"></span><span>rater: <b id="rater"></b></span></header>
<div id="q"></div>
<div id="pair"><div class="side" id="L"><img id="li"></div><div class="side" id="R"><img id="ri"></div></div>
<footer>← left &nbsp;·&nbsp; → right &nbsp;·&nbsp; ↓ can't decide &nbsp;·&nbsp; Backspace undo
 &nbsp; <button onclick="send('tie')">can't decide</button></footer>
<script>
const rater = new URLSearchParams(location.search).get('rater') || 'anon';
document.getElementById('rater').textContent = rater;
let cur = null, shown = 0;
async function next(){
  const r = await (await fetch('/next?rater='+encodeURIComponent(rater))).json();
  if(!r.vote){document.getElementById('q').textContent='Done — thank you!';
    document.getElementById('pair').style.display='none';return;}
  cur = r.vote;
  document.getElementById('prog').textContent = r.done+' / '+r.total;
  document.getElementById('q').textContent = cur.occasion ? 'Which look is better for '+cur.occasion+'?' : 'Which look is better?';
  document.getElementById('li').src='/img?p='+encodeURIComponent(cur.left);
  document.getElementById('ri').src='/img?p='+encodeURIComponent(cur.right);
  shown = performance.now();
}
async function send(choice){
  if(!cur) return;
  const body = {rater, id:cur.id, choice, ms:Math.round(performance.now()-shown)};
  cur = null;
  await fetch('/vote',{method:'POST',body:JSON.stringify(body)});
  next();
}
async function undo(){ await fetch('/undo?rater='+encodeURIComponent(rater),{method:'POST'}); next(); }
document.getElementById('L').onclick=()=>send('left');
document.getElementById('R').onclick=()=>send('right');
document.addEventListener('keydown',e=>{
  if(e.key==='ArrowLeft')send('left'); else if(e.key==='ArrowRight')send('right');
  else if(e.key==='ArrowDown')send('tie'); else if(e.key==='Backspace'){e.preventDefault();undo();}
});
next();
</script></body></html>"""


def load_pairs(path=PAIRS):
    return [json.loads(l) for l in open(path)]


def load_votes(path=VOTES):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def serve(a):
    pairs = load_pairs(a.pairs)
    by_id = {p["id"]: p for p in pairs}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                b = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b)
            elif u.path == "/next":
                rater = q.get("rater", ["anon"])[0]
                done = {v["id"] for v in load_votes(a.votes) if v["rater"] == rater}
                todo = [p for p in pairs if p["id"] not in done]
                v = todo[0] if todo else None
                self._json(dict(done=len(done), total=len(pairs),
                                vote=v and {k: v[k] for k in ("id", "left", "right", "occasion")}))
            elif u.path == "/img":
                p = Path(q.get("p", [""])[0]).resolve()
                if IMG_ROOT not in p.parents or not p.is_file():
                    self.send_error(404)
                    return
                b = p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png" if p.suffix == ".png" else "image/jpeg")
                self.send_header("Cache-Control", "max-age=86400")
                self.end_headers()
                self.wfile.write(b)
            else:
                self.send_error(404)

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/vote":
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                p = by_id.get(body["id"])
                if p is None or body["choice"] not in ("left", "right", "tie"):
                    self._json({"ok": False}, 400)
                    return
                rec = dict(rater=body["rater"], id=p["id"], choice=body["choice"], ms=body.get("ms"),
                           ts=time.strftime("%Y-%m-%dT%H:%M:%S"))
                with open(a.votes, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                self._json({"ok": True})
            elif u.path == "/undo":
                rater = parse_qs(u.query).get("rater", ["anon"])[0]
                votes = load_votes(a.votes)
                idx = max((i for i, v in enumerate(votes) if v["rater"] == rater), default=None)
                if idx is not None:
                    votes.pop(idx)
                    with open(a.votes, "w") as f:
                        f.writelines(json.dumps(v) + "\n" for v in votes)
                self._json({"ok": True})
            else:
                self.send_error(404)

    os.makedirs(os.path.dirname(a.votes) or ".", exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"open http://localhost:{a.port}/?rater={a.rater}   (Ctrl-C to stop)")
    srv.serve_forever()


def composites(a):
    """One side-by-side JPEG per vote (left | right), for raters that read image files."""
    from PIL import Image, ImageDraw
    os.makedirs(a.out, exist_ok=True)
    h, w = a.height, a.height * 2 // 3
    for p in load_pairs(a.pairs):
        canvas = Image.new("RGB", (2 * w + 12, h + 24), (255, 255, 255))
        for k, side in enumerate(("left", "right")):
            im = Image.open(p[side]).convert("RGB")
            im.thumbnail((w, h))
            canvas.paste(im, (k * (w + 12) + (w - im.width) // 2, 24 + (h - im.height) // 2))
            ImageDraw.Draw(canvas).text((k * (w + 12) + w // 2 - 12, 6), side.upper(), fill=(0, 0, 0))
        canvas.save(os.path.join(a.out, f"{p['id']}.jpg"), quality=85)
    print(f"wrote composites to {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--rater", default="andrii")
    s.add_argument("--port", type=int, default=8765)
    c = sub.add_parser("composites")
    c.add_argument("--out", default="data/processed/runway_pairs")
    c.add_argument("--height", type=int, default=384)
    for p in (s, c):
        p.add_argument("--pairs", default=PAIRS)
        p.add_argument("--votes", default=VOTES)
    a = ap.parse_args()
    serve(a) if a.cmd == "serve" else composites(a)


if __name__ == "__main__":
    main()
