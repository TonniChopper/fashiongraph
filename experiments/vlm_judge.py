"""
A local VLM as a fashion judge on Surrey — read from its token probabilities, not its words.

Why not ask for a 1-10 score and keep the number: that is what the v1 rubric did, and the
model answered 8.5 for 383 of 400 looks. Here the judge is read *below* its answer:

  pairs   the same question the annotators got ("which outfit looks better?"), on the 1,400
          pairs all ten annotators judged, in BOTH left/right orders. The preference is the
          difference of the log-probabilities of "A" and "B", averaged over the two orders so
          the position bias cancels.
  score   one look at a time; the probability the model puts on each rating 1..9 gives an
          expected score and a 9-bin distribution. Saved as data/embeddings/surrey_vlm_*.npz,
          so `taste_v2.py --only zoo` evaluates it like any other frozen encoder.
  report  recompute the pairwise metrics from the saved answers.

Needs a running Ollama (>= 0.12.11, the first version that returns logprobs) and a vision model.

    ollama pull qwen2.5vl:7b
    python experiments/vlm_judge.py pairs --limit 400     # ~800 calls, resumable
    python experiments/vlm_judge.py score                 # 1,064 calls, resumable
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import time
import urllib.request

import numpy as np
from PIL import Image

import taste_core as tc

STYLIST = ("You are an experienced fashion stylist. Judge the clothes and how they are put together, "
           "not the photo quality and not the person's body. ")
PAIR_PROMPT = (STYLIST + "The picture shows two outfits side by side: outfit A on the left and outfit B on "
               "the right. Which outfit looks better? Answer with one letter: A or B.")
SCORE_PROMPT = (STYLIST + "Rate how good this outfit looks on a scale from 1 (poor) to 9 (excellent). "
                "Answer with a single digit.")


# --------------------------------------------------------------------------- ollama
def b64(im, quality=90):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def ask(host, model, prompt, image, top=20, retries=3):
    body = json.dumps({"model": model, "stream": False, "logprobs": True, "top_logprobs": top,
                       "options": {"temperature": 0, "num_predict": 3},
                       "messages": [{"role": "user", "content": prompt, "images": [b64(image)]}]}).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(host.rstrip("/") + "/api/chat", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except Exception as e:                                       # noqa: BLE001
            if attempt == retries - 1:
                raise
            print(f"  retry after error: {e}")
            time.sleep(3)


def option_logprobs(resp, options):
    """log-probability of each option at the first answer token (None if logprobs are missing)."""
    lp = resp.get("logprobs") or []
    if not lp:
        return None
    first = next((t for t in lp if any(c.isalnum() for c in t.get("token", ""))), lp[0])
    acc = {o: [] for o in options}
    for t in first.get("top_logprobs") or [first]:
        key = "".join(c for c in t.get("token", "") if c.isalnum()).upper()[:1]
        if key in acc:
            acc[key].append(t["logprob"])
    return {o: (max(v) + math.log(sum(math.exp(x - max(v)) for x in v)) if v else None) for o, v in acc.items()}


def first_char(resp, options):
    txt = (resp.get("message") or {}).get("content", "")
    return next((c.upper() for c in txt if c.upper() in options), None)


# --------------------------------------------------------------------------- images
def load(D, img_dir, i, side):
    im = Image.open(os.path.join(img_dir, D["names"][i])).convert("RGB")
    s = side / max(im.size)
    return im.resize((max(8, round(im.width * s)), max(8, round(im.height * s))), Image.BICUBIC) if s < 1 else im


def side_by_side(left, right, h=640, gap=40):
    L = left.resize((round(left.width * h / left.height), h), Image.BICUBIC)
    R = right.resize((round(right.width * h / right.height), h), Image.BICUBIC)
    canvas = Image.new("RGB", (L.width + gap + R.width, h), "white")
    canvas.paste(L, (0, 0)); canvas.paste(R, (L.width + gap, 0))
    return canvas


# --------------------------------------------------------------------------- pairs
def run_pairs(a):
    D = tc.load_surrey(); img_dir = os.path.join(a.surrey, "images")
    a0, b0, V = tc.tenfold_pairs(D)
    order = np.random.default_rng(a.seed).permutation(len(a0))[:a.limit or len(a0)]
    done = {}
    if os.path.exists(a.answers):
        for line in open(a.answers):
            r = json.loads(line); done[(r["pair"], r["left"])] = r
    out = open(a.answers, "a"); t0 = time.time(); n_new = 0
    for n, p in enumerate(order):
        for left in ("a", "b"):
            if (int(p), left) in done:
                continue
            i, j = (a0[p], b0[p]) if left == "a" else (b0[p], a0[p])
            resp = ask(a.host, a.model, PAIR_PROMPT, side_by_side(load(D, img_dir, i, 900), load(D, img_dir, j, 900)), top=10)
            lp = option_logprobs(resp, "AB"); ch = first_char(resp, "AB")
            if lp and lp["A"] is not None and lp["B"] is not None:
                d = lp["A"] - lp["B"]
            elif lp and (lp["A"] is not None or lp["B"] is not None):
                d = 6.0 if lp["A"] is not None else -6.0             # the other letter fell out of the top-k
            else:
                d = {"A": 6.0, "B": -6.0}.get(ch, 0.0)               # no logprobs: fall back to the letter
            r = dict(pair=int(p), left=left, d_left_minus_right=float(d), answer=ch, has_logprobs=bool(lp))
            done[(int(p), left)] = r; out.write(json.dumps(r) + "\n"); out.flush(); n_new += 1
        if (n + 1) % 20 == 0:
            print(f"  {n + 1}/{len(order)} pairs  ({time.time() - t0:.0f}s, {n_new} new calls)", flush=True)
    out.close()
    report(a)


def report(a):
    D = tc.load_surrey(); a0, b0, V = tc.tenfold_pairs(D)
    ans = {}
    for line in open(a.answers):
        r = json.loads(line); ans.setdefault(r["pair"], {})[r["left"]] = r
    P = sorted(p for p, v in ans.items() if len(v) == 2)
    if not P:
        raise SystemExit("no complete pairs yet")
    da = np.array([ans[p]["a"]["d_left_minus_right"] for p in P])    # image a on the left
    db = np.array([ans[p]["b"]["d_left_minus_right"] for p in P])    # image b on the left
    pref_a = (da - db) / 2                                           # preference for a, position bias cancelled
    consistent = (da > 0) != (db > 0)                                # same image chosen in both orders
    share = V[:, P].mean(0); maj = share > 0.5; strong = np.maximum(share, 1 - share) >= 0.8
    tie = share == 0.5; pick = pref_a > 0
    votes = float(np.mean([(pick == (V[k, P] > 0.5)).mean() for k in range(10)]))
    c = tc.human_ceilings(D)
    res = dict(model=a.model, n_pairs=len(P), logprobs_available=float(np.mean([ans[p]["a"]["has_logprobs"] for p in P])),
               left_answer_rate=float(np.mean(np.r_[da, db] > 0)), order_conflict_rate=float(1 - consistent.mean()),
               acc_individual_votes=votes,
               acc_vs_majority=float((pick[~tie] == maj[~tie]).mean()),
               acc_vs_strong_majority=float((pick[strong] == maj[strong]).mean()),
               acc_vs_majority_consistent_only=float((pick[consistent & ~tie] == maj[consistent & ~tie]).mean()) if (consistent & ~tie).any() else float('nan'),
               acc_single_order=float(np.mean([((da > 0)[~tie] == maj[~tie]).mean(), ((db < 0)[~tie] == maj[~tie]).mean()])),
               reference=dict(loo_majority=c["loo_majority"], expert_vs_majority=c.get("expert_vs_panel_majority")))
    print(f"\n{a.model}: {len(P)} pairs, both orders")
    print(f"  answers 'left' in {res['left_answer_rate']:.1%} of calls; changes its pick when the order flips in {res['order_conflict_rate']:.1%} of pairs")
    print(f"  predicts an individual vote        {votes:.3f}   (nine humans predict the tenth: {c['loo_majority']:.3f})")
    print(f"  agrees with the panel majority     {res['acc_vs_majority']:.3f}   (single order, no debiasing: {res['acc_single_order']:.3f})")
    print(f"  ... on pairs with an 8+/10 majority {res['acc_vs_strong_majority']:.3f}")
    print(f"  ... on order-consistent pairs only  {res['acc_vs_majority_consistent_only']:.3f}")
    print("  compare with `taste_v2.py --only ladder`, columns 'votes' and 'vs majority'")
    json.dump(res, open(a.out, "w"), indent=1); print(f"wrote {a.out}")


# --------------------------------------------------------------------------- score
def run_score(a):
    D = tc.load_surrey(); img_dir = os.path.join(a.surrey, "images")
    tag = "".join(c if c.isalnum() else "_" for c in a.model).lower()
    ckpt = os.path.join("experiments/out", f"vlm_score_{tag}.json")
    done = json.load(open(ckpt)) if os.path.exists(ckpt) else {}
    digits = "123456789"; t0 = time.time()
    names = D["names"][:a.limit] if a.limit else D["names"]
    for n, name in enumerate(names):
        if name in done:
            continue
        resp = ask(a.host, a.model, SCORE_PROMPT, load(D, img_dir, D["idx"][name], 768), top=20)
        lp = option_logprobs(resp, digits)
        if lp and any(v is not None for v in lp.values()):
            p = np.array([math.exp(lp[d]) if lp[d] is not None else 0.0 for d in digits])
        else:
            p = np.array([1.0 if d == first_char(resp, digits) else 0.0 for d in digits])
        done[name] = (p / p.sum()).tolist() if p.sum() > 0 else [1 / 9] * 9
        if (n + 1) % 25 == 0:
            json.dump(done, open(ckpt, "w")); print(f"  {n + 1}/{len(names)}  ({time.time() - t0:.0f}s)", flush=True)
    json.dump(done, open(ckpt, "w"))
    if len(done) < len(D["names"]):
        print(f"{len(done)}/{len(D['names'])} looks scored; run again without --limit to finish"); return
    Pm = np.array([done[n] for n in D["names"]]); s = Pm @ np.arange(1, 10)
    out = os.path.join(tc.EMB_DIR, f"surrey_vlm_{tag}.npz")
    np.savez_compressed(out, names=np.array(D["names"]), embeddings=Pm.astype(np.float32), scores=s.astype(np.float32), model=a.model)
    print(f"expected score: mean {s.mean():.2f}, sd {s.std():.2f}, {len(np.unique(np.round(s, 2)))} distinct values "
          f"(the v1 rubric had 3 for silhouette)")
    print(f"wrote {out} — now run: python experiments/taste_v2.py --only zoo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pairs", "score", "report"])
    ap.add_argument("--model", default=os.environ.get("FG_OLLAMA_VISION_MODEL", "qwen2.5vl:7b"))
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--surrey", default=tc.SURREY)
    ap.add_argument("--limit", type=int, default=0, help="pairs: number of pairs (0 = all 1,400); score: number of looks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--answers", default=None)
    ap.add_argument("--out", default="experiments/out/vlm_judge_results.json")
    a = ap.parse_args()
    if not a.host.startswith("http"):
        a.host = "http://" + a.host
    tag = "".join(c if c.isalnum() else "_" for c in a.model).lower()
    a.answers = a.answers or f"experiments/out/vlm_pairs_{tag}.jsonl"
    {"pairs": run_pairs, "score": run_score, "report": report}[a.mode](a)


if __name__ == "__main__":
    main()
