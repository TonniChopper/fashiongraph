"""
Encoder zoo for the Surrey taste study — embeds the 1,064 looks with frozen encoders other
than FashionSigLIP, so the same Bradley-Terry head can be read off each of them.

Two families:

  aesthetic-specialised (trained on AVA to predict human aesthetic ratings; via pyiqa)
      nima            NIMA, Inception-ResNet-v2, predicts the 1-10 rating distribution
      nima-vgg16-ava  NIMA, VGG16
      topiq_iaa_res50 TOPIQ-IAA (top-down semantic -> distortion attention), ResNet-50
      topiq_iaa       TOPIQ-IAA, Swin-B
      musiq-ava       MUSIQ multi-scale image-quality transformer, AVA head
      laion_aes       LAION aesthetic predictor (CLIP ViT-L/14 + MLP)   [needs CLIP weights]
      qalign          Q-Align (needs a GPU / lots of RAM)

  general (no aesthetic or fashion supervision; via open_clip / timm)
      openclip:ViT-B-16:laion400m_e32          general CLIP
      timm:vit_base_patch14_dinov2.lvd142m     DINOv2 (self-supervised, geometry-rich)
      timm:vit_base_patch16_siglip_384         plain SigLIP (isolates the fashion fine-tune)

For every model we store, per image:
  * `embeddings` — the input of the last linear layer (the model's own penultimate features)
  * `scores`     — the model's scalar aesthetic score (aesthetic models only)
in data/embeddings/surrey_<tag>.npz with the same {names, embeddings} layout as
surrey_fashionsiglip.npz, so experiments/taste_v2.py picks them up automatically.

    pip install torch timm open_clip_torch pyiqa
    python experiments/embed_zoo.py --models nima topiq_iaa_res50 musiq-ava \
        openclip:ViT-B-16:laion400m_e32 timm:vit_base_patch14_dinov2.lvd142m
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from PIL import Image


def load_image(path, max_side):
    im = Image.open(path).convert("RGB")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(32, round(im.width * s)), max(32, round(im.height * s))), Image.BICUBIC)
    return im


def to_tensor(im):
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


class LastLinearInput:
    """Capture the input of whichever nn.Linear fires last in a forward pass."""

    def __init__(self, module):
        self.feat = None
        self.hooks = [m.register_forward_hook(self._hook) for m in module.modules()
                      if isinstance(m, torch.nn.Linear)]

    def _hook(self, _m, inp, _out):
        x = inp[0].detach()
        self.feat = x.reshape(x.shape[0], -1, x.shape[-1]).mean(1) if x.dim() > 2 else x


def build(spec, weights, device="cpu"):
    """Return f(PIL image) -> (feature vector, score or None)."""
    if spec.startswith("openclip:"):
        import open_clip
        _, arch, tag = spec.split(":")
        model, _, pre = open_clip.create_model_and_transforms(arch, pretrained=weights or tag)
        model.eval().to(device)

        def f(im):
            with torch.no_grad():
                return model.encode_image(pre(im)[None].to(device))[0].float().cpu().numpy(), None
        return f
    if spec.startswith("timm:"):
        import timm
        model = timm.create_model(spec[5:], pretrained=True, num_classes=0).eval().to(device)
        cfg = timm.data.resolve_data_config({}, model=model)
        pre = timm.data.create_transform(**cfg)

        def f(im):
            with torch.no_grad():
                return model(pre(im)[None].to(device))[0].float().cpu().numpy(), None
        return f
    import pyiqa
    metric = pyiqa.create_metric(spec, device=device, as_loss=False)
    metric.eval()
    cap = LastLinearInput(metric.net)

    def f(im):
        with torch.no_grad():
            s = metric(to_tensor(im).to(device))
        return cap.feat[0].float().cpu().numpy(), float(torch.as_tensor(s).flatten()[0])
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrey", default="data/raw/surrey-aesthetics")
    ap.add_argument("--out-dir", default="data/embeddings")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--weights", default=None, help="local checkpoint for an openclip: model")
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--device", default="cpu", help="cpu (safe default) or mps / cuda")
    ap.add_argument("--limit", type=int, default=0, help="embed only the first N images (smoke test; nothing is saved)")
    ap.add_argument("--offline-timm", action="store_true",
                    help="build timm backbones without downloading (pyiqa then loads its own full checkpoint)")
    args = ap.parse_args()
    try:                                 # python.org builds on macOS ship without root certificates
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass
    if args.offline_timm:
        import timm
        orig = timm.create_model
        timm.create_model = lambda name, *a, **k: orig(name, *a, **{**k, "pretrained": False})
    img_dir = os.path.join(args.surrey, "images")
    names = sorted(n for n in os.listdir(img_dir) if n.lower().endswith((".jpg", ".jpeg", ".png")))
    os.makedirs(args.out_dir, exist_ok=True)
    for spec in args.models:
        tag = spec.replace(":", "_").replace("/", "_").replace(".", "_").replace("-", "_").lower()
        out = os.path.join(args.out_dir, f"surrey_{tag}.npz")
        if os.path.exists(out):
            print(f"[skip] {out} exists")
            continue
        t0 = time.time()
        try:
            f = build(spec, args.weights, args.device)
        except Exception as e:                                       # noqa: BLE001
            print(f"[fail] {spec}: {type(e).__name__}: {str(e)[:200]}")
            continue
        feats, scores = [], []
        for i, n in enumerate(names[:args.limit] if args.limit else names):
            v, s = f(load_image(os.path.join(img_dir, n), args.max_side))
            feats.append(v.astype(np.float32))
            scores.append(np.nan if s is None else s)
            if (i + 1) % 100 == 0:
                print(f"  {spec}: {i + 1}/{len(names)}  ({time.time() - t0:.0f}s)", flush=True)
        if args.limit:
            print(f"[smoke] {spec}: ok, dim={feats[0].shape[0]}, {time.time() - t0:.0f}s (not saved)")
            continue
        np.savez_compressed(out, names=np.array(names), embeddings=np.stack(feats),
                            scores=np.array(scores, dtype=np.float32), model=spec)
        print(f"[done] {spec} -> {out}  dim={feats[0].shape[0]}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
