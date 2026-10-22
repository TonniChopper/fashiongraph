"""
Item 4 (producer) — a pose/body-geometry embedding for the Surrey looks.
Runs on the M4 (needs the pose model). Writes data/embeddings/surrey_pose.npz
(names + embeddings), the same format as surrey_fashionsiglip.npz, which
item4_pose_fuse.py then fuses with the frozen FashionSigLIP features.

TWO WAYS TO PRODUCE IT — pick one:

(A) The strong version — the ECCV-2024 "3D, visual, semantic-aware human pose"
    embedding. If its weights/code are public, load the model here and replace
    `pose_features()` with a call that returns its embedding per image.

(B) The zero-cost fallback used below — MediaPipe Pose (pip install mediapipe):
    33 body landmarks x (x, y, z, visibility) = 132-d geometry vector. Crude next
    to (A), but installable and CPU-only, and enough to test whether *any* explicit
    body geometry recovers the silhouette signal FashionSigLIP misses.

    pip install mediapipe
    python experiments/embed_pose.py --surrey data/raw/surrey-aesthetics \
        --out data/embeddings/surrey_pose.npz
"""
from __future__ import annotations

import argparse
import os

import numpy as np


def pose_features(image_path, detector):
    """Return a fixed-length body-geometry vector for one image (132-d MediaPipe)."""
    import mediapipe as mp  # noqa: F401
    from PIL import Image
    img = np.asarray(Image.open(image_path).convert("RGB"))
    res = detector.process(img)
    if not res.pose_landmarks:
        return np.zeros(33 * 4, dtype=np.float32)
    v = []
    for lm in res.pose_landmarks.landmark:
        v += [lm.x, lm.y, lm.z, lm.visibility]
    return np.array(v, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrey", default="data/raw/surrey-aesthetics")
    ap.add_argument("--out", default="data/embeddings/surrey_pose.npz")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    import mediapipe as mp
    detector = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2)

    img_dir = os.path.join(args.surrey, "images")
    names = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    vecs, kept = [], []
    for i, n in enumerate(names):
        v = pose_features(os.path.join(img_dir, n), detector)
        vecs.append(v); kept.append(n)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(names)}")
    E = np.stack(vecs).astype(np.float32)
    np.savez_compressed(args.out, names=np.array(kept), embeddings=E)
    detected = int((np.abs(E).sum(1) > 0).sum())
    print(f"wrote {args.out}  shape {E.shape}  (pose detected in {detected}/{len(kept)})")


if __name__ == "__main__":
    main()
