#!/usr/bin/env python3
"""Safe dataset downloader for FashionGraph (run on your machine).

Design goals:
  * Only ever writes under ``data/raw/`` — never deletes anything.
  * Idempotent — skips a dataset if its folder already exists (use --force to
    re-download).
  * No Kaggle credentials needed: pulls public mirrors from the Hugging Face Hub,
    the Surrey aesthetics zip, and a curated Wikipedia page list.
  * Big datasets are opt-in (you must name their set explicitly).

Usage:
    pip install huggingface_hub requests
    python scripts/download_datasets.py --sets core            # default, light
    python scripts/download_datasets.py --sets core,aesthetics
    python scripts/download_datasets.py --sets text            # LLM corpus
    python scripts/download_datasets.py --list                 # show sets
    python scripts/download_datasets.py --sets hnm --force     # big, opt-in

Sets:
    core        product attributes (small) + styling seed + Wikipedia knowledge
    text        LLM corpus: styling seed + fashion200k descriptions + H&M captions + Wikipedia
    vision      product images (small) + Fashionpedia
    aesthetics  Surrey body-shape + aesthetic pairwise dataset (small zip)
    hnm         FULL H&M recommendations (LARGE — opt-in)
    art         WikiArt (art movements, for aesthetic lineage) — LARGE
    polyvore    Polyvore outfits: likes + compatibility (LARGE) — outfit-level taste
    aesthetics-plus  AVA subset + TAD66K general image-aesthetics priors (LARGE)
    styling     Fashionpedia images + official fine-grained attribute annotations (~3.5 GB)
    street      Fashion144k street photos + fashionability votes, streamed, every Nth image kept
    richwear    RichWear wear.jp street photos (30 GB streamed; authorization agreement)

Plus a MANUAL catalog of survey (arXiv:2101.08301) datasets that are gated/by-request
(compatibility, forecasting, try-on, 3D geometry, parsing). `--list` prints them with
source + intended use; INTEGRATION_PLAN.md maps each to a roadmap feature.
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = REPO_ROOT / "data" / "raw"

# Hugging Face dataset repos → target sub-folder under data/raw/
HF_DATASETS: dict[str, str] = {
    "ashraq/fashion-product-images-small": "fashion-product-images-small",
    "neuralwork/fashion-style-instruct": "fashion-style-instruct",
    "Marqo/fashion200k": "fashion200k",
    "tomytjandra/h-and-m-fashion-caption": "hm-caption",
    "detection-datasets/fashionpedia": "fashionpedia",
    "einrafh/hnm-fashion-recommendations-data": "hnm-full",
    "huggan/wikiart": "wikiart",
    # Outfit-level fashion data with implicit preference (likes) + compatibility.
    "Marqo/polyvore": "polyvore",
    "owj0421/polyvore-outfits": "polyvore-outfits",
    # General image-aesthetics priors (human ratings) — transfer signal.
    "trojblue/AVA-aesthetics-10pct-min50-10bins": "ava-aesthetics",
    "Shuai1995/TAD66K_for_Image_Aesthetics_Assessment": "tad66k",
}

# Named sets → list of tasks. Each task: ("hf", repo_id) | ("zip", url, subdir) | ("wiki",)
SETS: dict[str, list[tuple]] = {
    "core": [
        ("hf", "ashraq/fashion-product-images-small"),
        ("hf", "neuralwork/fashion-style-instruct"),
        ("wiki",),
    ],
    "text": [
        ("hf", "neuralwork/fashion-style-instruct"),
        ("hf", "Marqo/fashion200k"),
        ("hf", "tomytjandra/h-and-m-fashion-caption"),
        ("wiki",),
    ],
    "vision": [
        ("hf", "ashraq/fashion-product-images-small"),
        ("hf", "detection-datasets/fashionpedia"),
    ],
    "aesthetics": [
        ("zip",
         "http://kahlan.eps.surrey.ac.uk/featurespace/fashion/fashion_data.zip",
         "surrey-aesthetics"),
    ],
    "hnm": [
        ("hf", "einrafh/hnm-fashion-recommendations-data"),
    ],
    "art": [
        ("hf", "huggan/wikiart"),
    ],
    "polyvore": [
        ("hf", "Marqo/polyvore"),
        ("hf", "owj0421/polyvore-outfits"),
    ],
    "aesthetics-plus": [
        ("hf", "trojblue/AVA-aesthetics-10pct-min50-10bins"),
        ("hf", "Shuai1995/TAD66K_for_Image_Aesthetics_Assessment"),
    ],
    # Styling techniques: Fashionpedia images (HF mirror, 3.4 GB) + the official annotations with the
    # 294 fine-grained attributes (asymmetrical, draped, gathering, distressed, ...), matched by image_id.
    "styling": [
        ("hf", "detection-datasets/fashionpedia"),
        ("file", "https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_train2020.json",
         "fashionpedia-attributes"),
        ("file", "https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json",
         "fashionpedia-attributes"),
    ],
    # Real people: Fashion144k (Chictopia street posts with fashionability votes). The 7.8 GB archive is
    # streamed: metadata is kept in full, only every Nth image is written (--every, default 3 -> ~48k).
    "street": [
        ("tar_sample", "https://esslab.jp/~ess/data/Fashion144k_v1.tar.gz", "fashion144k"),
    ],
    # RichWear (wear.jp 2017-2019, 321k street photos, dated). 30 GB streamed, every Nth image kept.
    # Its page asks for an authorization agreement: read the terms before using it.
    "richwear": [
        ("tar_sample", "http://www.im.ntu.edu.tw/~lu/data/richwear/richwear.tgz", "richwear"),
    ],
}

BIG_SETS = {"hnm", "art", "polyvore", "aesthetics-plus", "styling", "street", "richwear"}

# Datasets catalogued from the Khalid & Gong fashion-AI survey (arXiv:2101.08301)
# that are useful to FashionGraph but are gated / by-request / lack a stable public
# mirror, so we document the source + our intended use here rather than auto-fetching
# an unverified repo id. `--list` prints this. Wire a confirmed mirror into
# HF_DATASETS + SETS when you have one. Fields: source, size, use (our roadmap use).
MANUAL_DATASETS: dict[str, dict[str, str]] = {
    "fashionpedia-taste": {
        "source": "Shi, Belongie, Cardie 2023 (arXiv:2305.02307) — no public download link found; ask the authors",
        "size": "10k like/dislike + 52,962 attributes + 20k captions, 100 subjects, 1,500 images",
        "domain": "taste/explainability",
        "use": "why people like a look (attributes, attention, captions) -> 'decisive factor' ground truth"},
    # --- compatibility / outfit-level taste (feeds goes_with KG edges + compose) ---
    "polyvore-outfits-maryland": {
        "source": "github mvasil/fashion-compatibility (Polyvore Outfits, Vasileva 2018)",
        "size": "~68k outfits", "domain": "personalization/compatibility",
        "use": "FITB + compatibility -> `goes_with` KG edges; grounds the canvas 'compose outfit' call"},
    "iqon3000": {
        "source": "github kang205/IQON3000 (Song 2019) — request",
        "size": "~308k outfits / 672k items", "domain": "personalization",
        "use": "large outfit-compatibility + implicit likes -> persona/preference signal, compose"},
    "taobao-ifashion-pog": {
        "source": "Alibaba POG (tianchi) — same base as AesRec",
        "size": "~1.01M outfits, 583k items, 3.57M users", "domain": "personalization",
        "use": "user-item-outfit recommendation at scale -> cold-start personas, trend popularity"},
    # --- forecasting (B2B trend/'predict & rate trend' mode) ---
    "visuelle": {
        "source": "github HumaticsLAB/GTM-Transformer (VISUELLE, Skenderi 2022)",
        "size": "5,577 products + sales time-series + Google Trends", "domain": "forecasting",
        "use": "new-product SALES forecasting -> the B2B 'predict / rate an estimated trend' feature"},
    "neo-fashion": {
        "source": "Neo-Fashion (Kim 2022) — request", "size": "runway/designer collections",
        "domain": "forecasting", "use": "designer-level trend evolution over seasons"},
    "streetstyle-27k": {
        "source": "github / Matzen 2017 StreetStyle (Instagram)", "size": "~27k / 100M superset",
        "domain": "forecasting/aesthetics",
        "use": "REAL street photos -> the confound-controlled real-photo benchmark (taste item 6) + trend signal"},
    # --- virtual try-on + the generative head (Fashion-RAG blueprint) ---
    "dresscode": {
        "source": "github aimagelab/dress-code (Morelli 2022) — request form",
        "size": "~53k image pairs, 3 categories", "domain": "try-on/generation",
        "use": "the dataset Fashion-RAG trains on -> our retrieval-augmented generative head (fg/generate/)"},
    "viton-hd": {
        "source": "github shadow2496/VITON-HD (Choi 2021)", "size": "~13k 1024x768 pairs",
        "domain": "try-on", "use": "high-res try-on baseline for the generative head"},
    # --- 3D body/garment geometry (the silhouette/fit gap, taste S5 + future 3D) ---
    "cloth3d": {
        "source": "chalearnlap.cvc.uab.cat CLOTH3D (Bertiche 2020) — request",
        "size": "~7k sequences of 3D clothed humans", "domain": "3D/geometry",
        "use": "garment-on-body geometry -> the silhouette register FashionSigLIP misses (taste S5)"},
    "tailornet": {
        "source": "github chaitanya100100/TailorNet (Patel 2020)", "size": "3D garments on SMPL",
        "domain": "3D/geometry", "use": "pose/shape-conditioned garment geometry -> pose-aware embedding (item 4)"},
    # --- parsing / attributes (vision layer) ---
    "deepfashion": {
        "source": "mmlab.ie.cuhk.edu.hk DeepFashion (Liu 2016)",
        "size": "~800k images, landmarks + 50 categories + 1k attributes", "domain": "vision",
        "use": "attribute + landmark supervision for parsing / segmentation eval"},
}

# Curated Wikipedia pages — houses, designers, eras, garments, fabrics, weeks.
WIKI_TITLES: list[str] = [
    "Fashion", "History of fashion design", "Haute couture", "Ready-to-wear",
    "Fashion design", "Fashion week", "Paris Fashion Week", "Milan Fashion Week",
    "Chanel", "Christian Dior", "Gucci", "Prada", "Louis Vuitton", "Balenciaga",
    "Versace", "Givenchy", "Yves Saint Laurent (brand)", "Alexander McQueen (brand)",
    "Bottega Veneta", "Loewe (brand)", "Hermès", "Burberry", "Valentino (fashion house)",
    "Comme des Garçons", "Maison Margiela", "The Row (fashion label)", "Miu Miu",
    "Coco Chanel", "Karl Lagerfeld", "Virgil Abloh", "Rei Kawakubo", "Miuccia Prada",
    "Phoebe Philo", "Rick Owens", "Vivienne Westwood",
    "Little black dress", "Trench coat", "Denim", "Little black dress",
    "Streetwear", "Athleisure", "Normcore", "Quiet luxury", "Sustainable fashion",
    "1920s in Western fashion", "1970s in Western fashion", "1990s in fashion",
    "2020s in fashion", "Silk", "Cashmere wool", "Tweed",
]


def _skip(target: Path, force: bool) -> bool:
    """Returns True if *target* already has content and we shouldn't re-download."""
    if force:
        return False
    return target.exists() and any(target.iterdir())


def download_hf(repo_id: str, raw_dir: Path, force: bool) -> str:
    """Downloads a Hugging Face dataset repo snapshot into data/raw/<subdir>."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return "SKIP (pip install huggingface_hub)"
    target = raw_dir / HF_DATASETS[repo_id]
    if _skip(target, force):
        return f"skip (exists: {target.name})"
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target),
        local_dir_use_symlinks=False,
    )
    return f"OK → {target.name}"


def download_zip(url: str, subdir: str, raw_dir: Path, force: bool) -> str:
    """Downloads and extracts a zip into data/raw/<subdir>."""
    import requests

    target = raw_dir / subdir
    if _skip(target, force):
        return f"skip (exists: {target.name})"
    target.mkdir(parents=True, exist_ok=True)
    zpath = target / "download.zip"
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with zpath.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    try:
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(target)
    except zipfile.BadZipFile:
        return f"FAIL (not a zip): {url}"
    return f"OK → {target.name}"


def download_file(url: str, subdir: str, raw_dir: Path, force: bool) -> str:
    """Downloads one file into data/raw/<subdir>/ with resume (HTTP Range)."""
    import requests

    target = raw_dir / subdir
    target.mkdir(parents=True, exist_ok=True)
    out = target / url.rsplit("/", 1)[-1]
    part = out.with_suffix(out.suffix + ".part")
    if out.exists() and not force:
        return f"skip (exists: {out.name})"
    done = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    with requests.get(url, stream=True, timeout=120, headers=headers) as r:
        if r.status_code == 416:            # already complete
            part.rename(out)
            return f"OK → {out.name}"
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0)) + done
        mode = "ab" if done and r.status_code == 206 else "wb"
        got = done if mode == "ab" else 0
        with part.open(mode) as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                got += len(chunk)
                if total:
                    print(f"\r    {out.name}: {got / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    part.rename(out)
    return f"OK → {subdir}/{out.name}"


def download_tar_sample(url: str, subdir: str, raw_dir: Path, force: bool, every: int = 3) -> str:
    """Streams a .tar(.gz) archive without storing it: every non-image file (metadata) is kept, and
    only every `every`-th image. Disk use is ~1/every of the archive; bandwidth is the full archive."""
    import tarfile

    import requests

    target = raw_dir / subdir
    if _skip(target, force):
        return f"skip (exists: {target.name})"
    target.mkdir(parents=True, exist_ok=True)
    img_ext = (".jpg", ".jpeg", ".png", ".webp")
    seen = kept = meta = 0
    t0 = time.time()
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        with tarfile.open(fileobj=r.raw, mode="r|*") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                name = m.name.lstrip("/")
                if ".." in Path(name).parts:
                    continue
                is_img = name.lower().endswith(img_ext)
                if is_img:
                    seen += 1
                    if (seen - 1) % every:
                        continue
                    kept += 1
                else:
                    meta += 1
                dest = target / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(m)
                if src is not None:
                    dest.write_bytes(src.read())
                if (kept + meta) % 2000 == 0:
                    print(f"\r    {subdir}: {seen} images seen, {kept} kept, {meta} metadata files, "
                          f"{(time.time() - t0) / 60:.0f} min", end="", flush=True)
    print()
    return f"OK → {subdir} ({kept} of {seen} images, {meta} metadata files)"


def download_wikipedia(raw_dir: Path, force: bool) -> str:
    """Fetches curated Wikipedia fashion pages as plain-text files."""
    import requests

    target = raw_dir / "wikipedia"
    target.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "FashionGraph/0.1 (research; contact via github)"}
    got, skipped = 0, 0
    for title in dict.fromkeys(WIKI_TITLES):  # de-dup, keep order
        slug = title.lower().replace(" ", "-").replace("(", "").replace(")", "")
        out = target / f"{slug}.txt"
        if out.exists() and not force:
            skipped += 1
            continue
        try:
            resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query", "prop": "extracts", "explaintext": 1,
                    "redirects": 1, "format": "json", "titles": title,
                },
                headers=headers, timeout=30,
            )
            resp.raise_for_status()
            pages = resp.json()["query"]["pages"]
            extract = next(iter(pages.values())).get("extract", "")
            if extract and len(extract) > 200:
                out.write_text(extract, encoding="utf-8")
                got += 1
            time.sleep(0.3)  # be polite to the API
        except Exception as exc:  # noqa: BLE001
            print(f"    ! {title}: {exc}")
    return f"OK → wikipedia ({got} fetched, {skipped} already present)"


def run(sets: list[str], raw_dir: Path, force: bool, every: int = 3) -> None:
    """Executes the selected download sets, continuing past failures."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing to: {raw_dir}\nSets: {', '.join(sets)}\n")

    for set_name in sets:
        if set_name not in SETS:
            print(f"[{set_name}] unknown set — skipping")
            continue
        if set_name in BIG_SETS:
            print(f"[{set_name}] ⚠ LARGE dataset — this may take a while / lots of disk.")
        for task in SETS[set_name]:
            try:
                if task[0] == "hf":
                    print(f"[{set_name}] HF {task[1]} … {download_hf(task[1], raw_dir, force)}")
                elif task[0] == "zip":
                    print(f"[{set_name}] zip {task[2]} … {download_zip(task[1], task[2], raw_dir, force)}")
                elif task[0] == "file":
                    print(f"[{set_name}] file {task[1].rsplit('/', 1)[-1]} … "
                          f"{download_file(task[1], task[2], raw_dir, force)}")
                elif task[0] == "tar_sample":
                    print(f"[{set_name}] streaming {task[2]}, keeping every {every}th image … "
                          f"{download_tar_sample(task[1], task[2], raw_dir, force, every)}")
                elif task[0] == "wiki":
                    print(f"[{set_name}] wikipedia … {download_wikipedia(raw_dir, force)}")
            except Exception as exc:  # noqa: BLE001
                print(f"[{set_name}] {task} FAILED: {exc}")

    print("\nDone. Next: `fgraph data build --source fashion_products,wikipedia,style_instruct`")
    print("      (or: `python -m fg.cli data build --source ...`)")


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Download FashionGraph datasets (safe).")
    p.add_argument("--sets", default="core",
                   help="Comma-separated set names (default: core). See --list.")
    p.add_argument("--data-dir", default=str(DEFAULT_RAW),
                   help="Target raw-data dir (default: data/raw).")
    p.add_argument("--force", action="store_true",
                   help="Re-download even if the folder already exists.")
    p.add_argument("--list", action="store_true", help="List available sets and exit.")
    p.add_argument("--every", type=int, default=3,
                   help="Streamed archives (street, richwear): keep every Nth image (default 3).")
    args = p.parse_args()

    if args.list:
        print("Available auto-download sets:")
        for name, tasks in SETS.items():
            big = " (LARGE)" if name in BIG_SETS else ""
            print(f"  {name}{big}: {len(tasks)} task(s)")
        print("\nSurvey-catalogued datasets (manual — gated / by-request; see "
              "INTEGRATION_PLAN.md for how each is used):")
        for name, meta in MANUAL_DATASETS.items():
            print(f"  {name} [{meta['domain']}, {meta['size']}]")
            print(f"      source: {meta['source']}")
            print(f"      use:    {meta['use']}")
        sys.exit(0)

    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    run(sets, Path(args.data_dir), args.force, args.every)


if __name__ == "__main__":
    main()
