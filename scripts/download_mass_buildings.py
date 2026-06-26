"""Download Massachusetts Buildings Dataset from Mnih's URL."""
import os, sys, re, urllib.request, concurrent.futures
from pathlib import Path

ROOT = "https://www.cs.toronto.edu/~vmnih/data/mass_buildings"
DEST = Path(__file__).resolve().parent.parent / "datasets" / "mass_buildings"

SPLITS = ["train", "val", "test"]
KINDS = ["sat", "map"]
REMOTE_SPLIT = {"train": "train", "val": "valid", "test": "test"}

def list_files(split, kind):
    url = f"{ROOT}/{REMOTE_SPLIT[split]}/{kind}/"
    with urllib.request.urlopen(url, timeout=30) as r:
        html = r.read().decode("utf-8", errors="ignore")
    hrefs = re.findall(r'href="([^"]+\.(?:tif|tiff|TIF|TIFF))"', html)
    # absolute -> name only
    return [h.rsplit("/", 1)[-1] for h in hrefs if "//" in h]

def download_one(url, path):
    if path.exists() and path.stat().st_size > 1024:
        return path, "skip"
    try:
        urllib.request.urlretrieve(url, path)
        return path, "ok"
    except Exception as e:
        return path, f"err:{e}"

def main():
    for split in SPLITS:
        for kind in KINDS:
            dst = DEST / split / kind
            dst.mkdir(parents=True, exist_ok=True)
            names = list_files(split, kind)
            print(f"[{split}/{kind}] {len(names)} files")
            tasks = [(f"{ROOT}/{REMOTE_SPLIT[split]}/{kind}/{n}", dst / n) for n in names]
            ok = 0; sk = 0; err = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for path, status in ex.map(lambda t: download_one(*t), tasks):
                    if status == "ok":   ok += 1
                    elif status == "skip": sk += 1
                    else: err += 1; print(f"  ERR {path.name}: {status}")
            print(f"  ok={ok} skip={sk} err={err}")

if __name__ == "__main__":
    main()
