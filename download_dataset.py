# -*- coding: utf-8 -*-
"""download_dataset.py — Download forest segmentation dataset. Spyder: F5"""
import sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

def download():
    kj = Path.home() / ".kaggle" / "kaggle.json"
    if not kj.exists():
        print("ERROR: ~/.kaggle/kaggle.json not found.")
        print("  https://www.kaggle.com/settings → Create New Token"); return
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    print(f"  Downloading {config.KAGGLE_SLUG}…")
    api.dataset_download_files(config.KAGGLE_SLUG,
                               path=str(config.DATA_DIR), unzip=False)
    for zf in sorted(config.DATA_DIR.glob("*.zip")):
        print(f"  Extracting {zf.name}…")
        with zipfile.ZipFile(zf, "r") as z:
            z.extractall(config.DATASET_DIR)
    n = sum(1 for _ in config.DATASET_DIR.rglob("*.png"))
    print(f"  Done — {n} PNG files extracted.")

if __name__ == "__main__":
    pngs = list(config.DATASET_DIR.rglob("*.png")) if config.DATASET_DIR.exists() else []
    if pngs:
        print(f"  Dataset exists — {len(pngs)} PNG files.")
    else:
        download()
