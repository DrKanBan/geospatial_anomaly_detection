# -*- coding: utf-8 -*-
"""
anomaly_detector.py — Deforestation detection from aerial forest imagery.

Pipeline per tile:
  1. Load RGB aerial image + binary ground-truth mask
  2. Compute vegetation index (Excess Green)
  3. Detect low-vegetation patches → deforestation candidates
  4. Compare against ground-truth mask (forest vs cleared)
  5. Cluster, classify severity by estimated area, save visuals

Run in Spyder: F5
"""

import os, sys, glob, json, warnings
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Optional, Dict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


# ═══════════════════════════════════════════════════════════════════════
#  Data Structures
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DeforestationPatch:
    patch_id:       int
    pixel_count:    int
    area_hectares:  float
    centroid_row:   float
    centroid_col:   float
    bbox:           Tuple[int, int, int, int]
    mean_intensity: float
    max_intensity:  float
    severity:       str   # minor / moderate / severe / critical


@dataclass
class TileReport:
    tile_id:            str
    source_file:        str
    img_h:              int = 0
    img_w:              int = 0
    total_pixels:       int = 0
    deforested_pixels:  int = 0
    deforestation_pct:  float = 0.0
    area_lost_ha:       float = 0.0
    num_patches:        int = 0
    patches:            List[DeforestationPatch] = field(default_factory=list)
    severity:           str = "none"
    gt_available:       bool = False
    gt_deforested_px:   int = 0
    precision:          float = 0.0
    recall:             float = 0.0
    f1:                 float = 0.0
    iou:                float = 0.0
    summary:            str = ""


# ═══════════════════════════════════════════════════════════════════════
#  Dataset Discovery  (auto-finds images/masks in any layout)
# ═══════════════════════════════════════════════════════════════════════

def discover_dataset() -> List[Dict]:
    """
    Scan DATASET_DIR for image+mask pairs.
    Handles: images/+masks/, Forest Segmented/, flat naming, etc.
    """
    root = config.DATASET_DIR
    if not root.exists():
        print(f"  ERROR: {root} not found."); return []

    pairs = []

    # Strategy 1: find dirs named "images" (or "image") + "masks" (or "mask")
    for img_dir in sorted(root.rglob("*")):
        if not img_dir.is_dir():
            continue
        if img_dir.name.lower() not in ("images", "image"):
            continue
        # Look for sibling "masks" dir
        for mask_name in ("masks", "mask", "Masks", "labels", "Labels"):
            mask_dir = img_dir.parent / mask_name
            if mask_dir.is_dir():
                imgs = {}
                for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif"):
                    for p in img_dir.glob(ext):
                        imgs[p.stem] = p
                masks = {}
                for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif"):
                    for p in mask_dir.glob(ext):
                        masks[p.stem] = p

                for stem in sorted(imgs.keys()):
                    mask_stem = stem.replace("_sat_", "_mask_")
                    matched = stem if stem in masks else mask_stem if mask_stem in masks else None
                    if matched:
                        pairs.append({
                            "image": str(imgs[stem]),
                            "mask": str(masks[matched]),
                            "tile_id": stem,
                        })
                break  # found matching mask dir

    # Strategy 2: flat folder with _image/_mask naming
    if not pairs:
        for img_path in sorted(root.rglob("*.png")):
            name = img_path.stem.lower()
            if "mask" in name or "label" in name:
                continue
            for suffix in ("_mask", "_label", "_gt"):
                candidate = img_path.parent / f"{img_path.stem}{suffix}{img_path.suffix}"
                if candidate.exists():
                    pairs.append({
                        "image": str(img_path),
                        "mask": str(candidate),
                        "tile_id": img_path.stem,
                    })
                    break

    # Strategy 3: two equal-size sibling folders
    if not pairs:
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            subs = sorted([s for s in d.iterdir() if s.is_dir()])
            if len(subs) >= 2:
                f1 = sorted(subs[0].glob("*.png"))
                f2 = sorted(subs[1].glob("*.png"))
                if not f1:
                    f1 = sorted(subs[0].glob("*.jpg"))
                    f2 = sorted(subs[1].glob("*.jpg"))
                if len(f1) == len(f2) and f1:
                    for a, b in zip(f1, f2):
                        pairs.append({
                            "image": str(a),
                            "mask": str(b),
                            "tile_id": a.stem,
                        })

    print(f"  Discovered {len(pairs)} image-mask pairs.")
    if pairs:
        print(f"    Example: {Path(pairs[0]['image']).name} ↔ {Path(pairs[0]['mask']).name}")
    return pairs


# ═══════════════════════════════════════════════════════════════════════
#  Image Processing
# ═══════════════════════════════════════════════════════════════════════

def load_image(path: str) -> np.ndarray:
    return np.array(Image.open(path)).astype(np.float32)


def compute_greenness(img: np.ndarray) -> np.ndarray:
    """Excess Green Index from RGB: ExG = 2G - R - B (normalized)."""
    if img.ndim == 2:
        return img / max(img.max(), 1)
    if img.shape[2] >= 3:
        total = img[:, :, 0] + img[:, :, 1] + img[:, :, 2] + 1e-8
        r, g, b = img[:, :, 0]/total, img[:, :, 1]/total, img[:, :, 2]/total
        return (2 * g - r - b).astype(np.float32)
    return img[:, :, 0] / max(img[:, :, 0].max(), 1)


def load_mask(path: str) -> np.ndarray:
    """Load mask as binary: 1 = deforested/cleared, 0 = forest."""
    raw = np.array(Image.open(path).convert("L")).astype(np.float32)
    # Convention: white (255) could mean forest OR cleared depending on dataset.
    # We'll auto-detect: if >50% of pixels are white, white=forest, so invert.
    binary = (raw > 127).astype(np.uint8)
    # If most pixels are "positive", that's likely forest, not clearcuts.
    # Deforestation masks should have MINORITY as cleared areas.
    if binary.mean() > 0.7:
        binary = 1 - binary  # Invert: now 1 = cleared (non-forest)
    return binary


# ═══════════════════════════════════════════════════════════════════════
#  Detection
# ═══════════════════════════════════════════════════════════════════════

def detect_deforestation(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect low-vegetation (deforested) patches from an RGB aerial image.
    Returns (magnitude_map, binary_prediction).
    """
    green = compute_greenness(image)

    # Normalize to [0,1]
    lo, hi = np.percentile(green, [2, 98])
    if hi - lo > 0:
        green_norm = np.clip((green - lo) / (hi - lo), 0, 1)
    else:
        green_norm = np.zeros_like(green)

    # Deforestation signal = inverse greenness (low green = clearcut)
    magnitude = (1.0 - green_norm).astype(np.float32)

    # Adaptive threshold
    mu, sigma = magnitude.mean(), magnitude.std()
    threshold = mu + config.SIGMA_K * sigma
    prediction = (magnitude > threshold).astype(np.uint8)

    return magnitude, prediction


def extract_patches(mask, magnitude, min_px=None):
    if min_px is None:
        min_px = config.MIN_CLUSTER_PX
    labelled, n = ndimage.label(mask)
    patches = []
    for pid in range(1, n + 1):
        coords = np.argwhere(labelled == pid)
        npx = coords.shape[0]
        if npx < min_px:
            continue
        rows, cols = coords[:, 0], coords[:, 1]
        mags = magnitude[rows, cols]
        area = npx * config.PIXEL_AREA_HA

        if area >= config.SEV_SEVERE:     sev = "critical"
        elif area >= config.SEV_MODERATE:  sev = "severe"
        elif area >= config.SEV_MINOR:     sev = "moderate"
        else:                              sev = "minor"

        patches.append(DeforestationPatch(
            patch_id=pid, pixel_count=npx,
            area_hectares=round(area, 4),
            centroid_row=float(rows.mean()),
            centroid_col=float(cols.mean()),
            bbox=(int(rows.min()), int(rows.max()),
                  int(cols.min()), int(cols.max())),
            mean_intensity=float(mags.mean()),
            max_intensity=float(mags.max()),
            severity=sev,
        ))
    patches.sort(key=lambda p: p.pixel_count, reverse=True)
    return patches


def classify_severity(area_ha, n_patches):
    if area_ha >= config.SEV_SEVERE or n_patches >= 15:  return "critical"
    if area_ha >= config.SEV_MODERATE or n_patches >= 8:  return "severe"
    if area_ha >= config.SEV_MINOR or n_patches >= 3:     return "moderate"
    if n_patches > 0: return "minor"
    return "none"


def evaluate_vs_gt(prediction, gt):
    h = min(prediction.shape[0], gt.shape[0])
    w = min(prediction.shape[1], gt.shape[1])
    p, g = prediction[:h, :w], gt[:h, :w]
    tp = int(np.logical_and(p == 1, g == 1).sum())
    fp = int(np.logical_and(p == 1, g == 0).sum())
    fn = int(np.logical_and(p == 0, g == 1).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec  = tp / (tp + fn) if (tp + fn) else 0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    iou  = tp / (tp + fp + fn) if (tp + fp + fn) else 0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "iou": round(iou, 4),
            "gt_deforested_px": int(g.sum())}


# ═══════════════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════════════

def save_visuals(tile_id, image, magnitude, prediction, gt_mask):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    safe = tile_id.replace("/", "_").replace("\\", "_")
    out = config.MAPS_DIR / safe
    out.mkdir(parents=True, exist_ok=True)

    h, w = magnitude.shape[:2]

    # Display image
    if image.ndim == 3 and image.shape[2] >= 3:
        disp = image[:h, :w, :3].copy()
        for c in range(3):
            lo, hi = np.percentile(disp[:, :, c], [1, 99])
            disp[:, :, c] = np.clip((disp[:, :, c] - lo) / max(hi - lo, 1), 0, 1)
    else:
        disp = np.stack([image[:h, :w] / max(image.max(), 1)] * 3, axis=-1)

    # 1. Source
    plt.imsave(str(out / "source.png"), np.clip(disp, 0, 1))

    # 2. Vegetation heatmap
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(magnitude[:h, :w], cmap="RdYlGn_r")
    ax.set_title("Deforestation Signal (Low Vegetation)"); ax.axis("off")
    fig.savefig(str(out / "magnitude.png"), bbox_inches="tight", dpi=120); plt.close()

    # 3. Overlay
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.clip(disp, 0, 1))
    masked = np.ma.masked_where(prediction[:h, :w] == 0, prediction[:h, :w])
    ax.imshow(masked, cmap="Reds", alpha=0.6, vmin=0, vmax=1)
    ax.set_title("Detected Deforestation"); ax.axis("off")
    fig.savefig(str(out / "overlay.png"), bbox_inches="tight", dpi=120); plt.close()

    # 4. GT comparison
    if gt_mask is not None:
        gh, gw = gt_mask.shape[:2]
        mh, mw = min(gh, h), min(gw, w)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(gt_mask[:mh, :mw], cmap="Reds")
        axes[0].set_title("Ground Truth"); axes[0].axis("off")
        axes[1].imshow(prediction[:mh, :mw], cmap="Reds")
        axes[1].set_title("Predicted"); axes[1].axis("off")
        comp = np.zeros((mh, mw, 3), dtype=np.float32)
        pr, gt = prediction[:mh, :mw], gt_mask[:mh, :mw]
        comp[..., 1] = np.logical_and(pr == 1, gt == 1).astype(np.float32)
        comp[..., 0] = np.logical_and(pr == 1, gt == 0).astype(np.float32)
        comp[..., 2] = np.logical_and(pr == 0, gt == 1).astype(np.float32)
        axes[2].imshow(comp)
        axes[2].set_title("TP(green) / FP(red) / FN(blue)"); axes[2].axis("off")
        fig.suptitle(f"{safe} — Accuracy")
        fig.savefig(str(out / "gt_comparison.png"), bbox_inches="tight", dpi=120)
        plt.close()


# ═══════════════════════════════════════════════════════════════════════
#  Per-Tile Analysis
# ═══════════════════════════════════════════════════════════════════════

def analyse_tile(pair, save_vis=True):
    try:
        image = load_image(pair["image"])
    except Exception as e:
        print(f"SKIP ({e})"); return None

    gt_mask = None
    try:
        gt_mask = load_mask(pair["mask"])
    except:
        pass

    magnitude, prediction = detect_deforestation(image)
    patches = extract_patches(prediction, magnitude)

    h, w = magnitude.shape
    total = h * w
    defo_px = int(prediction.sum())
    defo_pct = 100.0 * defo_px / total if total else 0
    area_ha = defo_px * config.PIXEL_AREA_HA
    sev = classify_severity(area_ha, len(patches))

    metrics = evaluate_vs_gt(prediction, gt_mask) if gt_mask is not None else {}

    rpt = TileReport(
        tile_id=pair["tile_id"], source_file=os.path.basename(pair["image"]),
        img_h=h, img_w=w, total_pixels=total,
        deforested_pixels=defo_px, deforestation_pct=round(defo_pct, 4),
        area_lost_ha=round(area_ha, 4), num_patches=len(patches),
        patches=patches, severity=sev,
        gt_available=gt_mask is not None,
        gt_deforested_px=metrics.get("gt_deforested_px", 0),
        precision=metrics.get("precision", 0),
        recall=metrics.get("recall", 0),
        f1=metrics.get("f1", 0),
        iou=metrics.get("iou", 0),
    )

    if save_vis:
        save_visuals(pair["tile_id"], image, magnitude, prediction, gt_mask)
    return rpt


# ═══════════════════════════════════════════════════════════════════════
#  Batch Run
# ═══════════════════════════════════════════════════════════════════════

def analyse_all(max_tiles=0):
    pairs = discover_dataset()
    if not pairs:
        return []
    if max_tiles > 0:
        pairs = pairs[:max_tiles]

    print(f"\n  Processing {len(pairs)} tile(s)…\n")
    reports = []
    icons = {"none": "⚪", "minor": "🟢", "moderate": "🟡",
             "severe": "🟠", "critical": "🔴"}

    for i, pair in enumerate(pairs, 1):
        print(f"  [{i:>4}/{len(pairs)}]  {pair['tile_id']} … ", end="", flush=True)
        rpt = analyse_tile(pair)
        if rpt is None:
            continue
        reports.append(rpt)
        icon = icons.get(rpt.severity, "⚪")
        gt_str = f"  F1={rpt.f1:.2f}" if rpt.gt_available else ""
        print(f"{icon}  {rpt.deforestation_pct:5.2f}%  "
              f"{rpt.area_lost_ha:.2f}ha  "
              f"{rpt.num_patches:>3} patches  "
              f"[{rpt.severity.upper()}]{gt_str}")

    print(f"\n  Done — {len(reports)} tile(s).")
    return reports


def reports_to_df(reports):
    import pandas as pd
    rows = []
    for r in reports:
        d = asdict(r); d.pop("patches")
        d["top_patch_ha"] = r.patches[0].area_hectares if r.patches else 0
        rows.append(d)
    return pd.DataFrame(rows)


def save_reports(reports):
    import pandas as pd
    df = reports_to_df(reports)
    df.to_csv(str(config.ALERTS_CSV), index=False)
    print(f"  Saved CSV  → {config.ALERTS_CSV}")
    records = []
    for r in reports:
        d = asdict(r)
        d["patches"] = [asdict(p) for p in r.patches]
        records.append(d)
    config.ALERTS_JSON.write_text(json.dumps(records, indent=2))
    print(f"  Saved JSON → {config.ALERTS_JSON}")
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("  DEFORESTATION DETECTOR — Batch Mode")
    print("=" * 60)
    reports = analyse_all()
    if reports:
        df = save_reports(reports)
        cols = ["tile_id", "deforestation_pct", "area_lost_ha",
                "num_patches", "severity"]
        if any(r.gt_available for r in reports):
            cols.append("f1")
        print("\n  Summary:")
        print(df[cols].head(20).to_string(index=False))
