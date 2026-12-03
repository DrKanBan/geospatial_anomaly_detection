# -*- coding: utf-8 -*-
"""config.py — Central configuration for Deforestation Detection."""
import os, pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR     = PROJECT_ROOT / "data"
DATASET_DIR  = DATA_DIR / "forest_segmentation" / "Forest Segmented" / "Forest Segmented"

OUTPUT_DIR   = PROJECT_ROOT / "output"
MAPS_DIR     = OUTPUT_DIR / "detection_maps"
ALERTS_CSV   = OUTPUT_DIR / "alerts.csv"
ALERTS_JSON  = OUTPUT_DIR / "alerts.json"

KAGGLE_SLUG  = "quadeer15sh/augmented-forest-segmentation"

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL      = "claude-sonnet-5-5"

# Detection thresholds
SIGMA_K         = 2.0       # Adaptive threshold: μ + k·σ
MIN_CLUSTER_PX  = 25        # Min deforestation patch size
PIXEL_AREA_HA   = 0.0025    # ~5m resolution aerial → 25m² = 0.0025 ha

# Severity by hectares lost
SEV_MINOR    = 0.1
SEV_MODERATE = 0.5
SEV_SEVERE   = 2.0

STUDY_AREA = {
    "name": "Forest Aerial Survey",
    "source": "Augmented Forest Segmentation Dataset",
    "sensor": "Aerial RGB",
    "resolution": "~5m",
}

DASH_TITLE  = "Deforestation Detection Dashboard"
DASH_LAYOUT = "wide"
DASH_ICON   = "🌲"

for _d in (DATA_DIR, OUTPUT_DIR, MAPS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"DATASET_DIR  : {DATASET_DIR}  (exists={DATASET_DIR.exists()})")
    print(f"CLAUDE KEY   : {'SET' if ANTHROPIC_API_KEY else 'NOT SET'}")
