# 🌲 Deforestation Detection with Change Mapping

**Capstone — Agentic AI for Anomalous Event Detection in Earth Imagery**

Detects deforested/cleared areas in aerial forest imagery using vegetation-index analysis, classifies severity by estimated hectares, and delivers AI-powered alerts through a Streamlit dashboard.

## Dataset

**Forest Aerial Images for Segmentation** — Kaggle: `quadeer15sh/augmented-forest-segmentation`

- Aerial RGB images with binary segmentation masks (forest vs cleared)
- Small, lightweight PNG files (~200 MB total)
- No GPU required — runs on any laptop in seconds

## Setup

```bash
pip install -r requirements.txt
```

Extract the Kaggle zip into `data/forest_segmentation/`. The auto-discovery handles any subfolder structure.

Optional: `export ANTHROPIC_API_KEY="sk-ant-…"`

## Run

1. **Spyder:** Open `run_analysis.py` → **F5** (processes all tiles in ~1-2 minutes)
2. **Dashboard:** `streamlit run dashboard.py`

## How It Works

1. Load aerial RGB image + binary ground-truth mask
2. Compute **Excess Green Index**: ExG = 2G - R - B (normalized)
3. Invert to get **deforestation signal** (low vegetation = potential clearcut)
4. **Adaptive threshold**: flag pixels where signal > μ + 2.0σ
5. **Connected-component clustering**: group contiguous clearcut pixels, discard < 25 px
6. **Severity classification** by estimated hectares: minor < 0.1 < moderate < 0.5 < severe < 2 < critical
7. **Claude API** generates natural-language alert summaries
8. **Evaluate** against ground-truth masks: Precision, Recall, F1, IoU
9. **Dashboard**: severity charts, tile inspector, alert feed, patch table, accuracy scatter
