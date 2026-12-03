# -*- coding: utf-8 -*-
"""run_analysis.py — Main deforestation pipeline. Spyder: F5"""
import sys, time, json
from pathlib import Path
from dataclasses import asdict
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from anomaly_detector import analyse_all, save_reports
from alert_engine import generate_alerts

def main():
    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║         DEFORESTATION  DETECTION  PIPELINE                  ║")
    print("║         Forest Aerial Segmentation Dataset                  ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    pngs = list(config.DATASET_DIR.rglob("*.png")) if config.DATASET_DIR.exists() else []
    jpgs = list(config.DATASET_DIR.rglob("*.jpg")) if config.DATASET_DIR.exists() else []
    n = len(pngs) + len(jpgs)
    if n == 0:
        print("  Dataset not found — attempting download…")
        try:
            from download_dataset import download; download()
        except Exception as e:
            print(f"  Download failed: {e}")
            print("  Extract the Kaggle zip into data/forest_segmentation/")
            sys.exit(1)
    else:
        print(f"  ✓ Dataset present — {n} image files")

    print("\n" + "─" * 60)
    print("  PHASE 1:  DEFORESTATION DETECTION")
    print("─" * 60)
    t0 = time.time()
    reports = analyse_all(max_tiles=50)
    print(f"\n  Detection finished in {time.time()-t0:.1f}s")

    if not reports:
        print("  No reports. Check dataset structure."); sys.exit(1)

    print("\n" + "─" * 60)
    print("  PHASE 2:  SAVING RESULTS")
    print("─" * 60)
    df = save_reports(reports)

    print("\n" + "─" * 60)
    print("  PHASE 3:  ALERT GENERATION")
    print("─" * 60)
    has_key = bool(config.ANTHROPIC_API_KEY)
    if has_key: print("  Claude API → AI summaries.\n")
    else: print("  No ANTHROPIC_API_KEY → template summaries.\n")
    alerts = generate_alerts(reports, use_claude=has_key)

    # Save summaries to JSON
    records = []
    for a in alerts:
        rpt = a["report"]; d = asdict(rpt)
        d["patches"] = [asdict(p) for p in rpt.patches]
        records.append(d)
    config.ALERTS_JSON.write_text(json.dumps(records, indent=2))

    total_ha = sum(r.area_lost_ha for r in reports)
    n_sev = sum(1 for r in reports if r.severity in ("severe","critical"))
    avg_f1 = 0
    gt_reports = [r for r in reports if r.gt_available]
    if gt_reports:
        avg_f1 = sum(r.f1 for r in gt_reports) / len(gt_reports)

    print(f"\n╔══════════════════════════════════════════════════════════════╗")
    print(f"║                  PIPELINE COMPLETE                          ║")
    print(f"╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Tiles analysed    : {len(reports):<38}║")
    print(f"║  Total forest loss : {total_ha:.3f} ha{'':<30}║")
    print(f"║  Severe/Critical   : {n_sev:<38}║")
    if gt_reports:
        print(f"║  Avg F1 Score      : {avg_f1:.3f}{'':<35}║")
    print(f"║  Detection maps    : output/detection_maps/{'':<17}║")
    print(f"╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Next: streamlit run dashboard.py                           ║")
    print(f"╚══════════════════════════════════════════════════════════════╝")

if __name__ == "__main__":
    main()
