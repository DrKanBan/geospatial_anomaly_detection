# -*- coding: utf-8 -*-
"""alert_engine.py — Claude-powered deforestation alerts. Spyder: F5"""
import sys, csv, datetime
from pathlib import Path
from typing import List, Dict
from dataclasses import asdict
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from anomaly_detector import TileReport, DeforestationPatch

_ICONS = {"none":"⚪","minor":"🟢","moderate":"🟡","severe":"🟠","critical":"🔴"}

def summarise_with_claude(rpt):
    if not config.ANTHROPIC_API_KEY: return _template(rpt)
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        patches_txt = ""
        for i, p in enumerate(rpt.patches[:5], 1):
            patches_txt += f"  Patch {i}: {p.area_hectares:.3f} ha, severity={p.severity}\n"
        prompt = f"""You are a forest-monitoring analyst. Write a 3-5 sentence
deforestation alert for an environmental dashboard.
TILE: {rpt.tile_id}  IMAGE: {rpt.img_h}x{rpt.img_w} px
DEFORESTATION: {rpt.deforestation_pct:.2f}% ({rpt.deforested_pixels:,} px)
AREA LOST: {rpt.area_lost_ha:.3f} ha   PATCHES: {rpt.num_patches}
SEVERITY: {rpt.severity}
Top patches:\n{patches_txt or '  None above threshold'}
{'GT F1: ' + str(rpt.f1) if rpt.gt_available else ''}
Write the alert (no preamble)."""
        msg = client.messages.create(model=config.CLAUDE_MODEL, max_tokens=300,
                                      messages=[{"role":"user","content":prompt}])
        return msg.content[0].text.strip()
    except Exception as e:
        print(f"    [WARN] Claude: {e}"); return _template(rpt)

def _template(rpt):
    sev = {"none":"No","minor":"Minor","moderate":"Moderate",
           "severe":"Significant","critical":"Critical"}.get(rpt.severity,"")
    top = ""
    if rpt.patches:
        p = rpt.patches[0]
        top = f" Largest patch: ~{p.area_hectares:.3f} ha ({p.severity})."
    return (f"{sev} deforestation detected in tile {rpt.tile_id}. "
            f"~{rpt.area_lost_ha:.3f} ha of forest loss across "
            f"{rpt.num_patches} patch(es), {rpt.deforestation_pct:.2f}% of area.{top} "
            f"Severity: {rpt.severity.upper()}.")

def print_alert(rpt, summary):
    icon = _ICONS.get(rpt.severity, "⚪")
    print("\n╔"+"═"*68+"╗")
    print(f"║  {icon}  DEFORESTATION ALERT — {rpt.tile_id}".ljust(69)+"║")
    print("╠"+"═"*68+"╣")
    print(f"║  Area Lost : {rpt.area_lost_ha:.3f} ha".ljust(69)+"║")
    print(f"║  Patches   : {rpt.num_patches}".ljust(69)+"║")
    print(f"║  Severity  : {rpt.severity.upper()}".ljust(69)+"║")
    if rpt.gt_available:
        print(f"║  Accuracy  : P={rpt.precision:.2f} R={rpt.recall:.2f} F1={rpt.f1:.2f}".ljust(69)+"║")
    print("╠"+"═"*68+"╣")
    words, line = summary.split(), ""
    for w in words:
        if len(line)+len(w)+1>64: print(f"║  {line}".ljust(69)+"║"); line=w
        else: line=f"{line} {w}" if line else w
    if line: print(f"║  {line}".ljust(69)+"║")
    print("╚"+"═"*68+"╝")

def log_to_csv(rpt, summary):
    exists = config.ALERTS_CSV.exists()
    with open(config.ALERTS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["timestamp","tile_id","deforestation_pct","area_lost_ha",
                        "num_patches","severity","precision","recall","f1","summary"])
        w.writerow([datetime.datetime.now().isoformat(), rpt.tile_id,
                    rpt.deforestation_pct, rpt.area_lost_ha, rpt.num_patches,
                    rpt.severity, rpt.precision, rpt.recall, rpt.f1,
                    summary.replace("\n"," ")])

def generate_alerts(reports, use_claude=True):
    alerts = []
    for rpt in reports:
        summary = (summarise_with_claude(rpt) if use_claude and config.ANTHROPIC_API_KEY
                   else _template(rpt))
        rpt.summary = summary
        if rpt.severity != "none":
            print_alert(rpt, summary)
        log_to_csv(rpt, summary)
        alerts.append({"report": rpt, "summary": summary})
    return alerts

if __name__ == "__main__":
    dummy = TileReport(tile_id="test_001", source_file="test.png",
        img_h=256, img_w=256, total_pixels=65536,
        deforested_pixels=3000, deforestation_pct=4.58,
        area_lost_ha=7.5, num_patches=5,
        patches=[DeforestationPatch(1,2000,5.0,128,128,(50,200,60,200),0.8,0.95,"severe")],
        severity="severe", gt_available=True, gt_deforested_px=2800,
        precision=0.75, recall=0.70, f1=0.72, iou=0.57)
    s = summarise_with_claude(dummy); print_alert(dummy, s)
