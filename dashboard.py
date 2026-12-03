# -*- coding: utf-8 -*-
"""dashboard.py — Deforestation Detection Dashboard. Launch: streamlit run dashboard.py"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

st.set_page_config(page_title=config.DASH_TITLE, layout=config.DASH_LAYOUT, page_icon=config.DASH_ICON)
st.markdown("""<style>
.alert-critical{background:#fdf2f2;border-left:5px solid #e87171;padding:14px;border-radius:8px;margin-bottom:10px;color:#4a2020}
.alert-severe{background:#fef8f0;border-left:5px solid #f0a050;padding:14px;border-radius:8px;margin-bottom:10px;color:#4a3020}
.alert-moderate{background:#fdfce8;border-left:5px solid #d4b040;padding:14px;border-radius:8px;margin-bottom:10px;color:#3a3520}
.alert-minor{background:#f2faf5;border-left:5px solid #5aab70;padding:14px;border-radius:8px;margin-bottom:10px;color:#1a3a20}
.alert-none{background:#f4f5f7;border-left:5px solid #a0a8b8;padding:14px;border-radius:8px;margin-bottom:10px;color:#2a2a3a}
</style>""", unsafe_allow_html=True)

COLOR = {"none":"#94a3b8","minor":"#16a34a","moderate":"#ca8a04","severe":"#ea580c","critical":"#dc2626"}
ICONS = {"none":"⚪","minor":"🟢","moderate":"🟡","severe":"🟠","critical":"🔴"}

@st.cache_data
def load_data():
    if config.ALERTS_JSON.exists(): return json.loads(config.ALERTS_JSON.read_text())
    return []
@st.cache_data
def load_csv():
    return pd.read_csv(str(config.ALERTS_CSV)) if config.ALERTS_CSV.exists() else pd.DataFrame()

def _img(tid, kind):
    safe = tid.replace("/","_").replace("\\","_")
    p = config.MAPS_DIR / safe / f"{kind}.png"
    return str(p) if p.exists() else ""

def sidebar(data):
    st.sidebar.title("🌲 Filters")
    if not data: st.sidebar.warning("Run run_analysis.py first."); return []
    levels = sorted({d.get("severity","none") for d in data})
    sel = st.sidebar.multiselect("Severity", levels, default=levels)
    mx = max((d.get("area_lost_ha",0) for d in data), default=1)
    rng = st.sidebar.slider("Hectares Lost", 0.0, float(mx)+0.1, (0.0, float(mx)+0.1), 0.01)
    out = [d for d in data if d.get("severity") in sel
           and rng[0] <= d.get("area_lost_ha",0) <= rng[1]]
    st.sidebar.markdown(f"**{len(out)}/{len(data)} tiles**")
    return out

def main():
    st.title("🌲 Deforestation Detection Dashboard")
    st.caption(f"{config.STUDY_AREA['source']} · {config.STUDY_AREA['sensor']} · "
               "Vegetation-Index Analysis · Claude AI Alerts")

    all_data = load_data(); csv_df = load_csv()
    filtered = sidebar(all_data)
    if not filtered and all_data: filtered = all_data
    if not filtered: st.warning("No data."); return

    # KPIs
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Tiles", len(filtered))
    c2.metric("Total Loss", f"{sum(d.get('area_lost_ha',0) for d in filtered):.3f} ha")
    c3.metric("Avg Deforestation", f"{np.mean([d.get('deforestation_pct',0) for d in filtered]):.2f}%")
    c4.metric("Severe/Critical", sum(1 for d in filtered if d.get("severity") in ("severe","critical")))
    gt = [d.get("f1",0) for d in filtered if d.get("gt_available")]
    c5.metric("Avg F1", f"{np.mean(gt):.3f}" if gt else "N/A")
    st.markdown("---")

    # Problem Statement
    st.subheader("📋 Problem Statement")
    st.markdown("""
    <div style="background: linear-gradient(135deg, #1a3a1a 0%, #2d5a2d 100%);
                border-left: 5px solid #4ade80; padding: 20px 24px;
                border-radius: 8px; color: #e8f5e8; margin-bottom: 16px;">
        <p style="font-size: 16px; line-height: 1.7; margin: 0;">
        Earth observation satellites generate terabytes of imagery daily, yet the vast
        majority of this data goes unexamined. <strong>Deforestation</strong> — illegal logging,
        agricultural clearing, and urban encroachment — unfolds across remote forested
        regions where human monitoring is impractical. Environmental agencies face a
        persistent gap between <em>data availability</em> and <em>actionable intelligence</em>.
        </p>
    </div>
    <div style="background: linear-gradient(135deg, #1a2a3a 0%, #2a3f55 100%);
                border-left: 5px solid #60a5fa; padding: 20px 24px;
                border-radius: 8px; color: #e0eeff; margin-bottom: 16px;">
        <p style="font-size: 16px; line-height: 1.7; margin: 0;">
        Apply AI against satellite imagery to detect anomalies in geospatial imagery
        across <strong>5 practical use cases</strong>:
        </p>
        <ul style="font-size: 15px; line-height: 2.0; margin: 10px 0 10px 8px; padding-left: 16px;">
            <li>🌊 <strong>Flood Detection</strong></li>
            <li>🌲 <strong>Deforestation Mapping</strong></li>
            <li>🌾 <strong>Crop & Drought Stress Detection</strong></li>
            <li>🏗️ <strong>Road & Infrastructure Development</strong></li>
            <li>🚢 <strong>Anomalous Vessel Movement Detection</strong></li>
        </ul>
        <p style="font-size: 15px; line-height: 1.7; margin: 8px 0 0 0;">
        For the purposes of helping environmental agencies and governments detect
        these anomalous events — to take action to stop harm to the environment
        and to prepare for and respond to natural disasters. The implementation of
        <strong>Agentic AI</strong> has the potential to significantly augment what
        has previously been done only manually by humans.
        </p>
    </div>
    <div style="background: linear-gradient(135deg, #2a1a3a 0%, #3d2a55 100%);
                border-left: 5px solid #a78bfa; padding: 20px 24px;
                border-radius: 8px; color: #ede0ff; margin-bottom: 16px;">
        <p style="font-size: 16px; line-height: 1.7; margin: 0;">
        This system addresses that gap by analyzing aerial forest imagery using
        vegetation-index analysis, detecting cleared patches through adaptive
        thresholding and connected-component clustering, classifying deforestation
        severity by estimated hectares lost, and delivering AI-summarized alerts
        through this interactive dashboard.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Charts
    cl, cr = st.columns(2)
    with cl:
        st.subheader("📊 Severity Distribution")
        counts = {}
        for d in filtered: counts[d.get("severity","none")] = counts.get(d.get("severity","none"),0)+1
        fig = px.pie(names=list(counts.keys()), values=list(counts.values()),
                     color=list(counts.keys()), color_discrete_map=COLOR, height=350)
        st.plotly_chart(fig, use_container_width=True)
    with cr:
        st.subheader("🌳 Top Tiles by Hectares Lost")
        df = pd.DataFrame(filtered).sort_values("area_lost_ha", ascending=True)
        if len(df) > 30: df = df.tail(30)
        fig = px.bar(df, y="tile_id", x="area_lost_ha", orientation="h",
                     color="severity", color_discrete_map=COLOR,
                     labels={"area_lost_ha":"Hectares","tile_id":""},
                     height=max(350, len(df)*20))
        fig.update_layout(yaxis_categoryorder="total ascending", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")

    # Tile viewer
    st.subheader("🔍 Tile Inspection")
    names = [d["tile_id"] for d in filtered]
    sel = st.selectbox("Select Tile", names)
    rpt = next((d for d in filtered if d["tile_id"]==sel), None)
    if rpt:
        mc = st.columns(5)
        mc[0].markdown(f"**Tile:** {rpt['tile_id']}")
        mc[1].markdown(f"**Deforestation:** {rpt.get('deforestation_pct',0):.2f}%")
        mc[2].markdown(f"**Area:** {rpt.get('area_lost_ha',0):.3f} ha")
        mc[3].markdown(f"**Patches:** {rpt.get('num_patches',0)}")
        mc[4].markdown(f"**Severity:** {ICONS.get(rpt.get('severity'),'⚪')} {rpt.get('severity','').upper()}")

        imgs = [("source","Source Image"), ("magnitude","Deforestation Signal"), ("overlay","Detected Clearcuts")]
        cols = st.columns(3)
        for col,(k,label) in zip(cols, imgs):
            p = _img(sel, k)
            if p: col.image(p, caption=label, use_container_width=True)
            else: col.info(f"{label}: N/A")

        gt_path = _img(sel, "gt_comparison")
        if gt_path:
            st.markdown("**Ground Truth vs Predicted  (green=TP · red=FP · blue=FN)**")
            st.image(gt_path, use_container_width=True)
            gc = st.columns(4)
            gc[0].metric("Precision", f"{rpt.get('precision',0):.3f}")
            gc[1].metric("Recall", f"{rpt.get('recall',0):.3f}")
            gc[2].metric("F1", f"{rpt.get('f1',0):.3f}")
            gc[3].metric("IoU", f"{rpt.get('iou',0):.3f}")
    st.markdown("---")

    # Alert feed + patch table
    fl, fr = st.columns(2)
    with fl:
        st.subheader("📢 Alert Feed")
        if not csv_df.empty:
            visible = {d["tile_id"] for d in filtered}
            feed = csv_df[csv_df["tile_id"].isin(visible)].copy() if "tile_id" in csv_df.columns else csv_df
            order = {"critical":0,"severe":1,"moderate":2,"minor":3,"none":4}
            if "severity" in feed.columns:
                feed["_o"] = feed["severity"].map(order)
                feed = feed.sort_values("_o")
            for _,row in feed.head(50).iterrows():
                lv = row.get("severity","none")
                st.markdown(
                    f'<div class="alert-{lv}"><strong>{ICONS.get(lv,"⚪")} '
                    f'{row.get("tile_id","")}</strong> — <em>{lv.upper()}</em> · '
                    f'{row.get("area_lost_ha",0):.3f} ha<br/>'
                    f'{row.get("summary","") if str(row.get("summary","")) != "nan" else "Automated detection — no Claude API key set."}</div>', unsafe_allow_html=True)
    with fr:
        st.subheader("📋 Patch Details")
        rows = []
        for d in filtered:
            for p in d.get("patches",[]):
                rows.append({"Tile": d["tile_id"],
                    "Hectares": round(p.get("area_hectares",0),4),
                    "Severity": p.get("severity",""),
                    "Pixels": p.get("pixel_count",0),
                    "Signal": round(p.get("mean_intensity",0),3)})
        if rows:
            st.dataframe(pd.DataFrame(rows).sort_values("Hectares",ascending=False),
                         use_container_width=True, height=400)

    # Accuracy scatter
    gt_data = [d for d in filtered if d.get("gt_available")]
    if gt_data:
        st.markdown("---")
        st.subheader("🎯 Detection Accuracy")
        df = pd.DataFrame(gt_data)
        fig = px.scatter(df, x="recall", y="precision", size="area_lost_ha",
                         color="severity", hover_name="tile_id",
                         color_discrete_map=COLOR)
        for f1v in (0.2, 0.4, 0.6, 0.8):
            r = np.linspace(0.01,1,100); p = f1v*r/(2*r-f1v)
            m = (p>0)&(p<=1)
            fig.add_trace(go.Scatter(x=r[m],y=p[m],mode="lines",
                line=dict(dash="dot",color="gray",width=1),showlegend=False,hoverinfo="skip"))
        fig.update_layout(xaxis_range=[0,1.05], yaxis_range=[0,1.05])
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.caption("Forest Segmentation Dataset · Vegetation Index Analysis · Claude AI")

if __name__ == "__main__": main()
