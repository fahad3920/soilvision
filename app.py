"""SoilVision-AI dashboard:  streamlit run app.py"""
import io
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from soilvision.cracks import segment, measure, overlay, scores
from soilvision.extras import widths, width_map, report, crack_changes, change_overlay, segments, numbered
from soilvision.shrinkage import fit

st.set_page_config(page_title="SoilVision-AI", layout="wide")


@st.cache_resource
def load_model():
    if not Path("unet.pt").exists():
        return None
    from train import load
    return load("unet.pt")


def decode(data, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.frombuffer(data, np.uint8), flag)


st.markdown("""
<style>
.block-container{padding-top:2.2rem;max-width:1250px}
h1{letter-spacing:-0.02em;margin-bottom:0}
.sub{color:#51636f;margin:-0.2rem 0 1.2rem 0}
.chip{display:inline-block;padding:.15rem .6rem;border-radius:999px;font-size:.8rem;
 background:#E1F0F0;color:#0B5557;margin-right:.4rem}
.chip.warn{background:#FFF1D6;color:#7A4A00}
[data-testid="stMetric"]{background:#fff}
[data-testid="stMetricValue"]{font-size:1.7rem}
.step{background:#fff;border:1px solid #d8e1e5;border-radius:8px;padding:1rem 1.1rem;height:100%}
.step b{color:#0F6B6E}
</style>""", unsafe_allow_html=True)
st.title("SoilVision-AI")
st.markdown('<p class="sub">Measure how cracks grow as clay dries.</p>', unsafe_allow_html=True)

with st.sidebar:
    files = st.file_uploader("Soil photos, cropped to the tray", ["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
    sample = st.toggle("Try with artificial sample images", key="sample")
    width = st.number_input("Real width of each photo (mm)", 10.0, 5000.0, 300.0)
    model = load_model()
    use_model = st.toggle("Use trained U-Net", value=model is not None, disabled=model is None)
    if model is None:
        st.caption("No unet.pt yet, so the classical method is used.")
    offset = st.slider("Strictness (classical method)", 0, 60, 25, disabled=use_model)
    min_area = st.slider("Ignore specks smaller than (pixels)", 0, 1000, 150, disabled=use_model)

inputs = [(f.name, f.getvalue()) for f in files or []]
if sample and not inputs:
    inputs = [(p.name, p.read_bytes()) for p in sorted(Path("data/images").glob("synth_*"))[:4]]
if not inputs:
    a, b, c = st.columns(3)
    a.markdown('<div class="step"><b>1. Add photos</b><br>Top-down photos of the tray, cropped to its edges. '
               'Name them S1_day01.jpg to track change over time.</div>', unsafe_allow_html=True)
    b.markdown('<div class="step"><b>2. Set the width</b><br>Enter the real width of the cropped photo '
               'in millimetres so results are in mm.</div>', unsafe_allow_html=True)
    c.markdown('<div class="step"><b>3. Read the numbers</b><br>Every crack is detected, measured and '
               'numbered, with charts and a table you can download.</div>', unsafe_allow_html=True)
    st.write("")
    st.button("Load sample images", type="primary", on_click=lambda: st.session_state.update(sample=True))
    st.stop()

rows, shown = [], {}
for name, data in inputs:
    img = decode(data)
    if img is None:
        st.warning(f"{name} could not be read. Save it as JPG or PNG and add it again.")
        continue
    if use_model:
        from train import predict
        mask = predict(model, img)
    else:
        mask = segment(img, offset=offset, min_area=min_area)
    match = re.match(r"(.+)_day(\d+)", name, re.I)
    rows.append({"image": name, "sample": match[1] if match else None,
                 "day": int(match[2]) if match else None,
                 **measure(mask, width / img.shape[1])})
    shown[name] = (img, mask)
if not rows:
    st.stop()
df = pd.DataFrame(rows)
engine = "Trained U-Net" if use_model else "Classical method"
st.markdown(f'<span class="chip">{engine}</span><span class="chip">{len(df)} photo(s)</span>'
            f'<span class="chip">{width:.0f} mm photo width</span>'
            + ('' if use_model else '<span class="chip warn">no trained model in use</span>'),
            unsafe_allow_html=True)
st.write("")

results, trends, compare, shrink, published, accuracy, export = st.tabs(
    ["Cracks", "Change over time", "Compare two days", "Shrinkage curve", "Published data", "Accuracy check", "Export"])

with results:
    name = st.selectbox("Photo", list(shown))
    img, mask = shown[name]
    r = df[df.image == name].iloc[0]
    scale = width / img.shape[1]
    segs = segments(mask, scale)
    k = st.columns(6)
    k[0].metric("Cracked area", f"{r.crack_area_ratio_pct:.1f} %", border=True)
    k[1].metric("Total length", f"{r.crack_length_mm / 1000:.2f} m", border=True)
    k[2].metric("Mean width", f"{r.mean_width_mm:.2f} mm", border=True)
    k[3].metric("Widest point", f"{r.max_width_mm:.1f} mm", border=True)
    k[4].metric("Crack segments", len(segs), border=True)
    k[5].metric("Junctions", int(r.junctions), border=True)
    left, right = st.columns([3, 2])
    with left:
        t1, t2, t3, t4 = st.tabs(["Detected cracks", "Width map", "Numbered segments", "Original"])
        t1.image(overlay(img, mask), channels="BGR", width="stretch")
        heat, top = width_map(img, mask, scale)
        t2.image(heat, channels="BGR", width="stretch",
                 caption=f"Blue is narrow, red is {top:.1f} mm or wider")
        t3.image(numbered(img, mask, segs), channels="BGR", width="stretch",
                 caption="The 30 longest segments are numbered. Numbers match the table below.")
        t4.image(img, channels="BGR", width="stretch")
    with right:
        st.markdown("**Crack width distribution**")
        skel, w = widths(mask, scale)
        if skel.any():
            count, edges = np.histogram(w[skel], bins=12)
            st.bar_chart(pd.DataFrame({"width (mm)": edges[:-1].round(1), "length (px)": count}),
                         x="width (mm)", y="length (px)", height=200)
        if len(segs):
            st.markdown("**Crack direction** (length in mm per 15\u00b0 band)")
            bands = pd.cut(segs.angle_deg, np.arange(0, 195, 15), right=False)
            by_dir = segs.groupby(bands, observed=False).length_mm.sum()
            st.bar_chart(pd.DataFrame({"degrees": [f"{int(b.left)}" for b in by_dir.index],
                                       "length (mm)": by_dir.values}), x="degrees", y="length (mm)", height=200)
    if len(segs):
        g1, g2 = st.columns(2)
        classes = pd.cut(segs.mean_width_mm, [0, 1, 2, 5, 1e9], labels=["under 1 mm", "1 to 2 mm", "2 to 5 mm", "over 5 mm"])
        g1.markdown("**Total crack length by width class**")
        g1.bar_chart(segs.groupby(classes, observed=False).length_mm.sum().rename("length (mm)"), height=200)
        g2.markdown("**Longest segments**")
        g2.bar_chart(segs.head(10).set_index("id").length_mm.rename("length (mm)"), height=200)
        st.markdown("**Every detected crack segment**")
        st.dataframe(segs[["id", "length_mm", "mean_width_mm", "max_width_mm", "angle_deg"]].round(2),
                     hide_index=True, width="stretch", height=280)
        st.download_button("Download segment table (CSV)", segs.round(3).to_csv(index=False),
                           f"{Path(name).stem}_segments.csv")
    else:
        st.info("No cracks were detected in this photo.")

with trends:
    timed = df.dropna(subset=["day"])
    if timed.day.nunique() < 2:
        st.info("Name photos like S1_day01.jpg and add at least two days to see trends.")
    else:
        choice = st.selectbox("Measurement", ["crack_area_ratio_pct", "crack_length_mm",
                                              "mean_width_mm", "junctions"],
                              format_func=lambda c: c.replace("_", " ").replace(" pct", " (%)"))
        st.line_chart(timed.pivot_table(index="day", columns="sample", values=choice))
        records = st.file_uploader("records.csv, to plot against water content", ["csv"])
        if records:
            try:
                rec = pd.read_csv(records)
                rec["day"] = rec["session"].astype(str).str.extract(r"(\d+)")[0].astype(float)
                rec["sample"] = rec["sample"].astype(str)
                joined = timed.merge(rec[["sample", "day", "water_content_pct"]], on=["sample", "day"])
                joined = joined.dropna(subset=["water_content_pct"])
                if joined.empty:
                    st.warning("No rows match. Check that sample and session match the photo names.")
                else:
                    st.scatter_chart(joined, x="water_content_pct", y=choice, color="sample")
            except (KeyError, ValueError):
                st.error("Use the columns sample, session and water_content_pct.")

with compare:
    names = list(shown)
    if len(names) < 2:
        st.info("Add at least two photos of the same sample, taken from the same position.")
    else:
        a, b = st.columns(2)
        first = a.selectbox("Earlier photo", names, index=0)
        second = b.selectbox("Later photo", names, index=len(names) - 1)
        tol = st.slider("Allow for soil movement (pixels)", 0, 15, 4)
        (i1, m1), (i2, m2) = shown[first], shown[second]
        if m1.shape != m2.shape:
            st.error("Both photos must have the same size and framing.")
        else:
            new, lost = crack_changes(m1, m2, tol)
            sc = width / i2.shape[1]
            c1, c2 = st.columns(2)
            c1.metric("New cracked area", f"{new.sum() * sc ** 2:.0f} mm\u00b2")
            c2.metric("Cracks that closed or moved", f"{lost.sum() * sc ** 2:.0f} mm\u00b2")
            st.image(change_overlay(i2, new, lost), channels="BGR", width="stretch",
                     caption="Red: new cracks. Orange: cracks no longer found.")

with shrink:
    st.write("Upload a CSV with columns water_content_pct and volume_cm3 (one sample, at least 6 rows).")
    sheet = st.file_uploader("Shrinkage data", ["csv"], key="shrink")
    if sheet:
        try:
            d = pd.read_csv(sheet)
            res = fit(d["water_content_pct"], d["volume_cm3"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Estimated shrinkage limit", f"{res['shrinkage_limit_pct']:.1f}%")
            m2.metric("Volume below the limit", f"{res['final_volume']:.1f} cm\u00b3")
            m3.metric("Fit quality (R\u00b2)", f"{res['r2']:.3f}")
            xs = np.linspace(d["water_content_pct"].min(), d["water_content_pct"].max(), 100)
            st.line_chart(pd.concat([
                d.rename(columns={"water_content_pct": "w", "volume_cm3": "Measured"}).set_index("w")["Measured"],
                pd.Series(res["curve"](xs), index=xs, name="Fitted")], axis=1).sort_index())
            st.caption("A simple two-line estimate. Check it against a laboratory shrinkage limit test.")
        except (KeyError, ValueError) as e:
            st.error(f"Could not fit: {e}")

with published:
    st.write("Where does your result sit among 1,000 published laboratory tests (D-CRACKS)?")
    try:
        from soilvision.dcracks import table
        ref = table()
    except (FileNotFoundError, OSError):
        ref = None
        st.info("Put the D-CRACKS folder in data/dcracks to enable this.")
    if ref is not None:
        soil = st.selectbox("Soil class", ["All", "CH (high plasticity)", "CL (low plasticity)"])
        stage = st.toggle("Final cracking stage only", value=True)
        sub = ref.dropna(subset=["crack_ratio"])
        if soil != "All":
            sub = sub[sub.uscs == soil[:2]]
        if stage:
            sub = sub[sub.test_step == "Final"]
        mine = float(df[df.image == name].crack_area_ratio_pct.iloc[0])
        pct = 100 * (sub.crack_ratio * 100 < mine).mean() if len(sub) else float("nan")
        c1, c2, c3 = st.columns(3)
        c1.metric("Your cracked area", f"{mine:.1f}%")
        c2.metric("Published median", f"{sub.crack_ratio.median() * 100:.1f}%" if len(sub) else "n/a")
        c3.metric("Higher than", f"{pct:.0f}% of tests" if len(sub) else "n/a")
        if len(sub) >= 10:
            counts, edges = np.histogram(sub.crack_ratio * 100, bins=15)
            st.bar_chart(pd.DataFrame({"cracked area (%)": edges[:-1].round(1), "tests": counts}),
                         x="cracked area (%)", y="tests")
        st.caption(f"{len(sub)} tests match. Specimen size, soil and test conditions differ between studies, "
                   "so this is context, not a validation. Source: Asadian, Vahedifard & Tang (2026), "
                   "https://doi.org/10.6084/m9.figshare.28441910")

with accuracy:
    st.write(f"Compare the result for {name} with a mask you labelled by hand.")
    truth = st.file_uploader("Hand-labelled mask (white = crack)", ["png"])
    if truth:
        t = decode(truth.getvalue(), cv2.IMREAD_GRAYSCALE)
        if t is None or t.shape != mask.shape:
            st.error("The mask must be a readable PNG of the same size as the photo.")
        else:
            for col, (key, value) in zip(st.columns(4), scores(mask, t > 127).items()):
                col.metric(key.title(), f"{value:.3f}")

with export:
    st.dataframe(df, hide_index=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("measurements.csv", df.to_csv(index=False))
        for n, (i, m) in shown.items():
            z.writestr(f"{Path(n).stem}_overlay.jpg", cv2.imencode(".jpg", overlay(i, m))[1].tobytes())
    page = report(df, {n: overlay(i, m) for n, (i, m) in shown.items()})
    st.download_button("Download report", page, "soilvision_report.html", "text/html")
    st.download_button("Download results", buf.getvalue(), "soilvision_results.zip", type="primary")
