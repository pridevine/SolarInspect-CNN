from pathlib import Path
from datetime import datetime
import io
import json
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image

from inference import load_config, load_model, predict_image, make_overlay

# -----------------------------------------------------------------------------
# Paths and application configuration
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "solar_microcrack_unet.pth"
CONFIG_PATH = ROOT / "models" / "model_config.json"
DATA_DIR = ROOT / "data"
HISTORY_DIR = DATA_DIR / "inspections"
HISTORY_FILE = DATA_DIR / "inspection_history.json"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="SolarInspect AI",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Stitch-inspired light interface
# -----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --blue:#1749C7; --blue2:#245CE5; --ink:#17233B; --muted:#718096; --line:#E5EAF2; --canvas:#F7F8FB; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:var(--canvas); color:var(--ink); }
.block-container { padding-top:1.35rem; padding-bottom:2.5rem; max-width:1500px; }
[data-testid="stSidebar"] { background:#FFFFFF; border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.2rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#56647A; }
[data-testid="stSidebar"] .stRadio > label { display:none; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] { gap:5px; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label { padding:9px 12px; border-radius:8px; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:has(input:checked) { background:#EAF0FF; color:var(--blue); font-weight:700; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label p { font-size:0.91rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:var(--ink) !important; letter-spacing:-.025em; }
h1 { font-size:1.85rem !important; font-weight:800 !important; }
h2 { font-size:1.35rem !important; font-weight:750 !important; }
h3 { font-size:1.03rem !important; font-weight:700 !important; }
p, label, span { color:inherit; }
small,.muted { color:var(--muted); }
hr { border-color:var(--line); }
.stButton > button, .stDownloadButton > button { border-radius:8px; border:1px solid #D8E0ED; font-weight:650; min-height:2.55rem; }
.stButton > button[kind="primary"] { background:var(--blue); border-color:var(--blue); color:white; }
.stButton > button[kind="primary"]:hover { background:var(--blue2); border-color:var(--blue2); }
.stFileUploader section { background:#FBFCFF; border:1px dashed #AAB9D2; border-radius:10px; }
[data-testid="stMetric"] { background:#FFFFFF; border:1px solid var(--line); padding:14px 16px; border-radius:10px; box-shadow:0 1px 2px #17233b08; }
[data-testid="stMetricLabel"] { color:#68778D !important; font-size:.82rem; }
[data-testid="stMetricValue"] { color:var(--ink) !important; font-family:'Manrope',sans-serif; font-weight:800; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
[data-testid="stImage"] img { border-radius:7px; }
div[data-testid="stAlert"] { border-radius:9px; }
.topline { display:flex; align-items:center; justify-content:space-between; gap:1rem; margin-bottom:1.2rem; }
.eyebrow { color:#64748B; text-transform:uppercase; letter-spacing:.09em; font-size:.68rem; font-weight:800; }
.page-subtitle { color:#718096; margin-top:-.55rem; font-size:.94rem; }
.brand { display:flex; align-items:center; gap:10px; padding:4px 2px 20px 2px; }
.brand-mark { width:34px; height:34px; display:flex; align-items:center; justify-content:center; border-radius:9px; background:#1749C7; color:white; font-size:18px; }
.brand-name { font-family:'Manrope',sans-serif; font-weight:800; font-size:1.08rem; color:#17233B; line-height:1.1; }
.brand-caption { color:#8793A5; font-size:.68rem; margin-top:3px; }
.panel { background:#FFFFFF; border:1px solid var(--line); border-radius:11px; padding:16px 18px; box-shadow:0 1px 2px #17233b06; }
.panel-title { font-weight:750; color:#1C2A43; font-size:.98rem; margin-bottom:3px; }
.panel-caption { color:#8490A2; font-size:.78rem; }
.status { display:inline-block; padding:4px 9px; border-radius:20px; font-size:.69rem; font-weight:800; letter-spacing:.02em; }
.status-good { background:#E8F7EF; color:#16834A; }
.status-bad { background:#FFF0ED; color:#C34232; }
.status-neutral { background:#EEF2F7; color:#64748B; }
.footer-note { color:#9AA5B5; font-size:.73rem; border-top:1px solid var(--line); padding-top:14px; margin-top:28px; }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Data helpers
# -----------------------------------------------------------------------------
def read_history():
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def write_history(records):
    HISTORY_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")


def save_png(array, path, mode=None):
    Image.fromarray(array, mode=mode).save(path, format="PNG")


def probability_rgb(probability):
    cmap = plt.get_cmap("turbo")
    rgb = (cmap(np.clip(probability, 0, 1))[..., :3] * 255).astype(np.uint8)
    return rgb


def load_saved_result(record):
    folder = ROOT / record["folder"]
    original = np.asarray(Image.open(folder / "original.png").convert("L"))
    mask = np.asarray(Image.open(folder / "mask.png").convert("L")) > 0
    overlay = np.asarray(Image.open(folder / "overlay.png").convert("RGB"))
    prob_img = np.asarray(Image.open(folder / "probability.png").convert("RGB"))
    return original, prob_img, mask, overlay


def make_report_bytes(record):
    return json.dumps(record, indent=2).encode("utf-8")


@st.cache_resource(show_spinner="Loading the trained U-Net checkpoint...")
def get_model(checkpoint_path, config_path, device_name):
    cfg = load_config(config_path)
    return load_model(checkpoint_path, cfg, torch.device(device_name))


def page_heading(title, subtitle, right_html=""):
    st.markdown(
        f'<div class="topline"><div><div class="eyebrow">SolarInspect AI</div>'
        f'<h1 style="margin:.18rem 0 .35rem 0">{title}</h1>'
        f'<div class="page-subtitle">{subtitle}</div></div>{right_html}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label, value, detail=""):
    st.markdown(
        f'<div class="panel" style="min-height:104px"><div class="panel-caption">{label}</div>'
        f'<div style="font-family:Manrope,sans-serif;font-size:1.55rem;font-weight:800;color:#17233B;margin:.25rem 0">{value}</div>'
        f'<div class="panel-caption">{detail}</div></div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Load configuration and checkpoint status
# -----------------------------------------------------------------------------
if not CONFIG_PATH.exists():
    st.error("Missing models/model_config.json. Put the exported configuration in the models folder.")
    st.stop()
config = load_config(CONFIG_PATH)
image_size = int(config.get("image_size", 512))
default_threshold = float(config.get("threshold", 0.70))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_ready = MODEL_PATH.exists()
model = None
model_error = None
if model_ready:
    try:
        model = get_model(str(MODEL_PATH), str(CONFIG_PATH), str(device))
    except Exception as exc:
        model_error = str(exc)
        model_ready = False

# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
PAGES = ["Overview", "New Inspection", "Inspection Results", "Inspection History", "Model Performance", "About Project"]
if "page" not in st.session_state:
    st.session_state.page = "Overview"
if "current_result" not in st.session_state:
    st.session_state.current_result = None

with st.sidebar:
    st.markdown("""
    <div class="brand"><div class="brand-mark">☀</div><div>
      <div class="brand-name">SolarInspect AI</div><div class="brand-caption">PV CELL INSPECTION PLATFORM</div>
    </div></div>
    <div class="eyebrow" style="padding:0 10px 8px">WORKSPACE</div>
    """, unsafe_allow_html=True)
    selected = st.radio("Navigation", PAGES, index=PAGES.index(st.session_state.page), label_visibility="collapsed")
    st.session_state.page = selected
    st.markdown("<div style='height:22px'></div><hr>", unsafe_allow_html=True)
    if model_ready:
        st.markdown('<span class="status status-good">● MODEL READY</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status status-bad">● MODEL NOT FOUND</span>', unsafe_allow_html=True)
    st.caption(f"U-Net · {image_size} × {image_size} · {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    st.caption("Dataset · CSIR 20221008")

history = read_history()

# -----------------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------------
if st.session_state.page == "Overview":
    page_heading("Solar Cell Inspection", "Electroluminescence-based microcrack analysis and reporting.")
    if not model_ready:
        st.warning("The model checkpoint is not available. Add solar_microcrack_unet.pth to the models folder to enable analysis.")
        if model_error:
            st.code(model_error)
    total = len(history)
    defects = sum(1 for x in history if x.get("classification") == "DEFECT DETECTED")
    healthy = total - defects
    avg_cov = float(np.mean([x.get("coverage_percent", 0) for x in history])) if history else 0.0
    a,b,c,d = st.columns(4)
    with a: metric_card("Total inspections", f"{total:,}", "Saved inspection records")
    with b: metric_card("Defective cells", f"{defects:,}", "Predicted with crack pixels")
    with c: metric_card("Healthy cells", f"{healthy:,}", "No crack pixels predicted")
    with d: metric_card("Average crack coverage", f"{avg_cov:.2f}%", "Across saved inspections")
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.45, 1])
    with left:
        st.markdown('<div class="panel-title">Recent inspections</div><div class="panel-caption">Latest locally saved image analyses</div>', unsafe_allow_html=True)
        if history:
            rows = []
            for r in history[:8]:
                rows.append({"Inspection ID": r["inspection_id"], "Image": r["image_name"], "Classification": r["classification"], "Crack coverage": f'{r["coverage_percent"]:.3f}%', "Date": r["created_at"][:16].replace("T", " ")})
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("No inspections yet. Start by uploading an EL image.")
    with right:
        st.markdown('<div class="panel-title">Inspection workflow</div><div class="panel-caption">Pixel-level segmentation using the trained U-Net</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="panel" style="margin-top:10px">
          <div style="display:flex;gap:12px;align-items:flex-start;margin:5px 0 15px"><b style="color:#1749C7">01</b><div><b>Upload EL image</b><div class="panel-caption">Select a PNG, JPG or TIFF image.</div></div></div>
          <div style="display:flex;gap:12px;align-items:flex-start;margin:5px 0 15px"><b style="color:#1749C7">02</b><div><b>Run segmentation</b><div class="panel-caption">U-Net predicts crack probability for each pixel.</div></div></div>
          <div style="display:flex;gap:12px;align-items:flex-start;margin:5px 0 15px"><b style="color:#1749C7">03</b><div><b>Review results</b><div class="panel-caption">Inspect the heatmap, binary mask and overlay.</div></div></div>
          <div style="display:flex;gap:12px;align-items:flex-start;margin:5px 0"><b style="color:#1749C7">04</b><div><b>Save report</b><div class="panel-caption">Download images and a JSON inspection report.</div></div></div>
        </div>""", unsafe_allow_html=True)
        if st.button("＋  New inspection", type="primary", use_container_width=True):
            st.session_state.page = "New Inspection"
            st.rerun()

# -----------------------------------------------------------------------------
# New Inspection
# -----------------------------------------------------------------------------
elif st.session_state.page == "New Inspection":
    page_heading("New Inspection", "Upload an electroluminescence image for automated microcrack segmentation.")
    if not model_ready:
        st.error("The trained checkpoint is missing or could not be loaded. Check models/solar_microcrack_unet.pth.")
        if model_error: st.code(model_error)
        st.stop()
    upload_col, preview_col = st.columns([1.15, .85], gap="large")
    with upload_col:
        st.markdown('<div class="panel-title">Upload EL image</div><div class="panel-caption">Supported formats: PNG, JPG, JPEG, BMP, TIFF and WEBP.</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"], label_visibility="collapsed")
        if uploaded:
            try:
                image = Image.open(uploaded).copy()
                st.session_state.pending_image = image
                st.session_state.pending_name = uploaded.name
            except Exception as exc:
                st.error(f"Could not open image: {exc}")
    with preview_col:
        st.markdown('<div class="panel-title">Image preview</div><div class="panel-caption">Preview of the selected source image.</div>', unsafe_allow_html=True)
        if st.session_state.get("pending_image") is not None:
            st.image(st.session_state.pending_image, use_container_width=True)
            st.caption(f"{st.session_state.pending_name} · {st.session_state.pending_image.size[0]} × {st.session_state.pending_image.size[1]} px")
        else:
            st.markdown('<div class="panel" style="height:260px;display:flex;align-items:center;justify-content:center;text-align:center;color:#8995A7"><div><div style="font-size:2rem">▧</div><b>No image selected</b><div class="panel-caption">Your image preview will appear here.</div></div></div>', unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    threshold_col, button_col = st.columns([1,1])
    with threshold_col:
        threshold = st.slider("Segmentation threshold", 0.10, 0.95, float(default_threshold), 0.05, help="Default is the threshold selected during validation.")
    with button_col:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        run = st.button("Analyze image", type="primary", use_container_width=True, disabled=st.session_state.get("pending_image") is None)
    if run:
        source = st.session_state.pending_image
        source_name = st.session_state.pending_name
        with st.spinner("Running U-Net segmentation..."):
            gray, probability, mask = predict_image(model, source, image_size, threshold, device)
            overlay = make_overlay(gray, mask)
            heatmap = probability_rgb(probability)
        crack_pixels = int(mask.sum())
        total_pixels = int(mask.size)
        coverage = 100.0 * crack_pixels / max(total_pixels, 1)
        classification = "DEFECT DETECTED" if crack_pixels > 0 else "HEALTHY"
        inspection_id = "SI-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4].upper()
        folder = HISTORY_DIR / inspection_id
        folder.mkdir(parents=True, exist_ok=True)
        save_png(gray, folder / "original.png", mode="L")
        save_png((mask.astype(np.uint8) * 255), folder / "mask.png", mode="L")
        save_png(overlay, folder / "overlay.png", mode="RGB")
        save_png(heatmap, folder / "probability.png", mode="RGB")
        record = {
            "inspection_id": inspection_id,
            "image_name": source_name,
            "classification": classification,
            "threshold": float(threshold),
            "crack_pixels": crack_pixels,
            "total_pixels": total_pixels,
            "coverage_percent": round(coverage, 6),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model_name": config.get("model_name", "Solar Cell Microcrack Segmentation"),
            "dataset": config.get("dataset", "CSIR 20221008"),
            "best_validation_dice": config.get("best_validation_dice"),
            "folder": str(folder.relative_to(ROOT)),
        }
        history.insert(0, record)
        write_history(history)
        st.session_state.current_result = record
        st.session_state.page = "Inspection Results"
        st.rerun()

# -----------------------------------------------------------------------------
# Inspection Results
# -----------------------------------------------------------------------------
elif st.session_state.page == "Inspection Results":
    page_heading("Inspection Results", "Segmentation output and quantitative crack measurements.")
    record = st.session_state.get("current_result")
    if record is None and history:
        record = history[0]
    if record is None:
        st.info("No inspection results yet. Upload an EL image to create your first inspection.")
        if st.button("Go to New Inspection", type="primary"):
            st.session_state.page = "New Inspection"; st.rerun()
    else:
        try:
            original, heatmap, mask, overlay = load_saved_result(record)
            badge_class = "status-bad" if record["classification"] == "DEFECT DETECTED" else "status-good"
            st.markdown(f"**{record['inspection_id']}**　 <span class='status {badge_class}'>{record['classification']}</span>　<span class='panel-caption'>{record['image_name']}</span>", unsafe_allow_html=True)
            m1,m2,m3,m4 = st.columns(4)
            with m1: metric_card("Predicted crack pixels", f"{record['crack_pixels']:,}", "Pixels classified as crack")
            with m2: metric_card("Crack coverage", f"{record['coverage_percent']:.3f}%", "Of image pixels")
            with m3: metric_card("Segmentation threshold", f"{record['threshold']:.2f}", "Validation-selected default")
            with m4: metric_card("Image dimensions", f"{original.shape[1]} × {original.shape[0]}", "Original resolution")
            st.markdown("<div style='height:16px'></div><div class='panel-title'>Electroluminescence segmentation results</div><div class='panel-caption'>Four synchronized views of the same uploaded image.</div>", unsafe_allow_html=True)
            cols = st.columns(2, gap="large")
            with cols[0]:
                st.image(original, caption="1. Original EL image", use_container_width=True, clamp=True)
                st.image(mask.astype(np.uint8) * 255, caption="3. Binary crack segmentation mask", use_container_width=True, clamp=True)
            with cols[1]:
                st.image(heatmap, caption="2. Crack probability heatmap", use_container_width=True)
                st.image(overlay, caption="4. Crack detection overlay", use_container_width=True)
            st.markdown("<div style='height:8px'></div><div class='panel-title'>Inspection report</div>", unsafe_allow_html=True)
            st.write("The predicted crack coverage is the proportion of image pixels classified as crack by the segmentation model. It is a pixel-level model estimate and should be reviewed alongside the original EL image and overlay.")
            d1,d2 = st.columns(2)
            d1.download_button("Download inspection report (JSON)", make_report_bytes(record), file_name=f"{record['inspection_id']}.json", mime="application/json", use_container_width=True)
            d2.download_button("Download crack overlay (PNG)", (HISTORY_DIR / record["inspection_id"] / "overlay.png").read_bytes(), file_name="crack_overlay.png", mime="image/png", use_container_width=True)
        except Exception as exc:
            st.error(f"Could not load saved inspection results: {exc}")

# -----------------------------------------------------------------------------
# Inspection History
# -----------------------------------------------------------------------------
elif st.session_state.page == "Inspection History":
    page_heading("Inspection History", "Browse previously analyzed EL images and their saved results.")
    if not history:
        st.info("Inspection history is empty. Completed inspections will appear here.")
    else:
        query = st.text_input("Search inspections", placeholder="Search by inspection ID or filename")
        filtered = [r for r in history if query.lower() in (r["inspection_id"] + " " + r["image_name"]).lower()]
        for r in filtered:
            with st.container(border=True):
                left, mid, right = st.columns([2,1,1])
                with left:
                    st.markdown(f"**{r['image_name']}**")
                    st.caption(f"{r['inspection_id']} · {r['created_at'].replace('T',' ')}")
                with mid:
                    badge = "status-bad" if r["classification"] == "DEFECT DETECTED" else "status-good"
                    st.markdown(f"<span class='status {badge}'>{r['classification']}</span>", unsafe_allow_html=True)
                    st.caption(f"Coverage: {r['coverage_percent']:.3f}%")
                with right:
                    if st.button("View results", key=f"view_{r['inspection_id']}", use_container_width=True):
                        st.session_state.current_result = r
                        st.session_state.page = "Inspection Results"
                        st.rerun()

# -----------------------------------------------------------------------------
# Model Performance
# -----------------------------------------------------------------------------
elif st.session_state.page == "Model Performance":
    page_heading("Model Performance", "Evaluation metrics and configuration for the trained U-Net segmentation model.")
    test = config.get("held_out_test_metrics", {})
    st.markdown('<div class="panel-title">Model configuration</div>', unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    with c1: metric_card("Architecture", "U-Net", "Encoder–decoder segmentation network")
    with c2: metric_card("Training dataset", config.get("dataset", "CSIR 20221008"), "CSIR electroluminescence images")
    with c3: metric_card("Input resolution", f"{image_size} × {image_size}", "Single-channel grayscale")
    st.markdown("<div style='height:18px'></div><div class='panel-title'>Held-out test metrics</div><div class='panel-caption'>Values read directly from the exported model configuration.</div>", unsafe_allow_html=True)
    labels = [("Dice", "Dice overlap coefficient"), ("IoU", "Intersection over Union"), ("Precision", "Positive predictive value"), ("Recall", "Sensitivity")]
    metric_cols = st.columns(4)
    for col, (key, detail) in zip(metric_cols, labels):
        value = test.get(key)
        with col:
            metric_card(key, f"{float(value):.4f}" if value is not None else "N/A", detail)
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    left,right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="panel-title">Held-out test metric comparison</div><div class="panel-caption">Higher values indicate better overlap or classification performance.</div>', unsafe_allow_html=True)
        if test:
            fig, ax = plt.subplots(figsize=(6,3.2))
            names = list(test.keys()); vals = [float(test[n]) for n in names]
            ax.bar(names, vals, color="#245CE5", width=.55)
            ax.set_ylim(0,1); ax.set_ylabel("Score"); ax.grid(axis="y", alpha=.2); ax.spines[["top","right"]].set_visible(False)
            fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
    with right:
        st.markdown('<div class="panel-title">Training configuration</div><div class="panel-caption">Architecture and preprocessing parameters.</div>', unsafe_allow_html=True)
        details = {
            "Architecture": config.get("architecture", "U-Net"),
            "Input channels": config.get("input_channels", 1),
            "Image size": f"{image_size} × {image_size}",
            "Base channels": config.get("base_channels", 16),
            "Best epoch": config.get("best_epoch", "Not recorded"),
            "Best validation Dice": f"{float(config['best_validation_dice']):.4f}" if config.get("best_validation_dice") is not None else "Not recorded",
            "Threshold": f"{default_threshold:.2f}",
            "Normalization": config.get("normalization", "Not recorded"),
        }
        st.table([{"Parameter": k, "Value": v} for k,v in details.items()])
    st.caption("Training-loss and per-epoch Dice curves are not included in model_config.json, so this page does not invent or display training curves.")

# -----------------------------------------------------------------------------
# About
# -----------------------------------------------------------------------------
elif st.session_state.page == "About Project":
    page_heading("About SolarInspect AI", "An EL-image analysis research prototype for photovoltaic cell microcrack segmentation.")
    st.markdown("""
    <div class="panel">
      <div class="panel-title">Project overview</div>
      <p style="color:#64748B;line-height:1.7">SolarInspect AI analyzes electroluminescence images of photovoltaic cells and predicts pixel-level crack regions using a trained U-Net semantic segmentation model. The application displays the original image, probability heatmap, binary crack mask and a red overlay to support visual review.</p>
      <hr>
      <div class="panel-title">Model pipeline</div>
      <p style="color:#64748B;line-height:1.8">EL image → grayscale conversion → resize to model input resolution → normalization to [0, 1] → U-Net inference → sigmoid probability map → thresholding → binary crack mask → overlay and coverage calculation.</p>
      <hr>
      <div class="panel-title">Dataset and architecture</div>
      <p style="color:#64748B;line-height:1.8">Dataset: CSIR 20221008<br>Architecture: U-Net encoder–decoder<br>Task: Binary semantic segmentation<br>Input: Single-channel grayscale EL image</p>
    </div>
    """, unsafe_allow_html=True)
    st.warning("This is a research prototype. Model predictions are estimates and should not be treated as a certified industrial inspection without expert review.")

st.markdown('<div class="footer-note">SolarInspect AI · PV cell microcrack inspection · Research prototype</div>', unsafe_allow_html=True)
