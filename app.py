"""Parcel Triage: the whole app in one file.

Upload parcel photos -> a pre-trained YOLO model finds damaged / normal parcels ->
simple rules turn the model's confidence into PASS / REVIEW / PRIORITY -> download the table.

Run:   streamlit run app.py
"""
import hashlib
import io
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Settings (change these if you like)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "best.pt"            # downloaded automatically on first start
MODEL_URL = ("https://huggingface.co/cvtechniques/PackageDamage/resolve/"
             "fd5c4690b6c81b3ed9658b61ee690d8478f0ccdf/best.pt")   # pinned revision
MODEL_SHA256 = "84c9b943672e676f32c97dc36a81aae8766bdd96646e1b5e552de17aebca289c"
SAMPLES_DIR = ROOT / "samples"                      # optional: put your own .jpg photos here for the demo toggle
MIN_CONFIDENCE = 0.10                               # the model ignores boxes weaker than this

COLORS = {"PASS": "#16a34a", "REVIEW": "#d97706", "PRIORITY": "#dc2626"}   # green, amber, red
LIGHT = {"PASS": "#dcfce7", "REVIEW": "#fef3c7", "PRIORITY": "#fee2e2"}
TEXT_COLOR = {"PASS": "green", "REVIEW": "orange", "PRIORITY": "red"}      # names Streamlit understands


# ---------------------------------------------------------------------------
# Step 0: get the model file (once) and check it is the expected one
# ---------------------------------------------------------------------------
def download_model():
    MODEL_PATH.parent.mkdir(exist_ok=True)
    data = urllib.request.urlopen(MODEL_URL, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("Downloaded model does not match the expected checksum.")
    MODEL_PATH.write_bytes(data)


# ---------------------------------------------------------------------------
# Step 1: run the model on one image (slow, so the result is cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    return YOLO(str(MODEL_PATH))


@st.cache_data(show_spinner=False)
def detect(image_bytes):
    """Return a list of detections: {"label": "damaged" or "normal", "conf": 0-1, "box": [x1, y1, x2, y2]}."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    result = load_model().predict(image, conf=MIN_CONFIDENCE, verbose=False)[0]
    return [{"label": result.names[int(box.cls)].lower(),
             "conf": float(box.conf),
             "box": box.xyxy[0].tolist()} for box in result.boxes]


# ---------------------------------------------------------------------------
# Step 2: turn detections into a decision (fast, runs again whenever a slider moves)
# ---------------------------------------------------------------------------
def decide(detections, priority_at, review_at, pass_at):
    """Return (decision, reason). The worst finding in the photo decides."""
    top_damaged = max([d["conf"] for d in detections if d["label"] == "damaged"], default=0)
    top_normal = max([d["conf"] for d in detections if d["label"] == "normal"], default=0)

    if not detections:
        return "REVIEW", "No parcel detected"
    if top_damaged >= priority_at:
        return "PRIORITY", "Damage detected with high confidence"
    if top_damaged >= review_at:
        return "REVIEW", "Possible damage"
    if top_normal >= pass_at:
        return "PASS", "Parcel looks undamaged"
    return "REVIEW", "Model is not confident the parcel is undamaged"


# ---------------------------------------------------------------------------
# Step 3: draw the boxes on the photo
# ---------------------------------------------------------------------------
def draw_boxes(image_bytes, detections):
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(14, image.width // 50))
    for d in detections:
        color = "#dc2626" if d["label"] == "damaged" else "#16a34a"
        draw.rectangle(d["box"], outline=color, width=max(2, image.width // 250))
        draw.text((d["box"][0] + 4, d["box"][1] + 2), f'{d["label"]} {d["conf"]:.2f}', fill=color, font=font)
    return image


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Parcel Triage", page_icon="📦", layout="wide")
st.title("📦 Parcel Triage")
st.caption("AI-assisted parcel inspection: a pre-trained model plus simple decision rules. Photos are processed locally.")

if not MODEL_PATH.exists():
    with st.spinner("Downloading the model (5 MB, first start only)..."):
        download_model()

# Sidebar: the three thresholds
st.sidebar.header("Decision thresholds")
priority_at = st.sidebar.slider("PRIORITY if damaged confidence ≥", 0.1, 1.0, 0.60, 0.05)
review_at = st.sidebar.slider("REVIEW if damaged confidence ≥", 0.1, 1.0, 0.25, 0.05)
pass_at = st.sidebar.slider("PASS only if normal confidence ≥", 0.1, 1.0, 0.60, 0.05)
st.sidebar.caption("Lower damage thresholds catch more damage but send more parcels to a person. "
                   "These values are illustrative, not validated.")
if review_at > priority_at:
    st.sidebar.error("REVIEW threshold must not be higher than the PRIORITY threshold.")
    st.stop()

# Input: uploaded photos, or the demo photos
uploads = st.file_uploader("Upload one photo or many", type=["jpg", "jpeg", "png", "webp"],
                           accept_multiple_files=True)
use_demo = st.toggle("Use the photos in the samples/ folder instead", disabled=not any(SAMPLES_DIR.glob("*.jpg")))
photos = {}                                          # file name -> image bytes
if use_demo:
    for path in sorted(SAMPLES_DIR.glob("*.jpg")):
        photos[path.name] = path.read_bytes()
    if not photos:
        st.warning("No photos found in the samples/ folder.")
else:
    for file in uploads:
        photos[file.name] = file.getvalue()

if not photos:
    st.info("Upload parcel photos to get decisions.")
    st.stop()

# Run the model and the rules on every photo
rows, detections_by_photo = [], {}
with st.spinner("Analyzing..."):
    for name, data in photos.items():
        detections = detect(data)
        decision, reason = decide(detections, priority_at, review_at, pass_at)
        detections_by_photo[name] = detections
        rows.append({
            "photo": name,
            "decision": decision,
            "reason": reason,
            "damaged confidence": round(max([d["conf"] for d in detections if d["label"] == "damaged"], default=0), 2),
            "normal confidence": round(max([d["conf"] for d in detections if d["label"] == "normal"], default=0), 2),
        })
table = pd.DataFrame(rows)

# Summary numbers
counts = table["decision"].value_counts()
columns = st.columns(4)
columns[0].metric("Photos", len(table))
for column, decision in zip(columns[1:], ["PASS", "REVIEW", "PRIORITY"]):
    column.metric(decision, int(counts.get(decision, 0)))

# Results table, coloured by decision
colored = table.style.map(lambda v: f"background-color: {LIGHT[v]}; color: {COLORS[v]}; font-weight: 600"
                          if v in LIGHT else "", subset=["decision"])
st.dataframe(colored, hide_index=True, width="stretch",
             column_config={"damaged confidence": st.column_config.NumberColumn(format="%.2f"),
                            "normal confidence": st.column_config.NumberColumn(format="%.2f")})

# Downloads
excel_file = io.BytesIO()
table.to_excel(excel_file, index=False, sheet_name="Decisions")
left, right, _ = st.columns([1, 1, 4])
left.download_button("Download CSV", table.to_csv(index=False), "parcel_triage_results.csv", "text/csv")
right.download_button("Download Excel", excel_file.getvalue(), "parcel_triage_results.xlsx",
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# Photos with detections drawn on them
st.subheader("Photos")
grid = st.columns(3)
for i, row in table.iterrows():
    with grid[i % 3]:
        st.image(draw_boxes(photos[row["photo"]], detections_by_photo[row["photo"]]))
        color = TEXT_COLOR[row["decision"]]
        st.markdown(f'**:{color}[{row["decision"]}]** · {row["photo"]}  \n{row["reason"]}')
