from pathlib import Path
from io import BytesIO
import base64
import html
import json
import math

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# Existing project paths: keep the two trained disease models and reports.
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
ASSET_DIR = ROOT / "assets"
CNN_PATH = MODEL_DIR / "cnn_tomatopataqa.keras"
RF_PATH = MODEL_DIR / "random_forest_tomatopataqa.joblib"
CLASS_PATH = MODEL_DIR / "class_names.json"
GATE_PATH = MODEL_DIR / "leaf_validator.keras"
GATE_CONFIG_PATH = MODEL_DIR / "leaf_validator.json"
METRICS_PATH = REPORT_DIR / "metrics.json"
IMAGE_SIZE = (224, 224)
CLASSES = ["Healthy", "Early Blight", "Late Blight", "Leaf Curl", "Mosaic"]
METRIC_NAMES = ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-score (Macro)"]

st.set_page_config(page_title="TomatoPataQA | Leaf Disease Detection",
                   page_icon="🍃", layout="wide")


# ---------- Frontend helpers ----------
def markup(content):
    st.markdown(content, unsafe_allow_html=True)


def esc(value):
    return html.escape(str(value), quote=True)


def image_url(path):
    """Read local presentation assets without requiring a separate web server."""
    if not path.is_file():
        return ""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    if path.suffix.lower() == ".webp":
        mime = "image/webp"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_gate_config(path=GATE_CONFIG_PATH):
    """A trained binary validator must be present; never bypass validation."""
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError("Invalid validator configuration.")
    size, threshold = config.get("input_size"), config.get("threshold")
    if size != 160 or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Invalid validator input size or threshold.")
    return config


@st.cache_resource
def load_leaf_validator():
    if not GATE_PATH.is_file():
        raise FileNotFoundError("models/leaf_validator.keras is missing.")
    model = tf.keras.models.load_model(GATE_PATH, compile=False)
    if tuple(model.input_shape[1:]) != (160, 160, 3) or model.output_shape[-1] != 1:
        raise ValueError("Unexpected leaf validator input/output.")
    return model


def open_rgb(raw):
    with Image.open(BytesIO(raw)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def leaf_score(image, validator, config):
    """Input model owns rescaling. Match the Colab RGB preprocessing exactly."""
    size = config["input_size"]
    img = image.resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype=np.float32)[None, ...]
    out = np.asarray(validator.predict(x, verbose=0), dtype=float).reshape(-1)
    if out.size != 1 or not np.isfinite(out[0]) or not 0 <= out[0] <= 1:
        raise ValueError("Validator returned an invalid score.")
    return float(out[0])


@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model(CNN_PATH, compile=False)
    embedding_model = tf.keras.Model(
        inputs=cnn.input, outputs=cnn.get_layer("embedding").output
    )
    rf = joblib.load(RF_PATH)
    return cnn, embedding_model, rf


def predict_both(raw, class_names, models):
    """Preserve the original app's 224x224 RGB input and CNN embedding pipeline."""
    cnn, embedding_model, rf = models
    image = open_rgb(raw)
    resized = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)[None, ...]
    cnn_scores = np.asarray(cnn.predict(array, verbose=0)[0], dtype=float)
    embedding = embedding_model.predict(array, verbose=0)
    raw_rf = rf.predict_proba(embedding)[0]
    rf_scores = np.zeros(len(class_names), dtype=float)
    for class_id, probability in zip(rf.classes_, raw_rf):
        rf_scores[int(class_id)] = float(probability)
    if cnn_scores.shape != rf_scores.shape:
        raise ValueError("CNN output does not match the saved class list.")
    if not (np.all(np.isfinite(rf_scores)) and np.all(np.isfinite(cnn_scores))):
        raise ValueError("Model returned invalid probabilities.")
    return image, rf_scores, cnn_scores


def percentage(score):
    return max(0.0, min(100.0, float(score) * 100.0))


def model_card(title, kind, label=None, score=None):
    predicted = label is not None and score is not None
    probability = percentage(score) if predicted else 0.0
    state = "healthy" if label == "Healthy" else ("disease" if predicted else "waiting")
    result = esc(label) if predicted else "Awaiting image"
    number = f"{probability:.2f}%" if predicted else "—"
    markup(f"""<div class="model-card">
      <div class="model-head"><span class="model-icon">{'◈' if kind == 'Machine Learning' else '▱'}</span>
      <div><div class="model-title">{esc(title)}</div><div class="model-type">{esc(kind)}</div></div></div>
      <div class="model-body"><div class="muted-label">Predicted class</div>
      <div class="prediction {state}">{result}</div>
      <div class="confidence-line"><span>Confidence</span><strong>{number}</strong></div>
      <div class="track" role="progressbar" aria-label="{esc(title)} confidence"
           aria-valuemin="0" aria-valuemax="100" aria-valuenow="{probability:.2f}">
      <div class="fill" style="width:{probability:.2f}%"></div></div></div></div>""")


def status_panel(message, state="neutral"):
    markup(f'<div class="status-panel {state}"><span>{esc(message)}</span></div>')


def render_paired_chart(title, rows, description):
    """Accessible, HTML/CSS comparison chart: no pyarrow dependency."""
    lines = []
    for label, left, right in rows:
        row = f'<div class="chart-row"><div class="chart-label">{esc(label)}</div><div class="pair">'
        for val, color, model_name in [(left, "rf", "Random Forest"), (right, "cnn", "MobileNetV2 CNN")]:
            if val is None:
                row += '<div class="bar-line"><div class="bar-track"></div><span>—</span></div>'
            else:
                p = percentage(val)
                row += (f'<div class="bar-line" title="{model_name}: {p:.2f}%">'
                        f'<div class="bar-track"><div class="bar {color}" style="width:{p:.2f}%"></div></div>'
                        f'<span>{p:.2f}%</span></div>')
        lines.append(row + '</div></div>')
    markup(f"""<section class="chart-card">
      <h3>{esc(title)}</h3><p>{esc(description)}</p>
      <div class="legend"><span><i class="rf"></i>Random Forest</span>
      <span><i class="cnn"></i>MobileNetV2 CNN</span></div>
      {''.join(lines)}</section>""")


def render_classes(class_names):
    # The thumbnails come from the approved design concept, not the training set.
    positions = {
        "Healthy": "36.92% 70.64%",
        "Early Blight": "51.45% 70.64%",
        "Late Blight": "66.19% 70.64%",
        "Leaf Curl": "80.88% 70.64%",
        "Mosaic": "96.02% 70.64%",
    }
    tiles = []
    for name in class_names:
        position = positions.get(name, "50% 70.64%")
        tiles.append(f"""<div class="class-tile"><div class="class-photo"
          style="background-position:{position}" role="img"
          aria-label="Illustrative foliage for {esc(name)}"></div>
          <div class="class-name">{esc(name)}</div></div>""")
    markup(f"""<section class="classes-section"><div class="classes-copy">
      <h3>Supported Disease Classes</h3><p>Five tomato leaf categories supported by both models.</p>
      <small>Illustrative thumbnails; not dataset samples.</small></div>
      <div class="class-grid">{''.join(tiles)}</div></section>""")


def load_metric_rows():
    if not METRICS_PATH.is_file():
        return []
    try:
        data = read_json(METRICS_PATH)
        rows = []
        for name in METRIC_NAMES:
            values = []
            for key in ("random_forest", "cnn"):
                val = data.get(key, {}).get(name)
                if isinstance(val, (int, float)) and math.isfinite(val) and 0 <= val <= 1:
                    values.append(float(val))
                else:
                    values.append(None)
            if any(value is not None for value in values):
                rows.append((name, *values))
        return rows
    except (ValueError, OSError, AttributeError):
        return []


def render_performance(rows, detailed=False):
    if not rows:
        st.info("Saved test-set metrics were not found in reports/metrics.json.")
        return
    groups = []
    for label, rf, cnn in rows:
        bars = []
        for value, style, name in [(rf, "rf", "Random Forest"), (cnn, "cnn", "MobileNetV2 CNN")]:
            if value is None:
                bars.append('<div class="vbar-slot"><span class="vbar-value">—</span></div>')
                continue
            p = percentage(value)
            bars.append(f"""<div class="vbar-slot" title="{name}: {p:.2f}%">
              <div class="vbar {style}" style="height:{p:.2f}%">
                <span class="vbar-value">{p:.2f}%</span></div></div>""")
        groups.append(f"""<div class="vchart-group">
          <div class="vbars">{''.join(bars)}</div>
          <div class="vchart-label">{esc(label)}</div></div>""")
    markup(f"""<section class="chart-card performance-layout">
      <div><h3>Test-set performance</h3>
      <p>Comparison of Random Forest and MobileNetV2 CNN on the held-out test set.</p>
      <div class="legend"><span><i class="rf"></i>Random Forest</span>
      <span><i class="cnn"></i>MobileNetV2 CNN</span></div></div>
      <div class="vchart" role="img" aria-label="Comparison of test-set performance metrics">
      {''.join(groups)}</div></section>""")
    if detailed:
        table_rows = "".join(
            "<tr><th>" + esc(name) + "</th>" +
            "".join(f"<td>{percentage(val):.2f}%</td>" if val is not None else "<td>—</td>"
                    for val in (rf, cnn)) + "</tr>"
            for name, rf, cnn in rows
        )
        markup(f"""<div class="metric-table-wrap"><table class="metric-table">
          <thead><tr><th>Evaluation metric</th><th>Random Forest</th><th>MobileNetV2 CNN</th></tr></thead>
          <tbody>{table_rows}</tbody></table></div>""")
        report = REPORT_DIR / "comparison.csv"
        if report.is_file():
            st.download_button("Download comparison CSV", report.read_bytes(),
                               file_name="comparison.csv", mime="text/csv")
        st.caption("Test-set metrics measure overall performance; prediction confidence is not accuracy.")


# ---------- Visual design ----------
hero_url = image_url(ASSET_DIR / "tomato_hero.webp")
sprite_url = image_url(ASSET_DIR / "class_thumbnails.webp")
hero_bg = f'url("{hero_url}")' if hero_url else "none"
sprite_bg = f'url("{sprite_url}")' if sprite_url else "none"
markup(f"""<style>:root{{--hero-photo:{hero_bg};--class-sprite:{sprite_bg};}}</style>""")

markup("""
<style>
:root { --forest:#153d22; --green:#388132; --sage:#deebd6; --ink:#20362a;
        --muted:#526358; --line:#d9e0d3; --paper:#faf9f5; --card:#fffefa; }
.stApp {background:var(--paper); color:var(--ink);}
[data-testid="stAppViewContainer"]>.main {background:var(--paper);}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1480px; padding:2.1rem 2.4rem 2.2rem;}
.brand {display:flex;align-items:center;gap:12px;font-size:29px;font-weight:850;
        color:var(--forest);letter-spacing:-.8px;padding:2px 0 8px;}
.brand-mark {display:grid;place-items:center;background:#e4efd9;border-radius:13px;
             font-size:28px;width:45px;height:45px;letter-spacing:0;}
.stTabs [data-baseweb="tab-list"] {gap:8px;border-bottom:1px solid var(--line);padding:0 0 9px;}
.stTabs [data-baseweb="tab"] {border-radius:9px;padding:7px 17px;height:auto;
                            color:var(--forest);font-weight:650;}
.stTabs [aria-selected="true"] {background:#dcebd2;color:#153d22;}
.stTabs [data-baseweb="tab-highlight"] {background:#408337;}
.hero {position:relative;overflow:hidden;border-radius:15px;min-height:142px;
       margin:8px 0 18px;padding:25px 28px;display:flex;align-items:center;
       background:#edf2e5;background-image:linear-gradient(90deg,#faf9f5 0%,#faf9f5 49%,rgba(250,249,245,.92) 56%,rgba(250,249,245,0) 80%),var(--hero-photo);
       background-size:cover;background-position:center,center right;
       border:1px solid #e4e8df;}
.hero-copy{position:relative;z-index:1;max-width:73%;}
.hero h1 {font-size:clamp(27px,3.05vw,43px);line-height:1.1;color:#153d22;
          font-weight:850;letter-spacing:-1.5px;margin:0 0 9px;padding:0;}
.hero p {font-size:15px;color:#304b36;line-height:1.5;max-width:660px;margin:0;}
.hero-rule{height:5px;width:67px;border-radius:99px;background:linear-gradient(90deg,#8fbe68,#3c8330);margin-top:13px;}
[data-testid="stFileUploaderDropzone"] {background:#eef4e9;border:1px dashed #87ab7b;border-radius:10px;padding:12px;}
[data-testid="stFileUploaderDropzone"] button {background:white;border-color:#729969;color:#204e28;}
[data-testid="stFileUploaderDropzone"] button:hover{border-color:#397431;color:#204e28;}
[data-testid="stImage"] img {border-radius:9px;object-fit:contain;}
.model-card {border:1px solid var(--line);border-radius:14px;background:var(--card);
             overflow:hidden;box-shadow:0 2px 6px #213b2010;min-height:202px;}
.model-head {display:flex;align-items:center;gap:12px;padding:13px 18px;
             background:linear-gradient(110deg,#e3eedb,#d4e6c9);color:var(--forest);}
.model-icon{font-size:29px;line-height:1;color:#326e2d;flex:0 0 auto;}
.model-title {font-size:clamp(17px,1.5vw,24px);font-weight:800;line-height:1.15;}
.model-type {font-size:12px;font-weight:600;color:#46664a;margin-top:4px;}
.model-body{padding:17px 20px 19px;}
.muted-label{font-size:13px;color:#536158;font-weight:600;}
.prediction{font-size:clamp(24px,3vw,38px);line-height:1.2;font-weight:850;letter-spacing:-.7px;margin:5px 0 18px;overflow-wrap:anywhere;}
.prediction.healthy{color:#236124;}.prediction.disease{color:#8d5129;}.prediction.waiting{font-size:22px;color:#627467;}
.confidence-line{display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:15px;color:#44554a;font-weight:600;margin-bottom:9px;}
.confidence-line strong{font-size:22px;color:var(--forest);font-variant-numeric:tabular-nums;}
.track,.bar-track {height:12px;border-radius:9px;background:#e4eadc;overflow:hidden;}
.fill{height:100%;background:linear-gradient(90deg,#83ae49,#368333);border-radius:9px;}
.status-panel {border-radius:11px;padding:15px 18px;font-size:16px;font-weight:650;line-height:1.45;border:1px solid transparent;}
.status-panel.success{background:#deedd4;color:#234d29;border-color:#d3e5ca;}
.status-panel.warning{background:#fff0d0;color:#794b17;border-color:#f0dfb5;}
.status-panel.error{background:#fce9e5;color:#922d26;border-color:#efccc6;}
.status-panel.neutral{background:#eff1ea;color:#536358;border-color:#e1e5da;}
.verified{background:#e1f0dc;color:#225329;border-radius:8px;padding:8px 11px;font-weight:650;font-size:13px;margin:5px 0;}
.empty-preview{display:flex;flex-direction:column;justify-content:center;align-items:center;gap:7px;min-height:165px;padding:14px;border-radius:10px;background:#edf3e8;color:#375841;text-align:center;}
.empty-preview .leaf{font-size:43px;line-height:1.15;}
.empty-preview strong{font-size:16px;}
.empty-preview small{max-width:235px;color:#5d6d60;}
.classes-section{display:grid;grid-template-columns:minmax(190px,1.2fr) minmax(0,2.8fr);align-items:center;gap:20px;padding:17px 20px;background:#edf3e8;border:1px solid #e0e8db;border-radius:14px;margin:9px 0;}
.classes-copy h3,.chart-card h3{font-size:23px;font-weight:800;color:var(--forest);letter-spacing:-.5px;margin:0 0 6px;padding:0;}
.classes-copy p,.chart-card p{font-size:14px;line-height:1.45;color:#425348;margin:0 0 8px;}
.classes-copy small{font-size:11px;line-height:1.4;color:#607063;}
.class-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;}
.class-tile{background:#fffefa;border:1px solid #dce6d6;border-radius:10px;overflow:hidden;text-align:center;box-shadow:0 1px 3px #18341b09;}
.class-photo{aspect-ratio:174/103;background-color:#cbdcbc;background-image:var(--class-sprite);
             background-size:911.5% 963.1%;background-repeat:no-repeat;}
.class-name{color:var(--forest);font-size:13px;font-weight:750;padding:8px 3px;line-height:1.2;}
.chart-card{border:1px solid var(--line);border-radius:14px;padding:18px 22px;background:var(--card);margin:9px 0;}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0;color:#405246;font-size:12px}
.legend span{display:flex;align-items:center;gap:6px}.legend i{display:block;width:12px;height:12px;border-radius:3px;}
.rf{background:#347a35}.cnn{background:#91bf69;}
.chart-row{display:grid;grid-template-columns:minmax(115px,180px) minmax(0,1fr);gap:12px;align-items:center;border-top:1px solid #edf0e8;padding:9px 0;}
.chart-label{font-size:13px;font-weight:650;color:var(--ink);overflow-wrap:anywhere;}
.pair{display:grid;gap:5px}.bar-line{display:grid;grid-template-columns:minmax(0,1fr) 68px;align-items:center;gap:9px;}
.bar-line span{font-size:12px;color:#3c5140;text-align:right;font-variant-numeric:tabular-nums;}
.bar-track{height:9px}.bar{height:100%;border-radius:9px;}
.performance-layout{display:grid;grid-template-columns:minmax(180px,1fr) minmax(0,2.1fr);align-items:center;gap:22px;}
.performance-layout .legend{flex-direction:column;gap:8px;}
.vchart{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;align-items:end;padding-top:22px;}
.vchart-group{min-width:0;text-align:center;}
.vbars{height:130px;display:flex;justify-content:center;align-items:end;gap:5px;border-bottom:1px solid #9ba99a;}
.vbar-slot{height:100%;width:39%;max-width:52px;display:flex;align-items:end;position:relative;}
.vbar{width:100%;border-radius:4px 4px 0 0;position:relative;}
.vbar-value{position:absolute;top:-17px;left:50%;transform:translateX(-50%);font-size:10px;font-weight:750;color:#29452f;white-space:nowrap;font-variant-numeric:tabular-nums;}
.vchart-label{min-height:32px;font-size:11px;color:var(--ink);font-weight:650;line-height:1.15;margin-top:7px;overflow-wrap:anywhere;}
.metric-table-wrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:12px;}
.metric-table{width:100%;border-collapse:collapse;font-size:14px;color:var(--ink);margin:0;}
.metric-table th,.metric-table td{padding:12px 15px;border:0;border-bottom:1px solid #e7ece2;text-align:left;}
.metric-table thead th{background:#deebd6;color:var(--forest);}
.metric-table tbody th{font-weight:650;}
.footer-note{font-size:12px;color:#5a6b60;text-align:center;padding:20px 8px 5px;border-top:1px solid var(--line);margin-top:17px;}
@media(max-width:900px){
  .block-container{padding:1.8rem 1rem;}
  .hero{padding:20px;min-height:145px;background-image:linear-gradient(90deg,#faf9f5 0%,rgba(250,249,245,.92) 70%,rgba(250,249,245,.4) 100%),var(--hero-photo);}
  .hero-copy{max-width:100%;}
  .classes-section,.performance-layout{grid-template-columns:1fr;gap:12px;}
  .class-grid{grid-template-columns:repeat(5,minmax(0,1fr));}
}
@media(max-width:560px){
  .block-container{padding:1.5rem .8rem;}
  .brand{font-size:24px;}
  .hero h1{font-size:29px;letter-spacing:-.7px;}
  .hero p{font-size:13px;}
  .stTabs [data-baseweb="tab"]{padding:6px 10px;}
  .class-grid{grid-template-columns:repeat(2,minmax(0,1fr));}
  .chart-card{padding:13px;}
  .vchart{grid-template-columns:repeat(2,minmax(0,1fr));row-gap:22px;}
  .chart-row{grid-template-columns:1fr;gap:5px;}
  .model-body{padding:13px;}
}
</style>
""")

# Keep sample labels in their training order; predictions require the saved list.
class_error = None
try:
    class_names = read_json(CLASS_PATH)
    if not isinstance(class_names, list) or len(class_names) != 5 or set(class_names) != set(CLASSES):
        raise ValueError("Unexpected saved class names.")
except (OSError, ValueError, TypeError) as exc:
    class_names = CLASSES
    class_error = exc

try:
    gate_config = read_gate_config()
    if not GATE_PATH.is_file():
        raise FileNotFoundError("Leaf validator model is missing.")
    gate_error = None
except (OSError, ValueError, TypeError) as exc:
    gate_config = None
    gate_error = exc
metric_rows = load_metric_rows()

markup('<header class="brand"><span class="brand-mark">🌿</span><span>TomatoPataQA</span></header>')
diagnosis, evaluation, about = st.tabs(["Diagnosis", "Model Performance", "About"])

with diagnosis:
    markup("""<section class="hero"><div class="hero-copy">
      <h1>Tomato Leaf Disease Detection</h1>
      <p>Dual-model classification of tomato leaf images using Random Forest and MobileNetV2 CNN.</p>
      <div class="hero-rule"></div></div></section>""")

    input_col, results_col = st.columns([1, 2.1], gap="medium")
    result = None
    rejected = False
    with input_col:
        with st.container(border=True):
            st.markdown("**Leaf image**")
            uploaded = st.file_uploader("Upload a tomato leaf image (dataset or new photo)",
                                        type=["jpg", "jpeg", "png", "webp"],
                                        label_visibility="collapsed")
            if gate_error is not None:
                st.error("Leaf validator files are missing or invalid. Run the validator Colab notebook and copy both model files.")
            if uploaded is None:
                markup("""<div class="empty-preview"><span class="leaf">🌿</span>
                   <strong>Upload a tomato leaf image</strong>
                   <small>Use a clear close-up of a tomato leaf, including a new phone or dataset photo.</small></div>""")
            elif gate_error is None:
                raw = uploaded.getvalue()
                try:
                    image = open_rgb(raw)
                    st.image(image, use_container_width=True, caption=uploaded.name)
                    with st.spinner("Checking whether this is a tomato leaf..."):
                        score = leaf_score(image, load_leaf_validator(), gate_config)
                    st.caption(f"Tomato-leaf validator score: {score:.1%} · Required: {gate_config['threshold']:.1%}")
                    if score < gate_config["threshold"]:
                        rejected = True
                        st.error("Not recognized as a tomato leaf. Please upload a clear tomato leaf close-up.")
                    else:
                        markup('<div class="verified">✓ Tomato leaf accepted by validator</div>')
                        if class_error is not None:
                            raise ValueError("Saved class_names.json missing or invalid.")
                        if not CNN_PATH.is_file() or not RF_PATH.is_file():
                            raise FileNotFoundError("The trained disease model files are missing.")
                        with st.spinner("Both disease models are analyzing the leaf..."):
                            result = predict_both(raw, class_names, load_models())
                except Exception as exc:
                    st.error(f"Could not validate or predict this image: {exc}")

    with results_col:
        st.markdown("**Prediction comparison**")
        rf_col, cnn_col = st.columns(2, gap="medium")
        if result is not None:
            _, rf_scores, cnn_scores = result
            rf_id, cnn_id = int(np.argmax(rf_scores)), int(np.argmax(cnn_scores))
            with rf_col:
                model_card("Random Forest", "Machine Learning", class_names[rf_id], rf_scores[rf_id])
            with cnn_col:
                model_card("MobileNetV2 CNN", "Deep Learning", class_names[cnn_id], cnn_scores[cnn_id])
            if rf_id == cnn_id:
                status_panel(f"✓ Model agreement: Both models predict {class_names[rf_id]}.", "success")
            else:
                status_panel("⚠ Model disagreement: the two models predict different classes. Review the image.", "warning")
            st.caption("Predictions are restricted to the five supported labels. Other tomato diseases may be misclassified.")
        else:
            with rf_col:
                model_card("Random Forest", "Machine Learning")
            with cnn_col:
                model_card("MobileNetV2 CNN", "Deep Learning")
            if rejected:
                status_panel("Prediction blocked. The image was not recognized confidently as a tomato leaf.", "error")
            elif uploaded is not None:
                status_panel("No prediction available. Check the upload panel.", "warning")
            else:
                status_panel("Upload a clear tomato leaf photo to compare both disease models.")

    render_classes(class_names)

    if result is not None:
        with st.expander("Class-wise prediction confidence", expanded=False):
            render_paired_chart("Class-wise probability",
                                [(name, float(a), float(b)) for name, a, b in
                                 zip(class_names, rf_scores, cnn_scores)],
                                "Scores for the uploaded image, not test-set accuracy.")
    render_performance(metric_rows)

with evaluation:
    st.header("Model Performance")
    render_performance(metric_rows, detailed=True)

with about:
    st.header("About TomatoPataQA")
    left, mid, right = st.columns(3)
    left.metric("Disease models", 2)
    mid.metric("Supported classes", len(class_names))
    right.metric("Leaf validator", "Ready" if gate_error is None else "Missing")
    st.markdown("""
    **Random Forest — Machine Learning**

    Classifies the learned image embeddings obtained from MobileNetV2.

    **MobileNetV2 CNN — Deep Learning**

    A convolutional neural network trained to classify five tomato leaf categories.

    **Input validation**

    A separately trained binary tomato-leaf validator checks visual content before
    either disease prediction runs. New photos may be accepted; other or uncertain
    images are rejected. It does not compare exact file hashes.

    **Validator sources:** TomatoPataQA, [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)
    and [Caltech101](https://www.tensorflow.org/datasets/catalog/caltech101).

    **Dataset:** [TomatoPataQA](https://data.mendeley.com/datasets/9tnkrcpy59/1)
    """)
    if gate_config is not None and "test_tomato_acceptance" in gate_config and "test_other_rejection" in gate_config:
        st.caption(f"Validator held-out evaluation: tomato acceptance {gate_config['test_tomato_acceptance']:.1%}; "
                   f"other-image rejection {gate_config['test_other_rejection']:.1%}.")
    st.caption("Only five disease labels are supported. The validator and disease predictions can make mistakes, especially on unfamiliar field photos or diseases.")

markup("""<footer class="footer-note">TomatoPataQA · Dual-model academic demonstration ·
  Predictions are not a substitute for diagnosis by an agricultural expert.</footer>""")
