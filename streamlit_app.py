import hashlib from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
CNN_PATH = MODEL_DIR / "cnn_tomatopataqa.keras"
RF_PATH = MODEL_DIR / "random_forest_tomatopataqa.joblib"
CLASS_PATH = MODEL_DIR / "class_names.json"
METRICS_PATH = REPORT_DIR / "metrics.json"
IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="TomatoPataQA Dual Model",
    page_icon="🍅",
    layout="wide"
)


@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model(CNN_PATH, compile=False)
    embedding_model = tf.keras.Model(
        inputs=cnn.input,
        outputs=cnn.get_layer("embedding").output
    )
    rf = joblib.load(RF_PATH)
    return cnn, embedding_model, rf


def read_json(path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


st.title("🍅 Tomato Leaf Disease Detection")
st.caption("One image • Two models • Side-by-side prediction comparison")

if not CNN_PATH.exists() or not RF_PATH.exists():
    st.error("Trained models are missing. Run the supplied Colab notebook first.")
    st.info("Copy the notebook-generated ZIP's models/ and reports/ folders into this project.")
    st.stop()

try:
    cnn, embedding_model, rf = load_models()
    class_names = read_json(CLASS_PATH, [
        "Healthy", "Early Blight", "Late Blight", "Leaf Curl", "Mosaic"
    ])
except Exception as error:
    st.error("Could not load the trained models.")
    st.exception(error)
    st.stop()

uploaded = st.file_uploader(
    "Upload a tomato leaf image",
    type=["jpg", "jpeg", "png", "webp"]
)
if uploaded is not None:
    allowed_path = MODEL_DIR / "allowed_images_sha256.json"

    try:
        allowed_hashes = set(json.loads(
            allowed_path.read_text(encoding="utf-8")
        ))
    except Exception:
        st.error("Dataset validation file is missing or invalid.")
        st.stop()

    uploaded_hash = hashlib.sha256(
        uploaded.getvalue()
    ).hexdigest()

    if uploaded_hash not in allowed_hashes:
        st.error(
            "Invalid image! Please upload an original "
            "image from the TomatoPataQA dataset."
        )
        st.stop()
if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32)[None, ...]

        with st.spinner("Random Forest and CNN are predicting..."):
            cnn_scores = cnn.predict(image_array, verbose=0)[0]
            embedding = embedding_model.predict(image_array, verbose=0)
            raw_rf = rf.predict_proba(embedding)[0]

        rf_scores = np.zeros(len(class_names), dtype=np.float32)
        for index, class_id in enumerate(rf.classes_):
            rf_scores[int(class_id)] = float(raw_rf[index])

        rf_id = int(np.argmax(rf_scores))
        cnn_id = int(np.argmax(cnn_scores))

        image_col, result_col = st.columns([1, 2])
        with image_col:
            st.image(image, caption="Uploaded leaf", use_container_width=True)
        with result_col:
            st.subheader("Prediction comparison")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Machine Learning — Random Forest**")
                st.success(class_names[rf_id])
                st.metric("Probability", f"{rf_scores[rf_id] * 100:.2f}%")
            with col2:
                st.markdown("**Deep Learning — MobileNetV2 CNN**")
                st.success(class_names[cnn_id])
                st.metric("Probability", f"{cnn_scores[cnn_id] * 100:.2f}%")

            if rf_id == cnn_id:
                st.success(f"Both models agree: {class_names[rf_id]}")
            else:
                st.warning("The models disagree. Review the image and seek expert advice.")

        probability_table = pd.DataFrame({
            "Class": class_names,
            "Random Forest": rf_scores,
            "CNN": cnn_scores
        })
        st.subheader("Class-wise probability")
        st.bar_chart(probability_table.set_index("Class"))
        st.dataframe(
            probability_table.style.format({
                "Random Forest": "{:.4f}",
                "CNN": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )
    except Exception as error:
        st.error("Could not process this image.")
        st.exception(error)

st.divider()
st.subheader("Test-set performance")
metrics = read_json(METRICS_PATH, {})
rows = []
for key, name in [("random_forest", "Random Forest"), ("cnn", "MobileNetV2 CNN")]:
    if key in metrics:
        rows.append({"Model": name, **metrics[key]})

if rows:
    frame = pd.DataFrame(rows)
    st.dataframe(
        frame.style.format({
            "Accuracy": "{:.4f}",
            "Precision (Macro)": "{:.4f}",
            "Recall (Macro)": "{:.4f}",
            "F1-score (Macro)": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )
    st.bar_chart(frame.set_index("Model"))
else:
    st.info("Training metrics will appear here after running the Colab notebook.")

st.caption(
    "Academic demonstration for five TomatoPataQA benchmark classes only. "
    "This prediction is not a substitute for diagnosis by an agricultural expert."
)
