"""
Fetal ultrasound multi-task demo backend (Streamlit).

Each model takes a 224x224x3 image (raw 0-255 floats; the models rescale internally)
and returns:
  cls : (6,)     softmax over plane classes
  lm  : (10, 2)  sigmoid (x, y) in 0-1 -> 5 landmark pairs (BPD, OFD, TAD, APAD, FL)
"""
import io
import time
from pathlib import Path

import numpy as np
import base64
import math
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

import keras
from keras import layers

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models"
IMG_SIZE = 224

# ---------------------------------------------------------------------------
# CONFIG - edit these three things
# ---------------------------------------------------------------------------
# To add your third (CNN) model: drop the .keras file in models/ and uncomment/edit the last entry.
MODELS = {
    "effnetb0": {"label": "EfficientNetB0 (pretrained)", "file": "effnetb0_lambda300_final.keras"},
    "hybrid":   {"label": "Hybrid CNN-Transformer",      "file": "hybrid_lambda300_lowlr_final.keras"},
    # "cnn":    {"label": "Custom CNN",                  "file": "cnn_final.keras"},
}

# MUST match the label order used in training (e.g. the order of your class index mapping).
# These are placeholders - check them against your data pipeline!
CLASS_NAMES = ["Fetal abdomen", "Fetal brain", "Fetal femur", "Fetal thorax", "Maternal cervix", "Other"]

# Model outputs 10 points = 5 consecutive pairs. Check the order matches your annotation files.
LANDMARK_NAMES = ["BPD", "OFD", "TAD", "APAD", "FL"]

## new edit
# Which measurement lines belong to which predicted plane
PLANE_LANDMARKS = {
    "Fetal brain":   ["BPD", "OFD"],
    "Fetal abdomen": ["TAD", "APAD"],
    "Fetal femur":   ["FL"],
    # Fetal thorax, Maternal cervix, Other: no lines
}
# ---------------------------------------------------------------------------


@keras.saving.register_keras_serializable(package="fetal")
class AddPositionEmbedding(layers.Layer):
    """Custom layer used by the hybrid model.
    If loading the hybrid fails with a weight-shape error, replace this with the exact
    definition from your training notebook."""

    def __init__(self, num_tokens, dim, **kwargs):
        super().__init__(**kwargs)
        self.num_tokens = num_tokens
        self.dim = dim

    def build(self, input_shape):
        self.pos = self.add_weight(
            name="pos", shape=(1, self.num_tokens, self.dim), initializer="zeros"
        )

    def call(self, x):
        return x + self.pos

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_tokens": self.num_tokens, "dim": self.dim})
        return cfg





def model_path(key):
    return MODEL_DIR / MODELS[key]["file"]


@st.cache_resource
def get_model(key):
    return keras.saving.load_model(
        model_path(key), compile=False,
        custom_objects={"AddPositionEmbedding": AddPositionEmbedding},
    )


def preprocess(file_bytes):
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    arr = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype="float32")
    return arr[None, ...], (w, h)


def run_model(key, x, orig_size, mm_per_pixel=None):
    model = get_model(key)
    t0 = time.time()
    out = model(x, training=False)
    if isinstance(out, dict):
        cls, lm = out["cls"], out["lm"]
    else:  # list/tuple -> map by output name
        d = dict(zip(model.output_names, out))
        cls, lm = d["cls"], d["lm"]
    cls = np.asarray(cls)[0]
    lm = np.asarray(lm)[0]  # (10, 2), normalised x,y
    ms = round((time.time() - t0) * 1000)

    w, h = orig_size
    order = np.argsort(cls)[::-1]
    landmarks = []
    for i, name in enumerate(LANDMARK_NAMES):
        p1, p2 = lm[2 * i], lm[2 * i + 1]
        length_px = float(np.hypot((p2[0] - p1[0]) * w, (p2[1] - p1[1]) * h))
        landmarks.append({
            "name": name,
            "p1": {"x": float(p1[0]), "y": float(p1[1])},
            "p2": {"x": float(p2[0]), "y": float(p2[1])},
            "length_px": round(length_px, 1),
            "length_mm": round(length_px * mm_per_pixel, 1) if mm_per_pixel else None,
        })
      ## new edit
    top = CLASS_NAMES[int(order[0])]
    landmarks = [l for l in landmarks if l["name"] in PLANE_LANDMARKS.get(top, [])]
    return {
        "model": key,
        "label": MODELS[key]["label"],
        "time_ms": ms,
        "classification": {
            "top": CLASS_NAMES[int(order[0])],
            "confidence": float(cls[order[0]]),
            "probs": [{"label": CLASS_NAMES[int(i)], "p": float(cls[i])} for i in order],
        },
        "landmarks": landmarks,
    }


def predict(payload):
    try:
        choice = payload.get("model", "all")
        mm = float(payload.get("mm_per_pixel") or 0) or None
        if mm is not None and (not math.isfinite(mm) or mm < 0):
            raise ValueError("mm per pixel must be finite and positive.")
        keys = [k for k in MODELS if model_path(k).exists()] if choice == "all" else [choice]
        if not keys:
            raise ValueError("No model files found in models/.")
        for k in keys:
            if k not in MODELS or not model_path(k).exists():
                raise ValueError(f"Unknown or missing model '{k}'.")
        raw = base64.b64decode(payload["image"], validate=True)
        x, size = preprocess(raw)
        results = []
        for k in keys:
            try:
                results.append(run_model(k, x, size, mm))
            except Exception as e:
                results.append({"model": k, "label": MODELS[k]["label"], "error": str(e)})
        return {"image": {"width": size[0], "height": size[1]}, "results": results}
    except Exception as e:
        return {"error": str(e)}

st.set_page_config(page_title="Foetal Ultrasound Analysis", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
.stApp {background: transparent;}
[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer {display:none !important;}
[data-testid="stMainBlockContainer"], .block-container {padding:0 !important; max-width:none !important;}
iframe {display:block; border:0;}
</style>""", unsafe_allow_html=True)
ui = components.declare_component("foetal_ui", path=str(BASE / "frontend"))
if "prediction_response" not in st.session_state:
    st.session_state.prediction_response = None
models = [{"key": k, "label": v["label"], "available": model_path(k).exists()} for k, v in MODELS.items()]
request = ui(models=models, response=st.session_state.prediction_response, key="original_ui", default=None)
if isinstance(request, dict) and request.get("id") and request["id"] != (st.session_state.prediction_response or {}).get("id"):
    st.session_state.prediction_response = {"id": request["id"], **predict(request)}
    st.rerun()
