"""
SonoSeg — Streamlit app for the Residual Multi-Scale ZCP U-Net.

Run locally:      streamlit run streamlit_app.py
Deploy:           Streamlit Community Cloud -> New app -> main file = streamlit_app.py

Weights are read from weights/residual_ms_zcp.weights.h5. If that file is not
in the repo, set WEIGHTS_URL (in Streamlit "Secrets" or as an env variable) to a
direct download link, e.g. a GitHub Release asset, and it is downloaded on first start.
"""
import os
import urllib.request
from pathlib import Path

import streamlit as st

from core.inference import BadImage, ModelNotLoaded, Segmenter, bgr_to_rgb, to_png_bytes

ROOT = Path(__file__).parent
WEIGHTS_PATH = Path(os.getenv("MODEL_PATH", ROOT / "weights" / "residual_ms_zcp.weights.h5"))

METRICS = [
    # subset, dice, iou, pixel accuracy  (from the training notebook)
    ("Overall (validation)", 0.9277, 0.8658, 0.9881),
    ("Malignant", 0.9514, 0.9074, 0.9853),
    ("Benign", 0.9525, 0.9095, 0.9936),
    ("Normal*", 0.0316, 0.0316, 0.9996),
]

st.set_page_config(page_title="SonoSeg · Breast Ultrasound Segmentation", page_icon="🩺", layout="wide")


# ------------------------------------------------------------------ model
def _secret(name: str):
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets.toml present
        return None


@st.cache_resource(show_spinner="Loading model (first start takes ~30 s)…")
def get_segmenter() -> Segmenter:
    url = os.getenv("WEIGHTS_URL") or _secret("WEIGHTS_URL")
    if not WEIGHTS_PATH.exists() and url:
        WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = WEIGHTS_PATH.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(WEIGHTS_PATH)
    seg = Segmenter()
    seg.load(str(WEIGHTS_PATH))
    return seg


segmenter = get_segmenter()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🩺 SonoSeg")
    st.caption("Residual Multi-Scale ZCP U-Net")
    if segmenter.ready:
        st.success("Model loaded", icon="✅")
    else:
        st.error(segmenter.load_error or "Model not loaded", icon="⚠️")

    st.subheader("Settings")
    threshold = st.slider(
        "Mask threshold", 0.05, 0.95, 0.50, 0.05,
        help="Pixels whose lesion probability is above this value go into the mask. Lower = more sensitive.",
    )
    min_region = st.slider(
        "Ignore regions smaller than (% of image)", 0.0, 2.0, 0.05, 0.05,
        help="Removes tiny speckles from the predicted mask.",
    )
    st.divider()
    st.caption("**Not for clinical use.** Research and educational prototype only; not a medical device.")

# ------------------------------------------------------------------ main
st.title("Breast ultrasound lesion segmentation")
st.write("Upload a breast ultrasound scan. The model outlines suspected lesion regions and reports their size and confidence.")

tab_analyze, tab_model = st.tabs(["🔍 Analyze", "📊 Model & results"])

with tab_analyze:
    uploaded = st.file_uploader("Ultrasound image", type=["png", "jpg", "jpeg", "bmp"])

    if uploaded is None:
        st.info("Upload an image to get started. The BUSI dataset images used for training work well.")
    elif not segmenter.ready:
        st.warning("The model isn't loaded, so predictions are unavailable. See the sidebar for details.")
    else:
        try:
            stats, imgs = segmenter.segment(uploaded.getvalue(), threshold=threshold, min_region_pct=min_region)
        except (BadImage, ModelNotLoaded) as e:
            st.error(str(e))
            st.stop()

        if stats["lesion_detected"]:
            n = stats["num_regions"]
            st.error(
                f"**Lesion region detected** · {n} region{'s' if n > 1 else ''} covering "
                f"{stats['lesion_area_pct']}% of the image",
                icon="🔴",
            )
        else:
            st.success(f"**No lesion region detected** at threshold {threshold:.2f}", icon="🟢")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lesion area", f"{stats['lesion_area_pct']}%")
        c2.metric("Mean confidence", f"{stats['mean_probability_in_mask'] * 100:.1f}%" if stats["lesion_detected"] else "–")
        c3.metric("Peak probability", f"{stats['max_probability'] * 100:.1f}%")
        c4.metric("Inference time", f"{stats['inference_ms']:.0f} ms")

        cols = st.columns(4)
        for col, (key, caption) in zip(cols, [
            ("original", "Original"), ("mask", "Predicted mask"),
            ("heatmap", "Probability map"), ("overlay", "Overlay"),
        ]):
            col.image(bgr_to_rgb(imgs[key]), caption=caption, width="stretch")

        base = Path(uploaded.name).stem
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("⬇ Download overlay", to_png_bytes(imgs["overlay"]), f"{base}_overlay.png", "image/png")
        d2.download_button("⬇ Download mask", to_png_bytes(imgs["mask"]), f"{base}_mask.png", "image/png")

        with st.expander("Details"):
            st.json(stats)

with tab_model:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Validation results")
        st.table({
            "Subset": [m[0] for m in METRICS],
            "Dice": [f"{m[1]:.4f}" for m in METRICS],
            "IoU": [f"{m[2]:.4f}" for m in METRICS],
            "Pixel accuracy": [f"{m[3]:.4f}" for m in METRICS],
        })
        st.caption(
            "*Normal scans have empty ground-truth masks, so Dice/IoU are near zero by definition. "
            "The 99.96% pixel accuracy shows the model correctly predicts no lesion on them."
        )
    with right:
        st.subheader("Architecture")
        st.markdown(
            """
- **Multi-scale block**: parallel 3×3, 5×5, 7×7 and dilated 3×3 convolutions
- **Residual blocks** with a 1×1 projection shortcut
- **ZCP attention**: channel attention followed by Z-pool spatial attention
- **U-Net** encoder/decoder (32 → 512 filters) with skip connections
- **Output**: 1×1 conv + sigmoid, per-pixel lesion probability
            """
        )
        st.markdown(
            "| | |\n|---|---|\n"
            "| Parameters | 12,916,593 |\n| Input | 128×128 grayscale |\n"
            "| Loss | BCE + Dice |\n| Optimizer | Adam, batch 16 |\n"
            "| Augmentation | 90° rotation |\n| Train / val | 2,494 / 312 images |"
        )
