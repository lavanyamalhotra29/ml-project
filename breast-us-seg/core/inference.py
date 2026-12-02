"""
Inference pipeline: image bytes -> preprocessing -> model -> mask + stats.

Preprocessing matches the notebook exactly:
    grayscale -> resize to 128x128 -> divide by 255 -> shape (1, 128, 128, 1)
"""
from __future__ import annotations

import base64
import logging
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger("segmenter")

IMG_SIZE = 128
MAX_UPLOAD_SIDE = 4096  # refuse absurdly large images


class ModelNotLoaded(RuntimeError):
    pass


class BadImage(ValueError):
    pass


@dataclass
class Prediction:
    lesion_detected: bool
    lesion_area_pct: float
    num_regions: int
    max_probability: float
    mean_probability_in_mask: float
    bbox: list[int] | None  # [x, y, w, h] in original image pixels
    threshold: float
    inference_ms: float
    image_size: list[int]  # [w, h]
    original_png: str = field(repr=False)
    mask_png: str = field(repr=False)
    overlay_png: str = field(repr=False)
    heatmap_png: str = field(repr=False)


def _png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def decode_image(data: bytes) -> np.ndarray:
    """Bytes -> grayscale uint8 image (H, W)."""
    if not data:
        raise BadImage("Empty file.")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise BadImage("Could not read the image. Upload a PNG, JPG or BMP file.")
    h, w = img.shape[:2]
    if max(h, w) > MAX_UPLOAD_SIDE:
        raise BadImage(f"Image too large ({w}x{h}). Max side is {MAX_UPLOAD_SIDE}px.")
    if min(h, w) < 16:
        raise BadImage("Image too small.")
    return img


def preprocess(gray: np.ndarray) -> np.ndarray:
    x = cv2.resize(gray, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    return x[np.newaxis, ..., np.newaxis]


class Segmenter:
    """Wraps the Keras model. `model` can be injected (used by tests)."""

    def __init__(self, model=None):
        self.model = model
        self.load_error: str | None = None
        self.weights_path: str | None = None

    # ------------------------------------------------------------ loading
    def load(self, path: str) -> None:
        self.weights_path = path
        if not os.path.exists(path):
            self.load_error = (
                f"Weights file not found at '{path}'. Export it from Colab "
                "(see README, step 1) and put it in the weights/ folder."
            )
            log.warning(self.load_error)
            return
        try:
            import tensorflow as tf  # heavy import, done lazily

            from .model_arch import CUSTOM_OBJECTS, Residual_MS_ZCP_UNet

            if path.endswith(".keras"):
                # Full model saved with model.save("x.keras"). Lambda layers
                # need safe_mode=False to deserialize.
                model = tf.keras.models.load_model(
                    path, custom_objects=CUSTOM_OBJECTS, compile=False, safe_mode=False
                )
            else:
                # .h5 / .weights.h5 -> rebuild the graph and load weights.
                # Works for both model.save_weights(...) files and full-model
                # best_model.h5 files written by ModelCheckpoint.
                model = Residual_MS_ZCP_UNet((IMG_SIZE, IMG_SIZE, 1))
                model.load_weights(path)

            # warm-up so the first real request is fast
            model.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 1), np.float32), verbose=0)
            self.model = model
            self.load_error = None
            log.info("Model loaded from %s", path)
        except Exception as e:  # noqa: BLE001
            self.load_error = f"Failed to load model from '{path}': {e}"
            log.exception(self.load_error)

    @property
    def ready(self) -> bool:
        return self.model is not None

    # ------------------------------------------------------------ predict
    def _predict_prob(self, x: np.ndarray) -> np.ndarray:
        out = self.model.predict(x, verbose=0) if _accepts_verbose(self.model) else self.model.predict(x)
        return np.asarray(out, dtype=np.float32)[0, ..., 0]  # (128, 128)

    def predict(self, data: bytes, threshold: float = 0.5, min_region_pct: float = 0.05) -> Prediction:
        """For the REST API: same as segment() but images are base64 PNG data URLs."""
        stats, imgs = self.segment(data, threshold, min_region_pct)
        return Prediction(**stats, **{f"{k}_png": _png_b64(v) for k, v in imgs.items()})

    def segment(self, data: bytes, threshold: float = 0.5, min_region_pct: float = 0.05):
        """Returns (stats: dict, images: dict of BGR/gray uint8 numpy arrays).
        images keys: original, mask, overlay, heatmap."""
        if not self.ready:
            raise ModelNotLoaded(self.load_error or "Model not loaded.")
        if not 0.05 <= threshold <= 0.95:
            raise BadImage("Threshold must be between 0.05 and 0.95.")

        gray = decode_image(data)
        h, w = gray.shape

        t0 = time.perf_counter()
        prob_small = self._predict_prob(preprocess(gray))
        inference_ms = (time.perf_counter() - t0) * 1000

        # upscale probability map back to the original resolution
        prob = cv2.resize(prob_small, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (prob > threshold).astype(np.uint8)

        # drop tiny speckles (< min_region_pct % of the image)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_px = (min_region_pct / 100.0) * h * w
        keep = np.zeros_like(mask)
        regions = 0
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_px:
                keep[labels == i] = 1
                regions += 1
        mask = keep

        area_px = int(mask.sum())
        detected = area_px > 0
        bbox = None
        if detected:
            ys, xs = np.where(mask > 0)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]

        # ---- visualisations
        base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        mask_img = (mask * 255).astype(np.uint8)

        overlay = base.copy()
        tint = np.zeros_like(base)
        tint[:, :] = (60, 60, 230)  # red-ish (BGR)
        m3 = mask.astype(bool)
        overlay[m3] = cv2.addWeighted(base, 0.55, tint, 0.45, 0)[m3]
        contours, _ = cv2.findContours(mask_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thick = max(1, round(min(h, w) / 200))
        cv2.drawContours(overlay, contours, -1, (80, 255, 255), thick)

        heat = cv2.applyColorMap((np.clip(prob, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heatmap = cv2.addWeighted(base, 0.4, heat, 0.6, 0)

        stats = dict(
            lesion_detected=detected,
            lesion_area_pct=round(100.0 * area_px / (h * w), 2),
            num_regions=regions,
            max_probability=round(float(prob.max()), 4),
            mean_probability_in_mask=round(float(prob[m3].mean()), 4) if detected else 0.0,
            bbox=bbox,
            threshold=threshold,
            inference_ms=round(inference_ms, 1),
            image_size=[w, h],
        )
        images = dict(original=gray, mask=mask_img, overlay=overlay, heatmap=heatmap)
        return stats, images


def to_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _accepts_verbose(model) -> bool:
    # real Keras models accept verbose=; simple test stubs may not
    return hasattr(model, "layers")
