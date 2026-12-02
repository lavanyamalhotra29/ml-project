"""Tests for the inference pipeline using a stub model (no TensorFlow needed).
Run:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.inference import BadImage, ModelNotLoaded, Segmenter  # noqa: E402


class BlobModel:
    """Predicts a bright circular 'lesion' in the centre of the image."""
    def predict(self, x):
        assert x.shape == (1, 128, 128, 1) and x.dtype == np.float32
        yy, xx = np.mgrid[:128, :128]
        p = np.exp(-(((yy - 64) ** 2 + (xx - 64) ** 2) / (2 * 15 ** 2)))
        return p[None, ..., None].astype(np.float32)


class EmptyModel:
    def predict(self, x):
        return np.zeros((1, 128, 128, 1), np.float32)


def png(w=300, h=220, color=False):
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3) if color else (h, w), dtype=np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def test_lesion_detected_and_sizes():
    stats, imgs = Segmenter(BlobModel()).segment(png(), threshold=0.5)
    assert stats["lesion_detected"] and stats["num_regions"] == 1
    assert 0 < stats["lesion_area_pct"] < 50
    assert stats["image_size"] == [300, 220]
    assert imgs["mask"].shape == (220, 300)
    assert imgs["overlay"].shape == (220, 300, 3)
    x, y, w, h = stats["bbox"]
    assert abs((x + w / 2) - 150) < 5 and abs((y + h / 2) - 110) < 5


def test_lower_threshold_grows_mask():
    s = Segmenter(BlobModel())
    hi, _ = s.segment(png(), threshold=0.8)
    lo, _ = s.segment(png(), threshold=0.2)
    assert lo["lesion_area_pct"] > hi["lesion_area_pct"]


def test_no_lesion():
    stats, _ = Segmenter(EmptyModel()).segment(png(color=True))
    assert not stats["lesion_detected"] and stats["bbox"] is None and stats["lesion_area_pct"] == 0


def test_api_payload_is_base64():
    p = Segmenter(BlobModel()).predict(png())
    for f in (p.original_png, p.mask_png, p.overlay_png, p.heatmap_png):
        assert f.startswith("data:image/png;base64,")


def test_errors():
    with pytest.raises(BadImage):
        Segmenter(BlobModel()).segment(b"not an image")
    with pytest.raises(ModelNotLoaded):
        Segmenter().segment(png())


def test_missing_weights_gives_helpful_error(tmp_path):
    s = Segmenter()
    s.load(str(tmp_path / "nope.weights.h5"))
    assert not s.ready and "not found" in s.load_error
