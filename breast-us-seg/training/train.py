"""
Training script: the notebook as a reusable script.

Example (Colab):
    !git clone <your-repo-url> && cd <repo>
    !python training/train.py --data "/content/drive/MyDrive/Breast Cancer Dataset" --epochs 100

Expected dataset layout (same folders as the notebook):
    <data>/Image melignant  + <data>/Mask melignant
    <data>/Image normal     + <data>/Mask normal
    <data>/Images           + <data>/Mask
    <data>/Images benign    + <data>/Mask benign
Mask files are named  <image_name>_mask.png

Output: weights/residual_ms_zcp.weights.h5  (this is the file the app loads)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.model_arch import (  # noqa: E402
    IMG_SIZE, Residual_MS_ZCP_UNet, dice_coef, hybrid_loss, iou,
)

SUBSETS = {
    "malignant": ("Image melignant", "Mask melignant"),
    "normal": ("Image normal", "Mask normal"),
    "full": ("Images", "Mask"),
    "benign": ("Images benign", "Mask benign"),
}


def load_data(img_dir, mask_dir):
    images, masks = [], []
    for name in sorted(os.listdir(img_dir)):
        mask_path = os.path.join(mask_dir, name.replace(".png", "_mask.png"))
        if not os.path.exists(mask_path):
            continue
        img = cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        images.append((cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0)[..., np.newaxis])
        masks.append((cv2.resize(mask, (IMG_SIZE, IMG_SIZE)) / 255.0)[..., np.newaxis])
    return np.array(images, np.float32), np.array(masks, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Dataset root folder")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "weights" / "residual_ms_zcp.weights.h5"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    data = {}
    for key, (img_sub, mask_sub) in SUBSETS.items():
        img_dir, mask_dir = os.path.join(args.data, img_sub), os.path.join(args.data, mask_sub)
        if os.path.isdir(img_dir) and os.path.isdir(mask_dir):
            data[key] = load_data(img_dir, mask_dir)
            print(f"{key:10s}: {len(data[key][0])} images")
        else:
            print(f"{key:10s}: folder missing, skipped")
    if not data:
        sys.exit("No data found. Check --data path.")

    X = np.concatenate([d[0] for d in data.values()])
    y = np.concatenate([d[1] for d in data.values()])
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.20, random_state=args.seed)

    # augmentation: 90 degree rotation (as in the notebook)
    X_train = np.concatenate([X_train, np.rot90(X_train, 1, axes=(1, 2))])
    y_train = np.concatenate([y_train, np.rot90(y_train, 1, axes=(1, 2))])
    print("Train:", X_train.shape, "Val:", X_val.shape)

    model = Residual_MS_ZCP_UNet((IMG_SIZE, IMG_SIZE, 1))
    model.compile(optimizer="adam", loss=hybrid_loss, metrics=[dice_coef, iou, "accuracy"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ModelCheckpoint(args.out, monitor="val_loss", save_best_only=True, save_weights_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-4, verbose=1),
    ]
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks,
    )
    model.save_weights(args.out)  # best weights (restored by EarlyStopping)

    results = {}
    _, d, i, a = model.evaluate(X_val, y_val, verbose=0)
    results["overall_val"] = {"dice": d, "iou": i, "accuracy": a}
    for key in ("malignant", "benign", "normal"):
        if key in data:
            _, d, i, a = model.evaluate(*data[key], verbose=0)
            results[key] = {"dice": d, "iou": i, "accuracy": a}
    for k, m in results.items():
        print(f"{k:12s} Dice {m['dice']:.4f}  IoU {m['iou']:.4f}  Acc {m['accuracy']:.4f}")

    out_dir = Path(args.out).parent
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (out_dir / "history.json").write_text(
        json.dumps({k: [float(v) for v in vs] for k, vs in history.history.items()}, indent=2)
    )
    print("Saved weights to", args.out)


if __name__ == "__main__":
    main()
