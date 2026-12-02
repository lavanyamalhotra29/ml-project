# SonoSeg: Breast Ultrasound Lesion Segmentation

A deployed web app for a **Residual Multi-Scale ZCP U-Net** that segments lesions in breast ultrasound images.
Upload a scan and the app returns the predicted lesion mask, a probability heatmap, an overlay, and lesion statistics.

> ⚠️ Research and educational prototype. Not a medical device; not for diagnosis.

## Results (validation, from the training notebook)

| Subset | Dice | IoU | Pixel accuracy |
|---|---|---|---|
| Overall (validation split) | 0.9277 | 0.8658 | 0.9881 |
| Malignant | 0.9514 | 0.9074 | 0.9853 |
| Benign | 0.9525 | 0.9095 | 0.9936 |
| Normal* | 0.0316 | 0.0316 | 0.9996 |

\*Normal scans have empty ground-truth masks, so Dice and IoU are near zero by definition. The high pixel accuracy shows the model correctly predicts no lesion on them.

## Architecture

- **Multi-scale block**: parallel 3×3, 5×5, 7×7 and dilated 3×3 convolutions, fused by a 1×1 conv
- **Residual blocks** with a 1×1 projection shortcut
- **ZCP attention**: channel attention (squeeze-excite style), then Z-pool (max + mean over channels) spatial attention
- **U-Net**: 4 encoder stages (32→256 filters), 512-filter bottleneck, 4 decoder stages with skip connections
- **Loss**: binary cross-entropy + Dice. **Input**: 128×128 grayscale. **Params**: 12.9 M

## Project structure

```
├── streamlit_app.py          # ← the deployed app (Streamlit)
├── requirements.txt          # Streamlit Cloud dependencies
├── .streamlit/config.toml    # theme + upload limit
├── core/                     # shared by both apps
│   ├── model_arch.py         # model architecture + loss/metrics (same as notebook)
│   └── inference.py          # preprocessing → prediction → mask/overlay/stats
├── api/                      # optional FastAPI REST API (+ serves the HTML frontend)
│   ├── main.py
│   └── requirements.txt
├── frontend/                 # optional HTML/CSS/JS frontend for the FastAPI backend
├── training/train.py         # notebook converted to a training script
├── notebooks/                # original Colab notebook
├── weights/                  # put residual_ms_zcp.weights.h5 here
├── tests/                    # pytest tests for the inference pipeline
└── Dockerfile                # optional container for the FastAPI version
```

---

## Step 1: Get the trained weights out of Colab

The app needs the trained weights file. In the **same Colab session** where you trained (the `model` variable must still exist), run:

```python
import tensorflow as tf
from google.colab import files
print(tf.__version__)                          # note this version
model.save_weights("residual_ms_zcp.weights.h5")
files.download("residual_ms_zcp.weights.h5")   # ~50 MB
```

If the Colab runtime has restarted but `best_model.h5` still exists in `/content`, download that and rename it to `residual_ms_zcp.weights.h5`. The app can load it, but the file is larger because it includes optimizer state.

If both are gone, retrain (about 30–60 min on a Colab GPU):

```python
!git clone https://github.com/<you>/<repo>.git
%cd <repo>
!pip install -q opencv-python-headless scikit-learn
!python training/train.py --data "/content/drive/MyDrive/Breast Cancer Dataset"
from google.colab import files; files.download("weights/residual_ms_zcp.weights.h5")
```

Put the file at `weights/residual_ms_zcp.weights.h5`.

## Step 2: Run locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open http://localhost:8501.

## Step 3: Deploy to Streamlit Community Cloud (free)

1. Push this folder to a **public GitHub repo**, including `weights/residual_ms_zcp.weights.h5`.
   GitHub accepts files up to 100 MB; it shows a warning above 50 MB, which you can ignore.
2. Go to **share.streamlit.io**, sign in with GitHub, and click **Create app**.
3. Choose your repo, branch `main`, and main file **`streamlit_app.py`**.
4. Under **Advanced settings**, set Python to **3.11**.
5. Click **Deploy**. The first build takes 5–10 minutes because TensorFlow is large.

**Weights file too big for git?** Upload it as a **GitHub Release** asset instead. Copy its download link, then in the app's **Settings → Secrets** add:

```toml
WEIGHTS_URL = "https://github.com/<you>/<repo>/releases/download/v1.0/residual_ms_zcp.weights.h5"
```

The app downloads it on first start.

**Version tip:** if loading fails with a shape or layer error, pin TensorFlow in `requirements.txt` to the version Colab printed in Step 1, e.g. `tensorflow-cpu==2.19.0`.

---

## Optional: REST API + HTML frontend (FastAPI)

The same model is also exposed as a REST API with a custom HTML frontend:

```bash
pip install -r api/requirements.txt
uvicorn api.main:app --reload --port 8000
```

- App: http://localhost:8000
- Interactive API docs (Swagger): http://localhost:8000/docs

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Server and model status |
| GET | `/api/model-info` | Architecture and metrics |
| POST | `/api/predict` | multipart `file` (+ optional `threshold`) → stats + base64 PNG mask/overlay/heatmap |

Docker: `docker build -t sonoseg . && docker run -p 8000:8000 sonoseg`

## Tests

```bash
pip install pytest opencv-python-headless numpy
python -m pytest tests -q
```

The tests use a stub model, so TensorFlow isn't needed.

## Dataset

BUSI (Breast Ultrasound Images): benign, malignant and normal classes with lesion masks. Images and masks are resized to 128×128 grayscale; training adds 90° rotations.
