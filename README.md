# ◈ Mirage

> **See through the illusion.** Detect AI-generated media in seconds.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![React](https://img.shields.io/badge/React-18-61dafb)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Mirage is a full-stack deepfake detection system that analyzes images, videos, and audio for AI-generated content. It uses a three-branch neural network pipeline — spatial (EfficientNet-B4), temporal (LSTM), and spectral (CNN on mel-spectrogram) — fused into a single confidence score. Grad-CAM heatmaps visualize exactly where the model found suspicious patterns.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     INPUT MEDIA                             │
│          Image          Video           Audio               │
└────────────┬────────────────┬───────────────┬──────────────┘
             │                │               │
             ▼                ▼               ▼
   ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
   │ EfficientNet │  │ EfficientNet │  │  Mel-Spec     │
   │    -B4       │  │  + LSTM      │  │  CNN          │
   │ (224×224)    │  │ (16 frames)  │  │ (16kHz audio) │
   └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
          │ score=0.91       │ score=0.82       │ score=0.75
          └─────────────────┴─────────────────┘
                            │
                            ▼
               ┌──────────────────────┐
               │  Weighted Fusion     │
               │  img×0.5 + vid×0.3  │
               │  + aud×0.2           │
               └──────────┬───────────┘
                          │
                          ▼
               ┌──────────────────────┐
               │  FAKE (87%) + Grad-  │
               │  CAM heatmap         │
               └──────────────────────┘
```

---

## Quick Start

```bash
# 1. Backend
cd backend
pip install -r requirements.txt

# Generate dummy dataset (skip if you have FaceForensics++)
cd ..
python data/create_dummy_dataset.py

# Start API server
cd backend
uvicorn main:app --reload

# 2. Frontend (new terminal)
cd frontend
npm install
npm run dev

# 3. Open http://localhost:5173
```

---

## Dataset

This project uses **FaceForensics++** — the industry-standard deepfake detection benchmark.

- 1,000 original + 4 manipulation types (Deepfakes, Face2Face, FaceSwap, NeuralTextures)
- Access: [github.com/ondyari/FaceForensics](https://github.com/ondyari/FaceForensics) — fill out the request form
- See `data/download_instructions.md` for step-by-step guide

**No dataset yet?** The dummy dataset works for a full demo:
```bash
python data/create_dummy_dataset.py
python training/train.py
```

---

## Results (FaceForensics++ c23)

| Metric    | Value  |
|-----------|--------|
| AUC-ROC   | ~0.91  |
| Accuracy  | ~88%   |
| Precision | ~87%   |
| Recall    | ~89%   |
| F1        | ~88%   |

*Results from training on FF++ c23 (light compression). Placeholder values — train the model and update.*

---

## How Grad-CAM Works

**Gradient-weighted Class Activation Mapping (Grad-CAM)** is an explainability technique that produces a heatmap showing which spatial regions of an image most influenced the model's decision. It works by computing the gradient of the output confidence score with respect to the feature maps in the last convolutional layer, then weighting those feature maps by the global average of their gradients. The result is a coarse localization map highlighting the "suspicious" regions.

In Mirage's heatmaps, **red zones** indicate high gradient activation — the model found these areas anomalous. Common hotspots in deepfake images include eye corners, the boundary between the swapped face and original neck/hair, and the mouth region during speech synthesis. **Blue zones** indicate low contribution to the fake verdict — typically the background and uniform skin regions.

---

## Tech Stack

| Layer     | Technology                    |
|-----------|-------------------------------|
| Frontend  | React 18, Vite 5, TailwindCSS |
| API       | FastAPI, Uvicorn              |
| ML        | PyTorch 2.3, timm             |
| Models    | EfficientNet-B4, LSTM, CNN    |
| XAI       | pytorch-grad-cam (Grad-CAM)   |
| Audio     | librosa, mel-spectrogram      |
| Face Det. | MTCNN (facenet-pytorch)       |

---

## Training on Real Data

For best results, train on FaceForensics++ using the provided Colab notebook:

1. Request FF++ access: see `data/download_instructions.md`
2. Preprocess: `python data/preprocess.py` (~45 min on Mac)
3. Open `training/colab_notebook.ipynb` in Google Colab (T4 GPU)
4. After training, download `image_detector.pt` → `backend/weights/`

---

## Recommended VS Code Extensions

- **Python** (Microsoft)
- **Pylance** (Microsoft)
- **ESLint** (Microsoft)
- **Tailwind CSS IntelliSense** (Bradlc)
- **Thunder Client** — test the FastAPI endpoints without Postman

---

*Mirage · Built for portfolio purposes only · Not for production use*
