# FaceForensics++ Dataset — Download Instructions

FaceForensics++ is the industry-standard deepfake detection dataset, used in most research papers.
It contains 1,000 original videos + 4 manipulation types across two compression levels.

---

## Step 1 — Request Access

1. Open: https://github.com/ondyari/FaceForensics
2. Find the **Access Request Form** link (look for "Dataset" section in the README)
3. Fill in the form:
   - **Name:** Your full name
   - **Institution:** Your university / company (or "Independent researcher" if applicable)
   - **Intended use:** `Academic/portfolio deepfake detection research`
4. Submit and wait **1–2 business days** for a reply email containing a Python download script

---

## Step 2 — Download the Dataset

Once you receive the email, you'll get a link to `download-FaceForensics.py`.

```bash
# Download c23 (light compression) videos only — best quality for training
python download-FaceForensics.py . -d all -c c23 -t videos
```

This downloads:
- `original_sequences/` — 1,000 real videos
- `manipulated_sequences/Deepfakes/` — 1,000 deepfake videos
- `manipulated_sequences/Face2Face/` — 1,000 face reenactment videos
- `manipulated_sequences/FaceSwap/` — 1,000 face swap videos
- `manipulated_sequences/NeuralTextures/` — 1,000 neural texture videos

Expected download size: ~50 GB for c23 videos

---

## Step 3 — Preprocess into Face Crops

```bash
cd /path/to/mirage
python data/preprocess.py
```

- Uses MTCNN to detect and crop faces to 224×224
- Saves crops to `data/processed/real/` and `data/processed/fake/`
- Estimated time on Apple Silicon Mac: ~45 minutes for the full dataset
- Expected output: ~200,000 face crop images

---

## Step 4 — Expected Directory Structure After Download

```
data/
├── raw/
│   ├── original_sequences/
│   │   └── youtube/
│   │       └── c23/videos/   ← 1000 .mp4 files
│   └── manipulated_sequences/
│       ├── Deepfakes/c23/videos/
│       ├── Face2Face/c23/videos/
│       ├── FaceSwap/c23/videos/
│       └── NeuralTextures/c23/videos/
└── processed/
    ├── real/      ← ~50,000 face crops (created by preprocess.py)
    └── fake/      ← ~150,000 face crops (all 4 manipulation types)
```

---

## Can't Wait? Use the Dummy Dataset

If you want to run the demo immediately without waiting for FF++ access:

```bash
python data/create_dummy_dataset.py
```

This generates synthetic placeholder images that let you test the full pipeline right now.
Then run training: `python training/train.py` (trains on dummy data — not production quality)
