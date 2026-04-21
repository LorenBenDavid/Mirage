# Mirage — Claude Code Prompt
# העתק הכל מהשורה "Build me" עד סוף הקובץ והדבק ישירות ל-Claude Code

---

Build me a complete, portfolio-grade **Mirage — AI-Powered Deepfake & Synthetic Media Detector** project. This is a cybersecurity + AI project meant to be demoed live and showcased on LinkedIn/GitHub.

## My profile
- Experience: intermediate Python & ML — I've done ML projects before
- OS: Mac (Apple Silicon — use MPS when available, fallback to CPU)
- IDE: VS Code
- Training environment: local Mac + Google Colab for heavy training
- Dataset: choose the best one for me — recommend and implement it
- UI: React (Vite) + FastAPI — modern, impressive portfolio look
- Input types: images, video, AND audio
- Code style: include detailed comments explaining the ML concepts — I want to learn while building

---

## Dataset decision (choose for me)

Use **FaceForensics++** as the primary dataset. Here is why it is the best choice:
- Industry standard — used in most deepfake detection research papers
- Contains 1,000 original videos + 4 manipulation types (Deepfakes, Face2Face, FaceSwap, NeuralTextures)
- Comes with c23 (light compression) and c40 (heavy compression) versions — train on c23
- Free to access via a request form at: https://github.com/ondyari/FaceForensics
- Include a `data/download_instructions.md` file explaining exactly how to request and download it
- Also include a `data/create_dummy_dataset.py` script that generates fake placeholder data so the app can run and be demoed BEFORE the real dataset arrives

---

## Project structure to create

```
mirage/
├── README.md
├── .gitignore
│
├── backend/
│   ├── main.py                  # FastAPI app — all API endpoints
│   ├── requirements.txt         # Backend Python dependencies
│   ├── models/
│   │   ├── image_detector.py    # EfficientNet-B4 fine-tuned classifier
│   │   ├── video_detector.py    # LSTM over EfficientNet frame embeddings
│   │   ├── audio_detector.py    # CNN on mel-spectrogram
│   │   └── fusion.py            # Weighted ensemble of all 3 branches
│   ├── explainability/
│   │   └── gradcam.py           # Grad-CAM heatmap generation
│   └── weights/
│       └── .gitkeep
│
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   ├── tailwind.config.js
│   ├── index.html
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── components/
│       │   ├── UploadZone.jsx
│       │   ├── ResultCard.jsx
│       │   ├── ConfidenceChart.jsx
│       │   └── Navbar.jsx
│       └── api/
│           └── client.js
│
├── data/
│   ├── download_instructions.md
│   ├── create_dummy_dataset.py
│   ├── preprocess.py
│   └── dataset.py
│
└── training/
    ├── train.py
    └── colab_notebook.ipynb
```

---

## Backend — `backend/`

### `backend/main.py`
FastAPI app with these endpoints:
- `POST /analyze/image` — accept image file, return verdict + heatmap base64 + per-branch scores
- `POST /analyze/video` — accept video file, return verdict + frame heatmap + scores
- `POST /analyze/audio` — accept audio file, return verdict + spectrogram image + scores
- `GET /health` — return model loading status and device info

Response JSON schema for all analyze endpoints:
```json
{
  "verdict": "FAKE" | "REAL",
  "confidence": 0.87,
  "scores": { "image": 0.91, "video": 0.82, "audio": null },
  "heatmap_b64": "data:image/png;base64,...",
  "explanation": "Suspicious patterns detected in the eye region and skin texture boundary."
}
```

- Load all 3 models at startup with graceful fallback if weights are missing (return mock scores)
- CORS enabled for `http://localhost:5173`
- Template-based explanation strings: pick from 5 templates based on which branch scored highest
- Use Python logging throughout

### `backend/models/image_detector.py`
- `EfficientNet-B4` from `timm`, pretrained=True
- Replace head: `Dropout(0.4) → Linear(1792, 256) → ReLU → Linear(256, 1) → Sigmoid`
- Device: `torch.device("mps" if torch.backends.mps.is_available() else "cpu")`
- Method `get_gradcam_target_layer()` returning last conv block
- Comments: what EfficientNet is, why B4, what fine-tuning means in this context

### `backend/models/video_detector.py`
- Extract 16 evenly-spaced frames from video using OpenCV
- Each frame → frozen EfficientNet backbone → 1792-dim feature
- `LSTM(input_size=1792, hidden_size=256, num_layers=2, batch_first=True)`
- Last hidden state → `Linear(256, 1) → Sigmoid`
- Comments: what temporal inconsistency is, why blinking/lip-sync artifacts exist in deepfakes

### `backend/models/audio_detector.py`
- Load with `librosa`, resample to 16kHz, max 10 seconds
- Mel-spectrogram: `n_mels=128`, dB scale, resize to 224×224
- 3 conv blocks: `Conv2d → BatchNorm2d → ReLU → MaxPool2d`
- Flatten → `Linear(512*7*7, 256) → ReLU → Linear(256, 1) → Sigmoid`
- Comments: what a mel-spectrogram is, how synthetic TTS speech differs from human voice spectrally

### `backend/models/fusion.py`
- Inputs: dict of `{image: float|None, video: float|None, audio: float|None}`
- Base weights: image=0.50, video=0.30, audio=0.20
- Skip None values and renormalize remaining weights to sum=1.0
- Return `{"final_score": float, "breakdown": {...}}`

### `backend/explainability/gradcam.py`
- Use `pytorch-grad-cam` library (`GradCAM` class)
- `generate_heatmap(model, image_tensor, original_np) -> str` — returns base64 PNG string
- Jet colormap overlay at alpha=0.4
- Comments: what Grad-CAM is, what red zones mean (high gradient activation = suspicious region)

---

## Frontend — `frontend/src/`

### Design
- TailwindCSS utility classes only (no external component libraries)
- Background: `#0a0c14` (very dark navy), cards: `#131621`, accent: `#818cf8` (indigo-400 — slightly lighter for dark bg)
- Secondary accent: `#38bdf8` (sky blue) for heatmap legend and secondary UI elements
- Logo mark: a diamond/rhombus shape ◈ in indigo before the wordmark
- Inter font from Google Fonts
- Fully responsive (mobile + desktop)

### `src/components/Navbar.jsx`
- Left: logo icon + "Mirage" bold text
- Right: "View on GitHub" button (outline style, links to `#`)
- Sticky top, dark background, subtle bottom border

### `src/components/UploadZone.jsx`
- Large dashed-border drop zone (400px tall on desktop)
- File icon + "Drop your file here or click to browse"
- Accepted formats label: "JPG · PNG · MP4 · WAV · MP3"
- After file selected: show file name, size, type badge
- Image preview thumbnail if image file
- "Analyze" button: indigo, full width, disabled + spinner while loading
- Loading text: "Analyzing media with AI..."

### `src/components/ResultCard.jsx`
Animated fade-in after result arrives:
- TOP verdict banner:
  - FAKE: `bg-red-900/40 border border-red-500` + "⚠ FAKE DETECTED" + confidence %
  - REAL: `bg-green-900/40 border border-green-500` + "✅ AUTHENTIC" + confidence %
- MIDDLE two-column grid:
  - Left: original file preview labeled "Original"
  - Right: heatmap image (base64 from API) labeled "AI Suspicion Map"
  - Small legend under heatmap: red=suspicious, blue=normal
- BOTTOM:
  - `<ConfidenceChart />` component
  - Explanation paragraph in muted text

### `src/components/ConfidenceChart.jsx`
- Three rows: "Image Analysis", "Temporal Analysis", "Audio Analysis"
- Each: label + horizontal bar + percentage value
- Bar color: red if score > 0.5, green if ≤ 0.5
- If null: show gray "N/A" instead of bar

### `src/api/client.js`
- Axios instance with `baseURL: "http://localhost:8000"`
- Three async functions: `analyzeImage(file)`, `analyzeVideo(file)`, `analyzeAudio(file)`
- Each wraps file in `FormData` and POSTs to correct endpoint
- Return full response data

### `src/App.jsx`
```
<Navbar />
Hero section:
  - H1: "Mirage" in large white bold text
  - Subtitle: "See through the illusion. Detect AI-generated media in seconds."
  - 3 tech badges: PyTorch · EfficientNet-B4 · Grad-CAM XAI
<UploadZone onResult={setResult} />
{result && <ResultCard result={result} />}
Footer: "Mirage · Built for portfolio purposes only · Not for production use"
```

---

## Data layer — `data/`

### `data/create_dummy_dataset.py`
- Generate 20 "real" face images using OpenCV (ellipse shape + skin color fill + random noise)
- Generate 20 "fake" images (same + checkerboard artifact in corner to simulate GAN artifact)
- Save to `data/processed/real/` and `data/processed/fake/`
- Print: "Dummy dataset ready. Run training/train.py to train on this data, or follow data/download_instructions.md for FaceForensics++"

### `data/download_instructions.md`
Step-by-step:
1. Open https://github.com/ondyari/FaceForensics and click the access request form link
2. Fill in name, institution, intended use (write: "Academic/portfolio deepfake detection research")
3. Wait 1–2 days for email with a download Python script
4. Run: `python download-FaceForensics.py . -d all -c c23 -t videos`
5. Expected structure after download
6. Run: `python data/preprocess.py` — estimated time on Mac: ~45 min for full dataset
7. Expected output: ~200,000 face crops in `data/processed/`

### `data/preprocess.py`
- MTCNN face detection, crop to 224×224
- Process `original_sequences/` → `data/processed/real/`
- Process `manipulated_sequences/` → `data/processed/fake/`
- tqdm progress bar
- Skip + log frames where no face detected
- Save preprocessing stats to `data/preprocess_stats.json`

### `data/dataset.py`
- `DeepfakeDataset(Dataset)` class
- Init: root_dir, transform, split (train/val/test with 70/15/15 fixed seed)
- `__getitem__`: load image, apply transform, return (tensor, label)
- Class weights property for weighted sampler (dataset is roughly balanced but include anyway)

---

## Training — `training/`

### `training/train.py`
- Load `DeepfakeDataset`, create DataLoaders (batch_size=32, num_workers=0 for Mac compatibility)
- Augmentation: `RandomHorizontalFlip, ColorJitter(0.2,0.2,0.2), RandomRotation(10), Normalize`
- Model: `ImageDetector`, optimizer: `AdamW(lr=1e-4, weight_decay=1e-2)`, scheduler: `CosineAnnealingLR(T_max=20)`
- Train for 20 epochs, validate each epoch, save best weights to `backend/weights/image_detector.pt`
- Log: epoch, train_loss, val_loss, val_auc using Python logging
- Final test evaluation: print AUC, accuracy, precision, recall, F1

### `training/colab_notebook.ipynb`
Cells:
1. `!pip install timm facenet-pytorch pytorch-grad-cam librosa opencv-python scikit-learn tqdm`
2. Mount Google Drive, set `DATASET_PATH` and `WEIGHTS_SAVE_PATH`
3. Upload FF++ zip or point to Drive path, show 8 sample images (4 real, 4 fake)
4. Dataset + DataLoader setup, show class distribution bar chart
5. Model definition + optimizer + scheduler
6. Training loop with tqdm, live loss plot using `matplotlib`
7. Plot final training curves (loss + AUC over epochs)
8. Test set evaluation: confusion matrix + classification report
9. Grad-CAM gallery: 5 real + 5 fake images with heatmap overlay
10. `torch.save(model.state_dict(), weights_path)` + download link cell

---

## `backend/requirements.txt`
```
fastapi==0.111.0
uvicorn==0.29.0
python-multipart==0.0.9
torch==2.3.0
torchvision==0.18.0
timm==1.0.3
facenet-pytorch==2.6.0
pytorch-grad-cam==1.5.0
librosa==0.10.2
opencv-python==4.9.0.80
Pillow==10.3.0
numpy==1.26.4
scikit-learn==1.4.2
tqdm==4.66.4
```

## `frontend/package.json` dependencies
- react@18, react-dom@18
- vite@5
- tailwindcss@3, autoprefixer, postcss
- axios@1.7
- lucide-react@0.383.0

---

## `.gitignore`
```
backend/weights/*.pt
backend/weights/*.pth
data/processed/
data/raw/
__pycache__/
*.pyc
.DS_Store
node_modules/
dist/
.env
```

---

## README.md (complete)
Include:
- Badges: Python 3.10+, PyTorch 2.3, FastAPI, React, MIT License
- Project name header: large "# Mirage" with tagline "See through the illusion."
- Short description: what the project does and why it matters for cybersecurity
- Architecture ASCII diagram showing the 3-branch pipeline
- Quick start section:
  ```bash
  # 1. Backend
  cd backend && pip install -r requirements.txt
  python ../data/create_dummy_dataset.py   # skip if you have FF++
  uvicorn main:app --reload

  # 2. Frontend (new terminal)
  cd frontend && npm install && npm run dev

  # 3. Open http://localhost:5173
  ```
- Dataset section: FF++ link + note that dummy dataset works for demo
- Results table with placeholder values (~91% AUC, ~88% accuracy)
- How Grad-CAM works: 2 clear paragraphs in plain English
- Tech stack table
- "For training on real data" section pointing to Colab notebook

---

## Implementation order

Build files in this exact order, completing each fully before moving on:
1. `.gitignore` + folder structure
2. `backend/requirements.txt` + `frontend/package.json`
3. `data/download_instructions.md` + `data/create_dummy_dataset.py`
4. `backend/models/image_detector.py`
5. `backend/models/audio_detector.py`
6. `backend/models/video_detector.py`
7. `backend/models/fusion.py`
8. `backend/explainability/gradcam.py`
9. `backend/main.py`
10. `frontend/src/api/client.js`
11. `frontend/src/components/Navbar.jsx`
12. `frontend/src/components/UploadZone.jsx`
13. `frontend/src/components/ConfidenceChart.jsx`
14. `frontend/src/components/ResultCard.jsx`
15. `frontend/src/App.jsx` + `frontend/src/main.jsx`
16. `frontend/index.html` + `frontend/vite.config.js` + `frontend/tailwind.config.js`
17. `data/preprocess.py` + `data/dataset.py`
18. `training/train.py`
19. `training/colab_notebook.ipynb`
20. `README.md` (complete final version)

After all files are created, print a "Next Steps" summary:
- How to run the full demo right now using the dummy dataset (2 terminal commands)
- How to request FaceForensics++ access
- How to open the Colab notebook for real training
- Suggested VS Code extensions for this project (Python, Pylance, ESLint, Tailwind CSS IntelliSense)
