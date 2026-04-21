"""
preprocess.py
-------------
Extract and align face crops from FaceForensics++ videos.

Uses MTCNN (Multi-task Cascaded Convolutional Networks) for face detection.
MTCNN is fast and accurate — it detects faces AND returns 5 facial landmarks
(eyes, nose, mouth corners), which we can use to align the face before cropping.

Expected input directory structure (after downloading FF++):
    data/raw/
        original_sequences/youtube/c23/videos/*.mp4       ← real videos
        manipulated_sequences/Deepfakes/c23/videos/*.mp4  ← fake videos
        manipulated_sequences/Face2Face/c23/videos/*.mp4
        manipulated_sequences/FaceSwap/c23/videos/*.mp4
        manipulated_sequences/NeuralTextures/c23/videos/*.mp4

Output:
    data/processed/real/*.jpg   ← face crops from real videos
    data/processed/fake/*.jpg   ← face crops from all manipulation types
"""

import json
import os
import glob
import cv2
import numpy as np
from tqdm import tqdm
from facenet_pytorch import MTCNN
import torch

# ── Config ──────────────────────────────────────────────────────────────────
RAW_DIR = "data/raw"
OUTPUT_REAL = "data/processed/real"
OUTPUT_FAKE = "data/processed/fake"
CROP_SIZE = 224          # output face crop size
FRAMES_PER_VIDEO = 50    # sample this many frames from each video
MARGIN = 30              # extra pixels around the detected face bounding box
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

REAL_DIRS = [
    os.path.join(RAW_DIR, "original_sequences/youtube/c23/videos"),
]

FAKE_DIRS = [
    os.path.join(RAW_DIR, "manipulated_sequences/Deepfakes/c23/videos"),
    os.path.join(RAW_DIR, "manipulated_sequences/Face2Face/c23/videos"),
    os.path.join(RAW_DIR, "manipulated_sequences/FaceSwap/c23/videos"),
    os.path.join(RAW_DIR, "manipulated_sequences/NeuralTextures/c23/videos"),
]


def sample_frames(video_path: str, n: int) -> list:
    """Sample n evenly-spaced frames from a video as numpy arrays (RGB)."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return []

    indices = np.linspace(0, total - 1, min(n, total), dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
    return frames


def process_video(video_path: str, output_dir: str, mtcnn, counter: list, stats: dict):
    """
    Extract faces from a single video and save to output_dir.
    Returns number of faces saved.
    """
    frames = sample_frames(video_path, FRAMES_PER_VIDEO)
    saved = 0
    skipped = 0
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    for i, frame in enumerate(frames):
        # MTCNN detect — returns bounding boxes and probabilities
        boxes, probs = mtcnn.detect(frame)

        if boxes is None or len(boxes) == 0:
            skipped += 1
            stats["no_face_frames"] += 1
            continue

        # Take the highest-confidence face (usually the subject)
        best_idx = np.argmax(probs)
        box = boxes[best_idx]
        x1, y1, x2, y2 = [int(v) for v in box]

        # Add margin
        h, w = frame.shape[:2]
        x1 = max(0, x1 - MARGIN)
        y1 = max(0, y1 - MARGIN)
        x2 = min(w, x2 + MARGIN)
        y2 = min(h, y2 + MARGIN)

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            skipped += 1
            continue

        # Resize to target size and save
        face_resized = cv2.resize(face_crop, (CROP_SIZE, CROP_SIZE))
        face_bgr = cv2.cvtColor(face_resized, cv2.COLOR_RGB2BGR)

        filename = f"{video_name}_f{i:04d}.jpg"
        cv2.imwrite(os.path.join(output_dir, filename), face_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        counter[0] += 1
        saved += 1

    return saved


def main():
    os.makedirs(OUTPUT_REAL, exist_ok=True)
    os.makedirs(OUTPUT_FAKE, exist_ok=True)

    # Initialize MTCNN face detector
    # keep_all=False → return only the best (highest confidence) face per frame
    mtcnn = MTCNN(keep_all=False, device=DEVICE, post_process=False)

    stats = {
        "real_crops": 0,
        "fake_crops": 0,
        "no_face_frames": 0,
        "videos_processed": 0,
        "videos_failed": 0,
    }

    # ── Process real videos ──
    real_videos = []
    for d in REAL_DIRS:
        real_videos.extend(glob.glob(os.path.join(d, "*.mp4")))

    print(f"\nProcessing {len(real_videos)} REAL videos...")
    real_counter = [0]
    for vp in tqdm(real_videos, desc="Real"):
        try:
            process_video(vp, OUTPUT_REAL, mtcnn, real_counter, stats)
            stats["videos_processed"] += 1
        except Exception as e:
            stats["videos_failed"] += 1
            tqdm.write(f"WARN: failed on {vp}: {e}")

    stats["real_crops"] = real_counter[0]

    # ── Process fake videos ──
    fake_videos = []
    for d in FAKE_DIRS:
        fake_videos.extend(glob.glob(os.path.join(d, "*.mp4")))

    print(f"\nProcessing {len(fake_videos)} FAKE videos...")
    fake_counter = [0]
    for vp in tqdm(fake_videos, desc="Fake"):
        try:
            process_video(vp, OUTPUT_FAKE, mtcnn, fake_counter, stats)
            stats["videos_processed"] += 1
        except Exception as e:
            stats["videos_failed"] += 1
            tqdm.write(f"WARN: failed on {vp}: {e}")

    stats["fake_crops"] = fake_counter[0]

    # ── Save stats ──
    with open("data/preprocess_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("\n✓ Preprocessing complete")
    print(f"  Real crops:       {stats['real_crops']}")
    print(f"  Fake crops:       {stats['fake_crops']}")
    print(f"  No-face skipped:  {stats['no_face_frames']} frames")
    print(f"  Videos failed:    {stats['videos_failed']}")
    print(f"  Stats saved to:   data/preprocess_stats.json")
    print("\nNext: python training/train.py")


if __name__ == "__main__":
    main()
