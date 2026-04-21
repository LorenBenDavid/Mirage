"""
train.py
--------
Training script for the Mirage image deepfake detector.

What this trains:
    EfficientNet-B4 + custom head (see backend/models/image_detector.py)

Optimizer: AdamW
    - AdamW = Adam + weight decay (L2 regularization decoupled from the gradient update)
    - Weight decay (1e-2) prevents individual weights from growing too large — acts as a
      form of regularization that helps the model generalize better to unseen deepfakes.

Scheduler: CosineAnnealingLR
    - Learning rate follows a cosine curve from lr_max down to ~0 over T_max epochs
    - Avoids getting stuck in local minima by allowing the LR to "warm up" slightly
      when it hits a new cosine cycle period
    - Better final convergence than constant LR or step decay in most CV tasks

Metric: AUC-ROC (Area Under the Receiver Operating Characteristic curve)
    - The primary metric for deepfake detection (used in all FF++ papers)
    - Unlike accuracy, AUC is threshold-independent — measures how well the model
      separates real vs fake across ALL possible classification thresholds
    - AUC = 1.0 is perfect, 0.5 is random guessing

Usage:
    cd /path/to/mirage
    python training/train.py
"""

import logging
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

# Add project root to path so we can import backend modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.dataset import DeepfakeDataset
from backend.models.image_detector import ImageDetector, DEVICE

# ── Config ──────────────────────────────────────────────────────────────────
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
WEIGHTS_SAVE_PATH = "backend/weights/image_detector.pt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")


def evaluate(model, loader, criterion, desc="Eval"):
    """Run one evaluation pass — returns loss, AUC, and raw predictions."""
    model.eval()
    all_labels, all_preds, all_scores = [], [], []
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE).unsqueeze(1)

            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            scores = outputs.cpu().numpy().flatten()
            preds = (scores > 0.5).astype(int)

            all_scores.extend(scores.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().flatten().astype(int).tolist())

    avg_loss = total_loss / len(loader)
    try:
        auc = roc_auc_score(all_labels, all_scores)
    except Exception:
        auc = 0.0

    return avg_loss, auc, all_labels, all_preds, all_scores


def main():
    logger.info(f"Using device: {DEVICE}")
    logger.info(f"Batch size: {BATCH_SIZE} | Epochs: {NUM_EPOCHS} | LR: {LEARNING_RATE}")

    # ── Datasets ──
    train_dataset = DeepfakeDataset(split="train")
    val_dataset = DeepfakeDataset(split="val")
    test_dataset = DeepfakeDataset(split="test")

    # num_workers=0 for Mac compatibility (MPS + multiprocessing can cause issues)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_dataset.get_sampler(),
        num_workers=0,
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Model ──
    model = ImageDetector(pretrained=True).to(DEVICE)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Loss, optimizer, scheduler ──
    criterion = nn.BCELoss()  # Binary Cross-Entropy (since output is already sigmoid)

    # Only optimize the classifier head + last backbone blocks (not the full frozen backbone)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
    )

    # ── Training loop ──
    best_val_auc = 0.0
    os.makedirs(os.path.dirname(WEIGHTS_SAVE_PATH), exist_ok=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        train_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}", leave=False):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation
        val_loss, val_auc, _, _, _ = evaluate(model, val_loader, criterion, desc="Val")

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        logger.info(
            f"Epoch {epoch:02d} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_auc={val_auc:.4f} | "
            f"lr={current_lr:.2e}"
        )

        # Save best model
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), WEIGHTS_SAVE_PATH)
            logger.info(f"  ✓ Best model saved (val_auc={val_auc:.4f})")

    # ── Final test evaluation ──
    logger.info("\n─── Test Set Evaluation ───")
    model.load_state_dict(torch.load(WEIGHTS_SAVE_PATH, map_location=DEVICE))

    _, test_auc, test_labels, test_preds, _ = evaluate(model, test_loader, criterion, desc="Test")

    acc = accuracy_score(test_labels, test_preds)
    prec = precision_score(test_labels, test_preds, zero_division=0)
    rec = recall_score(test_labels, test_preds, zero_division=0)
    f1 = f1_score(test_labels, test_preds, zero_division=0)

    logger.info(f"AUC:       {test_auc:.4f}")
    logger.info(f"Accuracy:  {acc:.4f}")
    logger.info(f"Precision: {prec:.4f}")
    logger.info(f"Recall:    {rec:.4f}")
    logger.info(f"F1:        {f1:.4f}")
    logger.info(f"\nClassification Report:\n{classification_report(test_labels, test_preds, target_names=['Real', 'Fake'])}")
    logger.info(f"Weights saved to: {WEIGHTS_SAVE_PATH}")


if __name__ == "__main__":
    main()
