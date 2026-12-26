"""Train a local EfficientNet-B0 classifier on the Doctor's Handwritten Prescription dataset (4,680 words)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import time

import pandas as pd
from PIL import Image
import requests
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
HW_MODEL_PATH = MODELS_DIR / "handwritten_rx_classifier.pt"
HW_META_PATH = MODELS_DIR / "handwritten_rx_meta.json"
HW_METRICS_PATH = MODELS_DIR / "handwritten_rx_metrics.json"


class _ParquetImageDataset(Dataset):
    def __init__(self, images: list[Image.Image], labels: list[int], tf) -> None:
        self.images = images
        self.labels = labels
        self.tf = tf

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.tf(self.images[idx]), self.labels[idx]


def _load_split(parquet_urls: list[str], label_to_idx: dict[str, int] | None = None):
    frames = [pd.read_parquet(u) for u in parquet_urls]
    df = pd.concat(frames, ignore_index=True)
    if label_to_idx is None:
        classes = sorted(df["medicine_name"].astype(str).str.strip().unique().tolist())
        label_to_idx = {c: i for i, c in enumerate(classes)}
    images: list[Image.Image] = []
    labels: list[int] = []
    meta_map: dict[str, str] = {}
    for _, row in df.iterrows():
        med = str(row["medicine_name"]).strip()
        if med not in label_to_idx:
            continue
        gen = str(row.get("generic_name", "")).strip()
        if gen and med not in meta_map:
            meta_map[med] = gen
        raw_img = row["image"]
        raw_bytes = raw_img["bytes"] if isinstance(raw_img, dict) else raw_img
        with Image.open(io.BytesIO(raw_bytes)) as im:
            images.append(im.convert("RGB").resize((224, 224)))
        labels.append(label_to_idx[med])
    return images, labels, label_to_idx, meta_map


def _eval(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct1 = correct3 = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            top3 = logits.topk(min(3, logits.size(1)), dim=1).indices
            correct1 += int((top3[:, 0] == y).sum().item())
            correct3 += int((top3 == y.unsqueeze(1)).any(dim=1).sum().item())
            total += int(y.size(0))
    return (100.0 * correct1 / max(total, 1)), (100.0 * correct3 / max(total, 1))


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Downloading lance-format/handwriting-ocr parquet URLs...", flush=True)

    api_base = "https://huggingface.co/api/datasets/lance-format/handwriting-ocr/parquet/default"
    train_urls = requests.get(f"{api_base}/train", timeout=20).json()
    val_urls = requests.get(f"{api_base}/validation", timeout=20).json()
    test_urls = requests.get(f"{api_base}/test", timeout=20).json()

    tr_imgs, tr_lbls, label_to_idx, tr_meta = _load_split(train_urls)
    va_imgs, va_lbls, _, va_meta = _load_split(val_urls, label_to_idx)
    te_imgs, te_lbls, _, te_meta = _load_split(test_urls, label_to_idx)
    classes = [c for c, _ in sorted(label_to_idx.items(), key=lambda kv: kv[1])]
    generic_map = {**te_meta, **va_meta, **tr_meta}
    print(f"Loaded: {len(tr_imgs)} train / {len(va_imgs)} val / {len(te_imgs)} test | {len(classes)} classes", flush=True)

    tf_train = transforms.Compose([
        transforms.RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.9, 1.1), fill=255),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tf_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tr_loader = DataLoader(_ParquetImageDataset(tr_imgs, tr_lbls, tf_train), batch_size=64, shuffle=True, num_workers=0)
    va_loader = DataLoader(_ParquetImageDataset(va_imgs, va_lbls, tf_eval), batch_size=64, shuffle=False, num_workers=0)
    te_loader = DataLoader(_ParquetImageDataset(te_imgs, te_lbls, tf_eval), batch_size=64, shuffle=False, num_workers=0)

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    last_layer = model.classifier[1]
    assert isinstance(last_layer, nn.Linear)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35, inplace=True),
        nn.Linear(last_layer.in_features, len(classes)),
    )
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 15
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in tr_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * y.size(0)
        scheduler.step()
        val1, val3 = _eval(model, va_loader, device)
        avg_loss = loss_sum / max(len(tr_imgs), 1)
        print(f"Epoch {ep:2d}/{epochs} | loss={avg_loss:.4f} | val_top1={val1:.2f}% | val_top3={val3:.2f}%", flush=True)
        if val1 > best_val1:
            best_val1 = val1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    test1, test3 = _eval(model, te_loader, device)
    elapsed = round(time.perf_counter() - t0, 1)

    torch.save(best_state, HW_MODEL_PATH)
    HW_META_PATH.write_text(
        json.dumps(
            {
                "model_name": "efficientnet_b0_handwritten_rx",
                "classes": classes,
                "generic_map": generic_map,
                "n_train": len(tr_imgs),
                "n_val": len(va_imgs),
                "n_test": len(te_imgs),
                "val_top1": round(best_val1, 2),
                "test_top1": round(test1, 2),
                "test_top3": round(test3, 2),
                "best_epoch": best_epoch,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    HW_METRICS_PATH.write_text(
        json.dumps(
            {
                "dataset": "lance-format/handwriting-ocr (Doctor's Handwritten Prescription BD)",
                "n_classes": len(classes),
                "n_train": len(tr_imgs),
                "n_val": len(va_imgs),
                "n_test": len(te_imgs),
                "epochs": epochs,
                "best_epoch": best_epoch,
                "val_top1_pct": round(best_val1, 2),
                "test_top1_pct": round(test1, 2),
                "test_top3_pct": round(test3, 2),
                "elapsed_seconds": elapsed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nDONE in {elapsed}s | Best ep {best_epoch} | Val Top-1: {best_val1:.2f}% | Test Top-1: {test1:.2f}% | Test Top-3: {test3:.2f}%", flush=True)


if __name__ == "__main__":
    main()
