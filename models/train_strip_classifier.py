"""Train an EfficientNet-B0 visual classifier on real Indian medicine strips (RAM-cached, RTX 4050 CUDA)."""

from __future__ import annotations

import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
SPLITS_PATH = ROOT / "dataset" / "splits.json"
MODELS_DIR = ROOT / "models"


class _MetallicGlare:
    """Simulate random specular foil glare found on phone photos of blister strips."""

    def __init__(self, p: float = 0.35):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.array(img, dtype=np.float32)
        h, w = arr.shape[:2]
        cx = random.uniform(0.15, 0.85)
        cy = random.uniform(0.15, 0.85)
        radius = random.uniform(0.08, 0.25)
        strength = random.uniform(45.0, 120.0)
        x = np.linspace(0, 1, w, dtype=np.float32)
        y = np.linspace(0, 1, h, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        spot = strength * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / max(radius ** 2, 1e-3))
        out = np.clip(arr + spot[..., None], 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")


class _OptionalBlur:
    def __init__(self, p: float = 0.2):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.1)))


class StripDataset(Dataset):
    def __init__(self, items: list[dict], class_to_idx: dict[str, int], transform, repeat: int = 1):
        self.images: list[Image.Image] = []
        self.labels: list[int] = []
        for item in items:
            with Image.open(ROOT / item["path"]) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((256, 256))
                self.images.append(rgb.copy())
            self.labels.append(class_to_idx[item["brand_family"]])
        self.transform = transform
        self.repeat = max(1, repeat)

    def __len__(self) -> int:
        return len(self.images) * self.repeat

    def __getitem__(self, idx: int):
        base = idx % len(self.images)
        return self.transform(self.images[base]), self.labels[base]


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    top1 = top3 = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total += y.size(0)
            top1 += (logits.argmax(dim=1) == y).sum().item()
            k = min(3, logits.size(1))
            _, topk = logits.topk(k, dim=1)
            top3 += (topk == y.unsqueeze(1)).any(dim=1).sum().item()
    return (100.0 * top1 / max(total, 1)), (100.0 * top3 / max(total, 1))


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    classes = splits["classes"]
    class_to_idx = {c: i for i, c in enumerate(classes)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Preloading images into RAM for {len(classes)} classes "
          f"({len(splits['train'])} train / {len(splits['val'])} unseen val)...", flush=True)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.62, 1.0)),
        transforms.RandomRotation(30, fill=245),
        transforms.RandomPerspective(distortion_scale=0.18, p=0.35, fill=245),
        transforms.ColorJitter(brightness=0.32, contrast=0.32, saturation=0.22, hue=0.04),
        _MetallicGlare(p=0.35),
        _OptionalBlur(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = StripDataset(splits["train"], class_to_idx, train_tf, repeat=4)
    val_ds = StripDataset(splits["val"], class_to_idx, val_tf, repeat=1)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_feats = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35, inplace=True),
        nn.Linear(in_feats, len(classes)),
    )
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    epochs = 18
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_metrics = {"top1": 0.0, "top3": 0.0, "epoch": 0}
    history = []
    t0 = time.perf_counter()

    print(f"Training EfficientNet-B0 on {device} for {epochs} epochs...", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
        scheduler.step()

        top1, top3 = _evaluate(model, val_loader, device)
        avg_loss = running_loss / max(len(train_loader), 1)
        history.append({"epoch": epoch, "loss": round(avg_loss, 4), "val_top1": round(top1, 2), "val_top3": round(top3, 2)})
        print(f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | val_top1={top1:.1f}% | val_top3={top3:.1f}%", flush=True)

        score = top1 + 0.05 * top3
        if score >= best_score:
            best_score = score
            best_metrics = {"top1": round(top1, 2), "top3": round(top3, 2), "epoch": epoch}
            torch.save(
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                MODELS_DIR / "strip_classifier.pt",
            )
            (MODELS_DIR / "strip_classifier_meta.json").write_text(
                json.dumps(
                    {
                        "model_name": "efficientnet_b0",
                        "classes": classes,
                        "class_meta": splits["class_meta"],
                        "val_top1": round(top1, 2),
                        "val_top3": round(top3, 2),
                        "best_epoch": epoch,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "architecture": "EfficientNet-B0 (ImageNet pretrained + fine-tuned)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "epochs": epochs,
        "elapsed_seconds": elapsed,
        "n_classes": len(classes),
        "n_train_base": len(splits["train"]),
        "n_val_unseen": len(splits["val"]),
        "best_epoch": best_metrics["epoch"],
        "best_val_top1_pct": best_metrics["top1"],
        "best_val_top3_pct": best_metrics["top3"],
        "history": history,
    }
    (MODELS_DIR / "training_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nSaved best checkpoint -> {MODELS_DIR / 'strip_classifier.pt'} "
        f"(Best epoch {best_metrics['epoch']}: Top-1={best_metrics['top1']}%, Top-3={best_metrics['top3']}%, {elapsed}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
