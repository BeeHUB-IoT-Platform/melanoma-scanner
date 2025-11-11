
from __future__ import annotations
import os, time, math, json, random
from pathlib import Path
from typing import Tuple
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler
from .classifier import MelanomaClassifier
from ..utils.metrics import compute_binary_metrics

class ImageFolderBinary(Dataset):
    def __init__(self, root, img_size=384):
        self.root = Path(root)
        self.samples = []
        self.class_to_idx = {}
        classes = []
        for cls_dir in sorted([d for d in self.root.iterdir() if d.is_dir()]):
            classes.append(cls_dir.name)
        classes = sorted(classes)
        for i, c in enumerate(classes):
            self.class_to_idx[c] = i
        # Expect classes: melanoma, non_melanoma (binary). Map melanoma->1, other->0
        for c in classes:
            for p in (self.root / c).glob("*"):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    y = 1 if "melanoma" in c.lower() else 0
                    self.samples.append((p, y))
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        p, y = self.samples[idx]
        img = Image.open(p).convert("RGB")
        return self.tf(img), torch.tensor(y, dtype=torch.float32)

def train_binary(data_dir: str, out_dir: str, model_name="tf_efficientnet_b3_ns", epochs=10, batch_size=32, lr=1e-3):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    train_ds = ImageFolderBinary(Path(data_dir)/"train")
    val_ds = ImageFolderBinary(Path(data_dir)/"val")
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MelanomaClassifier(model_name, pretrained=True, n_classes=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = create_optimizer_v2(model, opt="adamw", lr=lr, weight_decay=1e-4)

    best_auc = -1.0; best_path = out/"best.pt"
    for epoch in range(1, epochs+1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(train_ds)

        # validate
        model.eval()
        probs, ys = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device)
                logits = model(xb)
                pb = torch.sigmoid(logits).cpu().numpy()
                probs.extend(pb.tolist())
                ys.extend(yb.numpy().tolist())
        metrics = compute_binary_metrics(np.array(ys), np.array(probs), threshold=0.5)
        print(f"Epoch {epoch:03d} | loss={tr_loss:.4f} | AUC={metrics['AUC']:.4f} | sens={metrics['sensitivity']:.3f} | spec={metrics['specificity']:.3f}")
        # save
        torch.save({"model": model.state_dict(), "model_name": model_name}, out/f"epoch_{epoch:03d}.pt")
        if metrics["AUC"] > best_auc:
            best_auc = metrics["AUC"]
            torch.save({"model": model.state_dict(), "model_name": model_name}, best_path)
            with open(out/"val_metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
    return str(best_path)
