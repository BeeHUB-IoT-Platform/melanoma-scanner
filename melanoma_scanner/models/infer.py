
from __future__ import annotations
from pathlib import Path
import torch, torch.nn as nn
from torchvision import transforms
from PIL import Image
from .classifier import MelanomaClassifier

def load_model(weights_path: str, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device)
    model_name = ckpt.get("model_name", "tf_efficientnet_b3_ns")
    model = MelanomaClassifier(model_name, pretrained=False, n_classes=1)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((384,384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return model, tf, device

@torch.no_grad()
def predict_image(image_path: str, weights_path: str) -> float:
    model, tf, device = load_model(weights_path)
    img = Image.open(image_path).convert("RGB")
    xb = tf(img).unsqueeze(0).to(device)
    logits = model(xb).squeeze(0)
    prob = torch.sigmoid(logits).item()
    return float(prob)
