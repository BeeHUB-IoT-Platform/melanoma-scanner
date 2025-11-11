
from __future__ import annotations
from pathlib import Path
from typing import Dict, List
from PIL import Image

def crop_lesions(image_dir: str, detections: Dict[str, List[Dict]], out_dir: str, pad: int = 10):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for fname, dets in detections.items():
        p = Path(image_dir)/fname
        img = Image.open(p).convert("RGB")
        W, H = img.size
        for i, d in enumerate(dets):
            x1,y1,x2,y2 = [int(v) for v in d["bbox"]]
            x1 = max(0, x1-pad); y1 = max(0, y1-pad)
            x2 = min(W, x2+pad); y2 = min(H, y2+pad)
            crop = img.crop((x1,y1,x2,y2))
            crop.save(out/f"{p.stem}_det{i:02d}.jpg", quality=95)
