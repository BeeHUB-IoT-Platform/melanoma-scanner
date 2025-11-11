
"""YOLOv8 wrapper for lesion proposals in whole-body photos.
If no fine-tuned weights are provided, uses a default generic model (may produce many FPs).
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Optional
from ultralytics import YOLO

def detect_lesions(image_dir: str, weights: Optional[str]=None, conf: float = 0.25) -> Dict[str, List[Dict]]:
    model = YOLO(weights or "yolov8n.pt")  # placeholder; recommended to fine-tune on lesions
    results = {}
    img_paths = sorted([p for p in Path(image_dir).glob("*") if p.suffix.lower() in {".jpg",".jpeg",".png"}])
    for p in img_paths:
        r = model.predict(source=str(p), conf=conf, verbose=False)[0]
        dets = []
        for b in r.boxes:
            xyxy = b.xyxy.cpu().numpy()[0].tolist()
            score = float(b.conf.cpu().numpy()[0])
            cls = int(b.cls.cpu().numpy()[0])
            dets.append({"bbox": xyxy, "score": score, "class": cls})
        results[str(p.name)] = dets
    return results
