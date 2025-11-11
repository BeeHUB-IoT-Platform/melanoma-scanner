
from __future__ import annotations
import json, random, shutil
from pathlib import Path
from typing import List
from PIL import Image
from tqdm import tqdm

def _find_images(root: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    files = []
    for p in root.rglob("*"):
        if p.suffix.lower() in exts:
            files.append(p)
    return files

def resize_and_copy(src: Path, dst: Path, size: int):
    img = Image.open(src).convert("RGB")
    img = img.resize((size, size))
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, quality=95)

def build(roots: List[str], out_dir: str, img_size: int = 384, val_pct: float = 0.1, test_pct: float = 0.1):
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "val").mkdir(parents=True, exist_ok=True)
    (out / "test").mkdir(parents=True, exist_ok=True)

    # label mapping from folder names
    images, labels = [], []
    for root in roots:
        r = Path(root)
        # expect subfolders by class: melanoma, non_melanoma
        for cls_dir in r.iterdir():
            if not cls_dir.is_dir():
                continue
            cls_name = cls_dir.name
            for f in _find_images(cls_dir):
                images.append(f)
                labels.append(cls_name)

    idx = list(range(len(images)))
    random.shuffle(idx)
    n = len(idx)
    n_test = int(n * test_pct)
    n_val = int(n * val_pct)
    splits = {
        "test": idx[:n_test],
        "val": idx[n_test:n_test+n_val],
        "train": idx[n_test+n_val:]
    }

    for split, split_idx in splits.items():
        for i in tqdm(split_idx, desc=f"Preparing {split}"):
            src = images[i]
            cls_name = labels[i]
            dst = out / split / cls_name / src.name
            resize_and_copy(src, dst, img_size)

    # metadata
    with open(out / "labels.json", "w", encoding="utf-8") as f:
        json.dump({"classes": sorted(set(labels))}, f, ensure_ascii=False, indent=2)
