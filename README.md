
# melanoma-scanner

**Open-source 3D melanoma scanner** that combines:
- dataset fetching from public sources (ISIC Archive, Kaggle) and dataset building,
- training an image classifier (melanoma vs non-melanoma) with PyTorch + timm,
- optional lesion detection with YOLOv8 for whole-body photographs,
- Meshroom (AliceVision) photogrammetry to reconstruct a textured 3D human mesh from photos,
- projection of 2D lesion detections onto the 3D mesh and export of an annotated 3D model (PLY/GLB),
- a single CLI: `melanoma-scanner`.

> ⚠️ **Clinical disclaimer**: This software is **research-only** and **not a medical device**.
> It must **not** be used for diagnosis or patient management without a formal clinical validation and regulatory approval.

## Quick start (Linux)

```bash
# 1) Create a virtualenv and install the package
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .

# 2) Authenticate sources you want to use
# ISIC: no key required for public datasets, but rate-limited.
# Kaggle: `pip install kaggle` and place your ~/.kaggle/kaggle.json credentials file.

# 3) Fetch images (example: ISIC 2024 + dermoscopic)
melanoma-scanner fetch --source isic --query "melanoma" --n 1000 --out data/raw/isic_melanoma
melanoma-scanner fetch --source isic --query "nevus" --n 2000 --out data/raw/isic_nevus

# 4) Build a single dataset with splits and metadata
melanoma-scanner build-dataset --roots data/raw/isic_melanoma data/raw/isic_nevus --out data/processed --img-size 384

# 5) Train a binary classifier (melanoma vs other)
melanoma-scanner train --data data/processed --epochs 25 --model-name tf_efficientnet_b3_ns --batch-size 32 --out runs/b3

# 6) Run inference on a single image
melanoma-scanner predict --image path/to/photo.jpg --weights runs/b3/best.pt

# 7) Whole-body 3D scan + lesion mapping (requires Meshroom installed)
melanoma-scanner scan3d --images /path/to/body_photos --weights runs/b3/best.pt --meshroom /opt/Meshroom/meshroom_photogrammetry --out workspace/scan01
```

## Meshroom install helper

For a Colab-like environment, a convenience script is provided:
```
bash scripts/install_meshroom.sh
```

## Exports

- `scan3d` produces:
  - `model_textured.obj/.mtl/.png` (textured mesh from Meshroom),
  - `lesions.json` (all detections with image-space boxes and projected 3D points),
  - `annotated_lesions.ply` (mesh with lesion markers as colored points),
  - `annotated.glb` (glTF scene with lesion markers).

## Ethics and fairness

- Class imbalance handling (focal loss / weighted sampling).
- Optional per-skin-tone performance reporting when metadata is available.
- Reproducible seeds and transparent metrics (ROC/AUC, sensitivity, specificity, PPV/NPV).
