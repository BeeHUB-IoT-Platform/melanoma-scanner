
from __future__ import annotations
import click, json
from pathlib import Path
from .utils.logging import log
from .data.fetch_isic import search_images, download_images
from .data.fetch_kaggle import download as kaggle_download, kaggle_available
from .data.build_dataset import build as build_dataset
from .models.train import train_binary
from .models.infer import predict_image
from .realtime.scan3d_pipeline import run_scan3d

@click.group()
def main():
    """melanoma-scanner CLI"""

@main.command()
@click.option("--source", type=click.Choice(["isic","kaggle"]), required=True)
@click.option("--query", type=str, default="")
@click.option("--n", "n_images", type=int, default=100)
@click.option("--out", "out_dir", type=str, required=True)
def fetch(source, query, n_images, out_dir):
    """Fetch images from ISIC Archive or Kaggle.
    For Kaggle, pass a dataset slug in --query (e.g. kmader/skin-cancer-mnist-ham10000).
    """
    if source == "isic":
        items = search_images(query=query, limit=n_images)
        download_images(items, out_dir)
    elif source == "kaggle":
        if not kaggle_available():
            raise click.ClickException("Kaggle CLI not available. Install `pip install kaggle` & add credentials.")
        kaggle_download(query, out_dir)

@main.command("build-dataset")
@click.option("--roots", multiple=True, required=True, help="Folders of images grouped in class subfolders (melanoma / non_melanoma).")
@click.option("--out", "out_dir", required=True)
@click.option("--img-size", type=int, default=384)
@click.option("--val-pct", type=float, default=0.1)
@click.option("--test-pct", type=float, default=0.1)
def build_dataset_cmd(roots, out_dir, img_size, val_pct, test_pct):
    build_dataset(list(roots), out_dir, img_size, val_pct, test_pct)
    log.info(f"Prepared dataset at {out_dir}")

@main.command()
@click.option("--data", "data_dir", required=True)
@click.option("--out", "out_dir", required=True)
@click.option("--model-name", default="tf_efficientnet_b3_ns")
@click.option("--epochs", type=int, default=10)
@click.option("--batch-size", type=int, default=32)
@click.option("--lr", type=float, default=1e-3)
def train(data_dir, out_dir, model_name, epochs, batch_size, lr):
    best = train_binary(data_dir, out_dir, model_name, epochs, batch_size, lr)
    log.info(f"Best weights: {best}")

@main.command()
@click.option("--image", "image_path", required=True)
@click.option("--weights", "weights_path", required=True)
def predict(image_path, weights_path):
    prob = predict_image(image_path, weights_path)
    print(json.dumps({"melanoma_probability": prob, "is_positive": prob>=0.5}, indent=2))

@main.command()
@click.option("--images", "images_dir", required=True, help="Folder with full-body photos")
@click.option("--weights", "weights_path", required=False, help="YOLO weights for lesion detection (optional)")
@click.option("--meshroom", "meshroom_bin", required=True, help="Path to meshroom_photogrammetry binary")
@click.option("--alicevision", "alicevision_bin_dir", required=True, help="Path to Meshroom's aliceVision/bin")
@click.option("--out", "out_dir", required=True)
def scan3d(images_dir, weights_path, meshroom_bin, alicevision_bin_dir, out_dir):
    out = run_scan3d(images_dir, meshroom_bin, out_dir, alicevision_bin_dir, model_weights_for_detection=weights_path)
    log.info(f"""Outputs:
- SFM JSON: {out['sfm_json']}
- Mesh OBJ: {out['mesh_obj']}
- 2D detections: {out['detections_2d']}
- 3D lesions: {out['lesions_json']}
- Annotated PLY: {out['annotated_ply']}
- Annotated GLB: {out['annotated_glb']}
""")
