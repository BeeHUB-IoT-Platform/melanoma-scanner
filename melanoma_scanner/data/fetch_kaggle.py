
"""Kaggle dataset fetcher - wraps `kaggle` CLI (requires credentials at ~/.kaggle/kaggle.json).
This module uses subprocess to call the CLI so users don't need to import kaggle in Python.
"""
from __future__ import annotations
import subprocess, shutil
from pathlib import Path
from ..utils.logging import log

def kaggle_available() -> bool:
    return shutil.which("kaggle") is not None

def download(dataset: str, out_dir: str):
    """Download a Kaggle dataset slug, e.g. 'kmader/skin-cancer-mnist-ham10000'"""
    if not kaggle_available():
        raise RuntimeError("Kaggle CLI not found. Install with `pip install kaggle` and place credentials.")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", dataset, "-p", str(out), "--unzip"]
    log.info(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    log.info(f"Dataset downloaded to {out}")
