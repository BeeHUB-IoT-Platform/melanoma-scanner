
from __future__ import annotations
import subprocess, shutil, json
from pathlib import Path
from typing import Optional
from ..utils.logging import log

def run_meshroom(meshroom_bin: str, images_dir: str, output_dir: str, force_compute: bool=True) -> None:
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    cmd = [meshroom_bin, "--input", images_dir, "--output", str(out)]
    if force_compute:
        cmd.append("--forceCompute")
    log.info(f"Running Meshroom: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def export_sfm_to_json(alicevision_bin_dir: Optional[str], sfm_abc: str, out_json: str) -> None:
    """Use aliceVision_convertSfmFormat binary to convert sfm.abc to JSON if available.
    alicevision_bin_dir should point to Meshroom's AliceVision binaries dir, typically:
    {Meshroom}/aliceVision/bin/aliceVision_convertSfmFormat
    """
    if not alicevision_bin_dir:
        raise RuntimeError("alicevision_bin_dir is required to export SFM to JSON.")
    bin_path = Path(alicevision_bin_dir)/"aliceVision_convertSfmFormat"
    if not bin_path.exists():
        raise FileNotFoundError(f"Not found: {bin_path}")
    cmd = [str(bin_path), "--input", sfm_abc, "--output", out_json]
    log.info(f"Exporting SFM to JSON: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
