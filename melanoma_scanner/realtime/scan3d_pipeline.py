
from __future__ import annotations
import json, shutil
from pathlib import Path
from typing import Optional
from ..detection.yolo_detector import detect_lesions
from ..photogrammetry.meshroom_runner import run_meshroom, export_sfm_to_json
from ..photogrammetry.projection import project_detections_to_mesh
from ..photogrammetry.visualize import export_markers_ply, export_markers_glb
from ..utils.io import save_json

def run_scan3d(images_dir: str, meshroom_bin: str, out_dir: str, alicevision_bin_dir: str, model_weights_for_detection: Optional[str] = None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    # 1) Run Meshroom
    run_meshroom(meshroom_bin, images_dir, str(out))
    # Meshroom typical outputs:
    sfm_abc = out / "StructureFromMotion" / "sfm.abc"
    mesh_obj = out / "Texturing" / "texturedMesh.obj"
    if not sfm_abc.exists():
        # try alternative
        sfm_abc = next(out.rglob("sfm.abc"))
    if not mesh_obj.exists():
        mesh_obj = next(out.rglob("*.obj"))
    # 2) Export SFM JSON
    sfm_json = out / "StructureFromMotion" / "sfm.json"
    export_sfm_to_json(alicevision_bin_dir, str(sfm_abc), str(sfm_json))
    # 3) Detect lesions in 2D images
    detections = detect_lesions(images_dir, weights=model_weights_for_detection, conf=0.25)
    save_json(detections, out / "detections_2d.json")
    # 4) Project to 3D
    markers = project_detections_to_mesh(str(sfm_json), str(mesh_obj), detections)
    save_json(markers, out / "lesions.json")
    # 5) Export annotated mesh
    export_markers_ply(str(mesh_obj), markers, str(out / "annotated_lesions.ply"))
    export_markers_glb(str(mesh_obj), markers, str(out / "annotated.glb"))
    return {
        "sfm_json": str(sfm_json),
        "mesh_obj": str(mesh_obj),
        "detections_2d": str(out / "detections_2d.json"),
        "lesions_json": str(out / "lesions.json"),
        "annotated_ply": str(out / "annotated_lesions.ply"),
        "annotated_glb": str(out / "annotated.glb"),
    }
