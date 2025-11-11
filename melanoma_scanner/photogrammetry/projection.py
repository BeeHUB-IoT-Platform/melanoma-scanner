
from __future__ import annotations
import json, math
from pathlib import Path
from typing import Dict, Tuple, List
import numpy as np
import trimesh

def load_sfm_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def pixel_ray(K: np.ndarray, R: np.ndarray, t: np.ndarray, uv: Tuple[float,float]) -> Tuple[np.ndarray, np.ndarray]:
    """Backproject pixel (u,v) to a ray in world coordinates from camera center C.
    K: 3x3 intrinsics
    R: 3x3 rotation (world->cam) or (cam->world) depending on convention
    t: 3x1 translation (world->cam) with R? We assume standard: x_cam = R * x_world + t
    """
    # Camera center in world: C = -R.T @ t
    C = -R.T @ t.reshape(3,1)
    # direction in camera coords: d_cam = K^{-1} [u v 1]^T
    Kinv = np.linalg.inv(K)
    d_cam = Kinv @ np.array([[uv[0]],[uv[1]],[1.0]])
    # direction in world: d_world = R.T @ d_cam (no translation)
    d_world = (R.T @ d_cam).reshape(3)
    d_world = d_world/np.linalg.norm(d_world)
    return C.reshape(3), d_world

def intersect_ray_mesh(origin: np.ndarray, direction: np.ndarray, mesh: trimesh.Trimesh) -> Tuple[bool, np.ndarray]:
    locations, index_ray, _ = mesh.ray.intersects_location(ray_origins=[origin], ray_directions=[direction])
    if len(locations) == 0:
        return False, None
    # take nearest hit
    dists = np.linalg.norm(locations - origin, axis=1)
    idx = np.argmin(dists)
    return True, locations[idx]

def parse_cameras_from_sfm(sfm: Dict) -> Dict[str, Dict]:
    """Return dict mapping image filename -> dict with intrinsics/extrinsics."""
    cams = {}
    # The structure of JSON from aliceVision_convertSfmFormat is documented by AliceVision;
    # here we handle common fields.
    views = {v["viewId"]: v for v in sfm.get("views", [])}
    poses = {p["poseId"]: p for p in sfm.get("poses", [])}
    intrinsics = {i["intrinsicId"]: i for i in sfm.get("intrinsics", [])}
    for p in sfm.get("poses", []):
        pid = p["poseId"]
        vId = p["viewId"]
        view = views.get(vId, {})
        intr = intrinsics.get(view.get("intrinsicId"))
        if not intr:
            continue
        K = np.array([[intr["pxFocalLength"], 0, intr["principalPoint"][0]],
                      [0, intr["pxFocalLength"], intr["principalPoint"][1]],
                      [0, 0, 1]], dtype=np.float64)
        R = np.array(p["pose"]["transform"]["rotation"], dtype=np.float64)  # 3x3
        C = np.array(p["pose"]["transform"]["center"], dtype=np.float64)    # camera center
        # Convert to t such that x_cam = R*(x_world - C)
        t = -R @ C.reshape(3,1)
        cams[Path(view["path"]).name] = {"K": K, "R": R, "t": t.reshape(3)}
    return cams

def project_detections_to_mesh(sfm_json: str, mesh_path: str, detections: Dict[str, List[Dict]]) -> List[Dict]:
    sfm = load_sfm_json(sfm_json)
    cam_map = parse_cameras_from_sfm(sfm)
    mesh = trimesh.load(mesh_path, process=False)
    results = []
    for fname, dets in detections.items():
        if fname not in cam_map:
            # try to ignore path differences
            key = next((k for k in cam_map if k in fname or fname in k), None)
            if key:
                cam = cam_map[key]
            else:
                continue
        else:
            cam = cam_map[fname]
        K = cam["K"]; R = cam["R"]; t = cam["t"]
        for d in dets:
            x1,y1,x2,y2 = d["bbox"]
            u = (x1 + x2)/2.0
            v = (y1 + y2)/2.0
            origin, direction = pixel_ray(K, R, t, (u,v))
            hit, xyz = intersect_ray_mesh(origin, direction, mesh)
            if hit:
                results.append({"image": fname, "bbox": d["bbox"], "score": d.get("score", 0.0), "point3d": xyz.tolist()})
    return results
