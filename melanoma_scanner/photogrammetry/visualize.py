
from __future__ import annotations
from typing import List, Dict
from pathlib import Path
import numpy as np
import trimesh
from pygltflib import GLTF2, Scene, Node, Mesh, Buffer, BufferView, Accessor, Asset, Primitive, PBRMetallicRoughness

def export_markers_ply(mesh_path: str, markers: List[Dict], out_path: str):
    base = trimesh.load(mesh_path, process=False)
    # Create small spheres for each marker and merge
    spheres = []
    for m in markers:
        xyz = np.array(m["point3d"])
        sp = trimesh.creation.icosphere(subdivisions=2, radius=3.0)  # 3 mm radius marker
        sp.apply_translation(xyz)
        spheres.append(sp)
    if spheres:
        all_markers = trimesh.util.concatenate(spheres)
        scene = trimesh.util.concatenate([base, all_markers])
    else:
        scene = base
    scene.export(out_path)

def export_markers_glb(mesh_path: str, markers: List[Dict], out_glb: str):
    # Simpler approach: export a PLY with markers; glb export using trimesh is also supported.
    scene = trimesh.load(mesh_path, process=False)
    spheres = []
    for m in markers:
        xyz = np.array(m["point3d"])
        sp = trimesh.creation.icosphere(subdivisions=2, radius=3.0)
        sp.visual.vertex_colors = [255,0,0,255]  # red markers
        sp.apply_translation(xyz)
        spheres.append(sp)
    if spheres:
        merge = trimesh.util.concatenate([scene] + spheres)
    else:
        merge = scene
    merge.export(out_glb)
