"""Solid -> STL (Z up, mm, for printing) and GLB (Y up, for three.js)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from manifold3d import Manifold


def to_trimesh(m: Manifold) -> trimesh.Trimesh:
    mesh = m.to_mesh()
    verts = np.asarray(mesh.vert_properties)[:, :3]
    faces = np.asarray(mesh.tri_verts)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=True)


def export(m: Manifold, out_dir: Path, color=(200, 90, 60, 255)) -> dict:
    tm = to_trimesh(m)
    stl = out_dir / "mesh.stl"
    glb = out_dir / "mesh.glb"
    tm.export(stl)
    y_up = tm.copy()
    y_up.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    y_up.visual.face_colors = color
    y_up.export(glb)
    return {
        "stl": stl.name,
        "glb": glb.name,
        "watertight": bool(tm.is_watertight),
        "bodies": int(len(tm.split(only_watertight=False))),
        "volume_mm3": round(float(m.volume()), 2),
        "triangles": int(len(tm.faces)),
        "bbox_mm": [round(float(v), 3) for v in m.bounding_box()],
    }
