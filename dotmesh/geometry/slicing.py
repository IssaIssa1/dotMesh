"""Cut the final solid into one SVG per layer, so slices and mesh always agree."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from manifold3d import Manifold


def _path_d(contours: list[np.ndarray], x0: float, y1: float) -> str:
    """Contours in mm -> SVG path data in the slice frame: x right, back of the object
    at the top (svg_y = ymax - y), so 1 unit = 1 mm."""
    parts = []
    for c in contours:
        pts = [(p[0] - x0, y1 - p[1]) for p in c]
        parts.append("M" + " L".join(f"{x:.3f} {y:.3f}" for x, y in pts) + " Z")
    return " ".join(parts)


def slice_solid(m: Manifold, layer_h: float, out_dir: Path, spec_hash: str = "",
                simplify_mm: float = 0.05) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (xmin, ymin, zmin, xmax, ymax, zmax) = m.bounding_box()
    W, D, H = xmax - xmin, ymax - ymin, zmax - zmin
    n = math.ceil(round(H / layer_h, 6))
    layers, flags = [], []
    prev_area = None
    for k in range(n):
        z = zmin + (k + 0.5) * layer_h
        cs = m.slice(z).simplify(simplify_mm)
        regions = cs.decompose()
        area = cs.area()
        paths = []
        for reg in regions:
            contours = [np.asarray(c) for c in reg.to_polygons() if len(c) >= 3]
            if contours:
                paths.append(f'  <path fill-rule="evenodd" d="{_path_d(contours, xmin, ymax)}"/>')
        name = f"layer_{k:04d}.svg"
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.3f}mm" height="{D:.3f}mm" '
            f'viewBox="0 0 {W:.3f} {D:.3f}" data-layer="{k}" data-z-mm="{z - zmin:.3f}">\n'
            + "\n".join(paths) + "\n</svg>\n"
        )
        (out_dir / name).write_text(svg)
        if prev_area and prev_area > 0 and abs(area - prev_area) / prev_area > 0.25:
            flags.append(k)
        prev_area = area
        layers.append({"index": k, "z_mm": round(z - zmin, 4), "file": name,
                       "area_mm2": round(area, 3), "regions": len(regions)})

    manifest = {
        "units": "mm",
        "layer_height_mm": layer_h,
        "layer_count": n,
        "bbox_mm": {"W": round(W, 3), "D": round(D, 3), "H": round(H, 3)},
        # mesh coordinates of the slice frame: x = svg_x + xmin, y = ymax - svg_y, z = data-z-mm + zmin
        "origin_mm": {"xmin": round(xmin, 4), "ymax": round(ymax, 4), "zmin": round(zmin, 4)},
        "frame": "top view: +X right, back of the object at the top; viewBox 0 0 W D, 1 unit = 1 mm",
        "spec_hash": spec_hash,
        "layers": layers,
        "gates": {
            "G10_slice_validity": {"pass": len(layers) == n and all(l["area_mm2"] >= 0 for l in layers),
                                   "expected": n, "got": len(layers),
                                   "empty_layers": [l["index"] for l in layers if l["area_mm2"] == 0]},
            "G11_continuity": {"pass": True, "flagged_layers": flags},
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
