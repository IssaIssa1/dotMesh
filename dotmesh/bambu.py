"""Bambu Studio 3MF packaging, print-bed checks, and macOS slicer handoff."""
from __future__ import annotations

import html
import math
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import trimesh

PLA_DENSITY_G_CM3 = 1.24

PRINTERS: dict[str, dict] = {
    "p1s": {"id": "p1s", "name": "Bambu Lab P1S / X1C", "bed_mm": (256, 256, 256)},
    "a1": {"id": "a1", "name": "Bambu Lab A1", "bed_mm": (256, 256, 256)},
    "a1_mini": {"id": "a1_mini", "name": "Bambu Lab A1 mini", "bed_mm": (180, 180, 180)},
    "h2d": {"id": "h2d", "name": "Bambu Lab H2D", "bed_mm": (325, 320, 325)},
}

_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""

_RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "model").lower()).strip("-")
    return s[:48] or "model"


def find_bambu_app() -> Path | None:
    home = Path.home()
    candidates = [
        Path("/Applications/BambuStudio.app"),
        Path("/Applications/Bambu Studio.app"),
        home / "Applications" / "BambuStudio.app",
        home / "Applications" / "Bambu Studio.app",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def slicer_info() -> dict:
    app = find_bambu_app()
    return {
        "installed": app is not None,
        "app_name": app.name if app else None,
        "app_path": str(app) if app else None,
        "printers": [
            {"id": p["id"], "name": p["name"], "bed_mm": list(p["bed_mm"])}
            for p in PRINTERS.values()
        ],
    }


def print_summary(
    *,
    bbox_mm: dict | list | tuple,
    volume_mm3: float,
    spec: dict | None = None,
    printer_id: str = "p1s",
    fit_to_bed: bool = False,
) -> dict:
    printer = PRINTERS.get(printer_id) or PRINTERS["p1s"]
    bx, by, bz = printer["bed_mm"]
    if isinstance(bbox_mm, dict):
        w, d, h = float(bbox_mm.get("W", 0)), float(bbox_mm.get("D", 0)), float(bbox_mm.get("H", 0))
    elif len(bbox_mm) == 6:
        w = float(bbox_mm[3] - bbox_mm[0])
        d = float(bbox_mm[4] - bbox_mm[1])
        h = float(bbox_mm[5] - bbox_mm[2])
    else:
        w, d, h = (float(bbox_mm[0]), float(bbox_mm[1]), float(bbox_mm[2]))

    fits_native = w <= bx and d <= by and h <= bz
    max_fit_scale = min(bx / max(w, 1e-6), by / max(d, 1e-6), bz / max(h, 1e-6))
    fit_scale = round(math.floor(max_fit_scale * 1000) / 1000, 3) if not fits_native else 1.0
    applied_scale = fit_scale if (fit_to_bed and not fits_native) else 1.0

    sw, sd, sh = round(w * applied_scale, 1), round(d * applied_scale, 1), round(h * applied_scale, 1)
    scaled_vol_cm3 = max(0.0, (float(volume_mm3) * (applied_scale ** 3)) / 1000.0)

    interior = (spec or {}).get("interior") or {}
    is_hollow = interior.get("type") == "hollow"
    symmetry = (spec or {}).get("symmetry") or ""
    vase_candidate = symmetry == "axisymmetric" and bool(interior.get("open_top")) and not bool(interior.get("open_bottom"))

    # Hollow solids already represent shell volume; solid meshes print with 2 walls + 15% infill.
    fill_factor = 0.68 if is_hollow else 0.28
    filament_g = max(1, round(scaled_vol_cm3 * fill_factor * PLA_DENSITY_G_CM3))
    preset = "0.20mm Standard @BBL · Spiral Vase" if vase_candidate else "0.20mm Standard @BBL (2 walls, 15% infill)"

    return {
        "printer": {"id": printer["id"], "name": printer["name"], "bed_mm": [bx, by, bz]},
        "fits_native": fits_native,
        "fit_scale": fit_scale,
        "applied_scale": applied_scale,
        "size_mm": {"W": sw, "D": sd, "H": sh},
        "filament_pla_g": filament_g,
        "preset": preset,
        "vase_mode_suggested": vase_candidate,
    }


def write_3mf(stl_path: Path, out_path: Path, *, title: str = "dotMesh model", scale: float = 1.0) -> dict:
    """Package a Z-up mm STL mesh into a 3MF container with unit and part-name metadata."""
    mesh = trimesh.load_mesh(stl_path, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError("mesh is empty")

    if scale != 1.0:
        verts *= float(scale)

    # Center X/Y on the origin and place the base flat at Z = 0 for slicer build plates.
    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    verts[:, 0] -= (mins[0] + maxs[0]) * 0.5
    verts[:, 1] -= (mins[1] + maxs[1]) * 0.5
    verts[:, 2] -= mins[2]

    safe_title = html.escape(title.strip() or "dotMesh model", quote=True)
    v_lines = "\n".join(f'          <vertex x="{x:.5f}" y="{y:.5f}" z="{z:.5f}"/>' for x, y, z in verts)
    t_lines = "\n".join(f'          <triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in faces)

    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        f'  <metadata name="Title">{safe_title}</metadata>\n'
        '  <metadata name="Application">dotMesh</metadata>\n'
        '  <resources>\n'
        f'    <object id="1" name="{safe_title}" type="model">\n'
        '      <mesh>\n'
        '        <vertices>\n'
        f'{v_lines}\n'
        '        </vertices>\n'
        '        <triangles>\n'
        f'{t_lines}\n'
        '        </triangles>\n'
        '      </mesh>\n'
        '    </object>\n'
        '  </resources>\n'
        '  <build>\n'
        '    <item objectid="1"/>\n'
        '  </build>\n'
        '</model>\n'
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("_rels/.rels", _RELS)
        zf.writestr("3D/3dmodel.model", model_xml)

    span = verts.max(axis=0) - verts.min(axis=0)
    return {
        "file": out_path.name,
        "bytes": out_path.stat().st_size,
        "vertices": int(len(verts)),
        "triangles": int(len(faces)),
        "bbox_mm": {"W": round(float(span[0]), 2), "D": round(float(span[1]), 2), "H": round(float(span[2]), 2)},
    }


def open_in_bambu(file_path: Path, *, mock: bool = False) -> dict:
    """Open a .3mf/.stl file in Bambu Studio on macOS, or return mock handoff metadata."""
    app = find_bambu_app()
    if mock or app is None:
        return {
            "mode": "mock",
            "launched": False,
            "installed": app is not None,
            "app_name": app.name if app else None,
        }
    subprocess.run(["open", "-a", str(app), str(file_path)], check=True, timeout=10)
    return {
        "mode": "live",
        "launched": True,
        "installed": True,
        "app_name": app.name,
    }
