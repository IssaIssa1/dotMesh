from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import trimesh

from dotmesh import bambu


def test_write_3mf_centers_and_scales_in_millimeters(tmp_path: Path):
    box = trimesh.creation.box(extents=(100.0, 60.0, 40.0))
    box.apply_translation((25.0, -15.0, 30.0))
    stl = tmp_path / "mesh.stl"
    box.export(stl)

    out = tmp_path / "vase.3mf"
    meta = bambu.write_3mf(stl, out, title='Ceramic "Vase" & Neck', scale=0.5)
    assert out.exists()
    assert meta["triangles"] == len(box.faces)
    assert meta["bbox_mm"] == {"W": 50.0, "D": 30.0, "H": 20.0}

    with zipfile.ZipFile(out) as zf:
        assert set(zf.namelist()) == {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"}
        root = ET.fromstring(zf.read("3D/3dmodel.model"))

    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    assert root.attrib["unit"] == "millimeter"
    verts = [
        (float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"]))
        for v in root.findall(".//m:vertex", ns)
    ]
    zs = [v[2] for v in verts]
    assert min(zs) == 0.0
    assert max(zs) == 20.0


def test_print_summary_and_mock_handoff(tmp_path: Path):
    summary = bambu.print_summary(
        bbox_mm={"W": 120, "D": 120, "H": 250},
        volume_mm3=150_000,
        spec={"symmetry": "axisymmetric", "interior": {"type": "hollow", "open_top": True, "open_bottom": False}},
        printer_id="a1_mini",
        fit_to_bed=True,
    )
    assert summary["fits_native"] is False
    assert summary["applied_scale"] == 0.72
    assert summary["size_mm"]["H"] == 180.0
    assert summary["vase_mode_suggested"] is True

    res = bambu.open_in_bambu(tmp_path / "dummy.3mf", mock=True)
    assert res["mode"] == "mock"
    assert res["launched"] is False
