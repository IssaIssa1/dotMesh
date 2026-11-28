"""The Gemini route: the same object built a second way, for comparison with the F13 route.

Gemini gets the pictures chosen for the variant (the user's photo, F13's accepted front, side
and top drawings, F13's labelled drawing of the photo) and returns the object as horizontal
cross-sections (geometry/sections.py), which are lofted into a solid and sliced like any
other. Each variant lands in runs/<id>/variants/<variant id>/ with its own mesh, slices and
variant.json, never touching the run's own files, so several variants of one run (same F13
drawings, different pictures sent) can be compared side by side.

Every variant starts from the planner's spec (plan.json, written before the drawings set W
and D), so a variant without F13 pictures gets nothing from F13.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import Manifold, Mesh

from .config import get_settings
from .geometry import export, sections, slicing
from .llm.gemini import get_llm
from .spec import ShapeSpec
from .vision import silhouette

INPUTS = ("photo", "front", "side", "top", "labelled")
LABELS = {
    "photo": "the user's photo",
    "front": "F13 front drawing",
    "side": "F13 side drawing",
    "top": "F13 top drawing",
    "labelled": "F13 labelled drawing of the photo",
}
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
STALE_S = 900  # a variant still "running" after this was cut off (the server restarted)


def ordered(inputs) -> list[str]:
    unknown = set(inputs) - set(INPUTS)
    if unknown:
        raise ValueError(f"unknown Gemini input(s) {sorted(unknown)}; choose from {list(INPUTS)}")
    return [i for i in INPUTS if i in set(inputs)]


def new_variant_id(inputs: list[str]) -> str:
    return f"{time.strftime('%H%M%S')}-{'+'.join(inputs) or 'words-only'}"


def planned_spec(rd: Path) -> tuple[ShapeSpec, str | None]:
    """The planner's spec. Runs from before plan.json only have spec.json, whose W and D were
    then taken from F13's drawings."""
    if (rd / "plan.json").exists():
        return ShapeSpec(**json.loads((rd / "plan.json").read_text())), None
    return (ShapeSpec(**json.loads((rd / "spec.json").read_text())),
            "this run predates plan.json: the size estimate given to Gemini has W and D from F13's drawings")


def pictures(rd: Path, res: dict, inputs: list[str]) -> tuple[list[tuple[str, bytes, str]], list[str], list[str]]:
    """(label, bytes, mime) for each chosen input the run has, and which were used or missing."""
    out, used, missing = [], [], []
    for i in inputs:
        pic = None
        if i == "photo" and res.get("reference_image"):
            p = rd / res["reference_image"]
            if p.exists():
                pic = (LABELS[i], p.read_bytes(), MIME.get(p.suffix.lower(), "image/jpeg"))
        elif i in ("front", "side", "top") and i in (res.get("views") or {}):
            p = rd / res["views"][i]["png"]
            if p.exists():
                pic = (LABELS[i], p.read_bytes(), "image/png")
        elif i == "labelled" and (rd / "views" / "reference.svg").exists():
            png = silhouette.render_png((rd / "views" / "reference.svg").read_text(), long_side=1024)
            label = LABELS[i] if res.get("reference_image") else "F13 isometric picture of the object"
            pic = (label, png, "image/png")
        if pic:
            out.append(pic)
            used.append(i)
        else:
            missing.append(i)
    return out, used, missing


def _manifold_from_stl(path: Path) -> Manifold | None:
    tm = trimesh.load(path, force="mesh")
    m = Manifold(Mesh(vert_properties=np.asarray(tm.vertices, np.float32),
                      tri_verts=np.asarray(tm.faces, np.uint32)))
    return m if m.status().name == "NoError" and not m.is_empty() else None


def _standing(m: Manifold) -> Manifold:
    x0, y0, z0, x1, y1, _ = m.bounding_box()
    return m.translate((-(x0 + x1) / 2, -(y0 + y1) / 2, -z0))


def agreement(f13: Manifold, m: Manifold) -> dict:
    """Volume IoU with the F13 solid, both centred on their footprints and standing on Z = 0.
    Which end is the front is a guess for both routes, so the best of four turns counts."""
    a = _standing(f13)
    turns = {"as is": m, "mirrored across": m.mirror((1, 0, 0)), "mirrored front-back": m.mirror((0, 1, 0)),
             "turned 180°": m.rotate((0, 0, 180))}
    best = ("as is", -1.0)
    for name, b in turns.items():
        b = _standing(b)
        inter = (a ^ b).volume()
        union = a.volume() + b.volume() - inter
        iou = inter / union if union > 0 else 0.0
        if iou > best[1] + 1e-9:
            best = (name, iou)
    return {"iou": round(best[1], 3), "orientation": best[0],
            "volume_ratio": round(m.volume() / a.volume(), 3) if a.volume() > 0 else None}


def _write(vd: Path, info: dict) -> None:
    (vd / "variant.json").write_text(json.dumps(info, indent=1, default=str))


async def run_variant(rd: Path, inputs, *, llm=None, variant_id: str | None = None) -> dict:
    """Build one Gemini variant of a finished run. Never raises: a failure is recorded in the
    variant's variant.json and returned."""
    inputs = ordered(inputs)
    vid = variant_id or new_variant_id(inputs)
    vd = rd / "variants" / vid
    vd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    info: dict = {"id": vid, "inputs": inputs, "status": "running", "started": round(t0, 2),
                  "message": "asking Gemini for cross-sections"}
    _write(vd, info)
    try:
        res = json.loads((rd / "result.json").read_text())
        spec, spec_note = planned_spec(rd)
        pics, used, missing = pictures(rd, res, inputs)
        info.update(used=used, missing=missing, pictures=[label for label, _, _ in pics])
        _write(vd, info)
        settings = get_settings()
        (vd / "request.json").write_text(json.dumps({
            "model": settings.gemini_slicer_model, "pictures": [
                {"label": label, "mime": mime, "bytes": len(data)} for label, data, mime in pics],
            "spec": spec.model_dump()}, indent=1))
        llm = llm or get_llm(settings)
        t = time.time()
        stack, raw = await llm.sections(spec, pics, res.get("description") or "")
        info["gemini_secs"] = round(time.time() - t, 1)
        (vd / "response.txt").write_text(raw)
        (vd / "sections.json").write_text(stack.model_dump_json(indent=1))

        info["message"] = "building the solid"
        _write(vd, info)
        solid = sections.build(stack, spec.bbox_mm.H, spec.interior)
        mesh = export.export(solid.manifold, vd)
        manifest = slicing.slice_solid(solid.manifold, spec.layer_height_mm, vd / "slices", spec.digest())
        f13 = _manifold_from_stl(rd / "mesh.stl") if (rd / "mesh.stl").exists() else None
        notes = ([spec_note] if spec_note else []) + solid.notes
        if missing:
            notes.append(f"not in this run, so not sent: {', '.join(missing)}")
        info.update(
            status="done", message="done", bbox_mm=manifest["bbox_mm"], layer_count=manifest["layer_count"],
            layer_height_mm=spec.layer_height_mm, sections=len(stack.sections),
            mesh={k: mesh[k] for k in ("watertight", "bodies", "triangles", "volume_mm3")},
            agreement=agreement(f13, solid.manifold) if f13 is not None else None,
            gemini_notes=stack.notes, notes=notes)
    except Exception as e:  # noqa: BLE001 - recorded in variant.json; the run itself is unaffected
        info.update(status="failed", message=f"{type(e).__name__}: {e}"[:400], error=type(e).__name__)
    info["seconds"] = round(time.time() - t0, 1)
    _write(vd, info)
    return info


def list_variants(rd: Path) -> list[dict]:
    out = []
    for f in sorted((rd / "variants").glob("*/variant.json")):
        try:
            v = json.loads(f.read_text())
        except ValueError:
            continue  # being written right now
        if v.get("status") == "running" and time.time() - v.get("started", 0) > STALE_S:
            v.update(status="failed", message="stopped before it finished (server restarted?)")
        out.append(v)
    return sorted(out, key=lambda v: v.get("started", 0))
