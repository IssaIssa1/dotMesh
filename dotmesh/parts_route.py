"""The parts route: the solid from F13's labelled drawing of the user's photo.

1. F13 draws the photo with labels (the same request as the viewer's reference picture,
   so it is drawn once and cached).
2. Its faces and the camera are read, a part program is proposed from the labels and fitted
   to the drawing (geometry/fit.py). Gate G14_parts_fit.
3. F13 draws the fitted model (roundtrip.py). Gate G15_round_trip.
4. Both pass: the solid, scaled to millimetres. Otherwise the reason, and the pipeline
   draws the views and builds the hull as before.
"""
from __future__ import annotations

import asyncio
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.segmentation import find_boundaries

from . import roundtrip
from .espresso.client import EspressoClient
from .espresso.reference_image import ReferenceImage
from .geometry import camera, fit, parts
from .geometry.solids import Solid
from .spec import ShapeSpec
from .vision import faces

MIN_TRAY_OUTLINE_IOU = 0.9   # camera + tray against F13's tray outline (tote: 0.98)
MIN_LABEL_IOU = 0.7          # fitted program against F13's labels, area-weighted (tote: 0.82, 0.82)


@dataclass
class PartsResult:
    solid: Solid | None
    volume: dict = field(default_factory=dict)
    failed: str | None = None
    bbox_mm: tuple[float, float, float] | None = None


def _fit(svg: str, spec: ShapeSpec):
    d = faces.read(svg)
    if not camera.tray_labels(d):
        return d, None, None, None, f"F13's labels name no walls or floor ({', '.join(sorted(d.labels()))})"
    tf = camera.fit_tray(d)
    recipe = fit.propose(d, tf, mirror=spec.mirror_axis if spec.symmetry == "mirror" else None)
    fitted = fit.fit(d, recipe)
    return d, tf, recipe, fitted, None


def _overlay_png(d: faces.Drawing, b: parts.Built, cam) -> bytes:
    """The model shot with F13's face outlines on top: how well the fit lines up."""
    img = np.asarray(Image.open(io.BytesIO(roundtrip.shaded_png(b, cam, d.size))).convert("RGB")).copy()
    for f in d.faces:
        img[find_boundaries(f.mask, mode="inner")] = (208, 2, 27)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


def _to_mm(m, spec: ShapeSpec) -> tuple[object, float, str]:
    """Fit units (tray top length = 1) -> mm: by the user's height when given, else by the
    planner's width along X."""
    x0, y0, z0, x1, y1, z1 = m.bounding_box()
    if spec.size_source == "user":
        k, how = spec.bbox_mm.H / (z1 - z0), f"height {spec.bbox_mm.H:g} mm (yours)"
    else:
        k, how = spec.bbox_mm.W / (x1 - x0), f"width {spec.bbox_mm.W:g} mm (the planner's estimate)"
    return m.scale((k, k, k)), k, how


async def build(esp: EspressoClient, spec: ShapeSpec, image: ReferenceImage, rd: Path, status) -> PartsResult:
    (rd / "parts").mkdir(exist_ok=True)
    status("parts", "Espresso draws your photo with its parts named")
    d0 = await esp.draw(spec.object_phrase, image=image, labels=True, run_dir=rd,
                        tag="reference picture · from your photo")
    (rd / "views" / "reference.svg").write_text(d0.svg)

    status("parts", "reading the drawing's faces and fitting parts to them")
    d, tf, recipe, fitted, why = await asyncio.to_thread(_fit, d0.svg, spec)
    if why:
        return PartsResult(None, failed=why)
    plates = [f"{p.label} ({'across' if p.plane == 'xz' else 'front to back'}"
              f"{', ' + str(len(p.holes)) + ' hole' if p.holes else ''})" for p in recipe.plates]
    sc = fitted.score
    g14 = {"pass": tf.iou_outline >= MIN_TRAY_OUTLINE_IOU and sc.weighted_iou >= MIN_LABEL_IOU,
           "tray_outline_iou": tf.iou_outline, "label_iou_weighted": round(sc.weighted_iou, 3),
           "label_iou_mean": round(sc.mean_iou, 3),
           "label_iou": {k: round(v, 3) for k, v in sc.ious.items()},
           "edge_px": round(sc.edge_model * 2, 1), "renders": fitted.evaluations}
    b = parts.build(fitted.program)
    (rd / "parts" / "program.json").write_text(fitted.program.model_dump_json(indent=1))
    (rd / "masks" / "parts_fit.png").write_bytes(await asyncio.to_thread(_overlay_png, d, b, tf.camera))
    volume = {"method": "parts from Espresso's labelled drawing", "mirror_axis": None,
              "detail": f"tray and {len(plates)} plate(s): {', '.join(plates) or 'none'}"
                        + (f"; labels not placed: {', '.join(recipe.unknown)}" if recipe.unknown else ""),
              "gates": {"G14_parts_fit": g14},
              "files": {"fit": "masks/parts_fit.png", "program": "parts/program.json"}}
    if not g14["pass"]:
        return PartsResult(None, volume, failed=f"the parts do not fit the drawing (tray outline "
                                                f"{tf.iou_outline:.2f}, labels {sc.weighted_iou:.2f})")

    status("parts", "Espresso draws the 3D model, to check it against your photo's drawing")
    rt = await roundtrip.run(esp, d, b, tf.camera, run_dir=rd)
    (rd / "views" / "roundtrip.svg").write_text(rt.svg)
    (rd / "views" / "model_shot.png").write_bytes(rt.png)
    volume["gates"]["G15_round_trip"] = rt.summary()
    volume["files"].update(round_trip="views/roundtrip.svg", model_shot="views/model_shot.png")
    if not rt.passed:
        reasons = ([f"holes lost: {', '.join(rt.lost_holes)}"] if rt.lost_holes else []) + \
                  ([f"face edges {rt.edge_px:.1f} px apart"] if rt.edge_px > roundtrip.MAX_EDGE_PX else []) + \
                  ([f"outline overlap {rt.object_iou:.2f}"] if rt.object_iou < roundtrip.MIN_OBJECT_IOU else [])
        return PartsResult(None, volume, failed="Espresso's drawing of the model differs from its drawing "
                                                f"of your photo ({'; '.join(reasons)})")

    m, k, how = _to_mm(b.solid, spec)
    x0, y0, z0, x1, y1, z1 = m.bounding_box()
    notes = [f"built from Espresso's labelled drawing: {volume['detail']}",
             f"scaled to the {how}",
             f"Espresso's drawing of the model matches its drawing of your photo: face edges "
             f"{rt.edge_px:.1f} px apart, outline overlap {rt.object_iou:.2f}"]
    (rd / "parts" / "fit.json").write_text(json.dumps({"camera": tf.camera.__dict__, "scale_mm": k,
                                                       "offsets": fitted.offsets, "shoulders": fitted.shoulders},
                                                      indent=1, default=float))
    return PartsResult(Solid(m, notes), volume, bbox_mm=(round(x1 - x0, 2), round(y1 - y0, 2), round(z1 - z0, 2)))
