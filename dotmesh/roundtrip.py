"""The F13 round trip: does F13 draw the model the way it drew the user's photo?

The fitted model is rendered from the camera of F13's first drawing, plainly shaded like
a product shot, and sent back to F13 as the reference image, with labels but no words. F13's second drawing is read into faces like the first, aligned to it by the
object's bounding box (F13 frames each drawing itself), and compared.

The comparison is geometric. F13 names and groups faces afresh on every call (the tote's
"partition" came back as "divider", then as "compartment wall"), so labels are only
matched for the report. What decides: the object's outline, where the face boundaries
run, and whether every hole of the first drawing is still a face of its own.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize

from .espresso.client import EspressoClient
from .espresso.reference_image import load as load_image
from .geometry import render
from .geometry.camera import Camera
from .geometry.fit import hole_faces
from .geometry.parts import Built
from .vision import faces as faces_mod

LIGHT = np.array([0.35, -0.55, 0.75])
# thresholds, first guesses until real runs tune them
MIN_OBJECT_IOU = 0.80
MAX_EDGE_PX = 7.0        # mean px between face boundaries after edge alignment (good 3.3-4.8, a filled block 10.4)
EDGE_CAP_PX = 30.0
HOLE_RING_PX = 12       # past the white gap F13 leaves between faces


def shaded_png(b: Built, cam: Camera, size: tuple[int, int]) -> bytes:
    """The model as a light grey object on white, lit from the front left, with each
    surface's outline a little darker (F13 draws faces; seams help it find them), and
    farther surfaces darker, so what is seen through an opening reads as a gap. Without
    that, the far wall behind the tote's handle hole had the handle's grey and F13 drew
    the handle without its hole."""
    n = np.cross(b.triangles[:, 1] - b.triangles[:, 0], b.triangles[:, 2] - b.triangles[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = LIGHT / np.linalg.norm(LIGHT)
    tone = 150 + 90 * np.abs(n @ light)
    idx, depth = render.zbuffer(b.triangles, np.arange(len(b.triangles), dtype=np.int32), cam, size,
                                with_depth=True)
    img = np.full(idx.shape, 255.0)
    hit = idx >= 0
    near, far = np.percentile(depth[hit], 1), np.percentile(depth[hit], 99)
    fade = 1 - 0.45 * np.clip((depth[hit] - near) / max(far - near, 1e-9), 0, 1)
    img[hit] = tone[idx[hit]] * fade
    _, srf = render.maps(b, cam, size)
    img[render.edges(srf) & hit] *= 0.75
    img[srf >= render.OPENING_ID] *= 0.55  # seen through a hole: in shadow, as in a photo
    buf = io.BytesIO()
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).convert("RGB").save(buf, "PNG")
    return buf.getvalue()


def _bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _alignment(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray]:
    """Scale and offset mapping dst's pixels to src's (for ndimage.affine_transform): same
    bounding box centre, scale from the bounding boxes' mean size."""
    sx0, sy0, sx1, sy1 = _bbox(src)
    dx0, dy0, dx1, dy1 = _bbox(dst)
    s = ((dx1 - dx0) / (sx1 - sx0) + (dy1 - dy0) / (sy1 - sy0)) / 2
    sc = np.array([(sy0 + sy1) / 2, (sx0 + sx1) / 2])
    dc = np.array([(dy0 + dy1) / 2, (dx0 + dx1) / 2])
    return s, sc - dc / s  # output pixel p reads input at p / s + offset


def _edge_alignment(ids_src: np.ndarray, ids_dst: np.ndarray, s: float, offset: np.ndarray):
    """Refine the box alignment so the second drawing's face edges lie on the first's: a
    scale per axis and a shift (F13 frames and slightly squashes each drawing its own way,
    which a single box scale leaves as a few pixels of offset everywhere). Returns the
    (matrix, offset) for ndimage.affine_transform, dst pixel -> src pixel."""
    pts = np.argwhere(render.edges(ids_src)).astype(float)
    pts = pts[:: max(1, len(pts) // 3000)]
    dist = render.edge_distance(render.edges(ids_dst))
    h, w = dist.shape

    def to_dst(x):  # src (row, col) -> dst: p = A q + t
        ay, ax, ty, tx = x
        return pts * np.array([ay, ax]) + np.array([ty, tx])

    def cost(x):
        if not 0.87 < x[0] / x[1] < 1.15:
            return EDGE_CAP_PX * 2
        p = np.rint(to_dst(x)).astype(int)
        ok = (p[:, 0] >= 0) & (p[:, 0] < h) & (p[:, 1] >= 0) & (p[:, 1] < w)
        d = np.full(len(p), EDGE_CAP_PX)
        d[ok] = np.minimum(dist[p[ok, 0], p[ok, 1]], EDGE_CAP_PX)
        return float(d.mean())

    x0 = np.array([s, s, *(-offset * s)])
    best = minimize(cost, x0, method="Nelder-Mead",
                    options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 600,
                             "initial_simplex": [x0, x0 * [1.03, 1, 1, 1], x0 * [1, 1.03, 1, 1],
                                                 x0 + [0, 0, 8, 0], x0 + [0, 0, 0, 8]]})
    ay, ax, ty, tx = best.x
    return np.diag([1 / ay, 1 / ax]), np.array([-ty / ay, -tx / ax])


def _ids(d: faces_mod.Drawing) -> np.ndarray:
    out = np.full(d.size[::-1], -1, np.int32)
    for f in d.faces:
        out[f.mask] = f.id
    return out


@dataclass
class RoundTrip:
    passed: bool
    object_iou: float
    edge_px: float                    # mean distance between the drawings' face boundaries
    lost_holes: list[str]             # holes of the first drawing the second filled in
    matches: dict[str, str]           # first drawing's label -> the second's label there (report only)
    second: faces_mod.Drawing | None = field(default=None, repr=False)
    svg: str = field(default="", repr=False)
    png: bytes = field(default=b"", repr=False)

    def summary(self) -> dict:
        return {"pass": self.passed, "object_iou": round(self.object_iou, 3), "edge_px": round(self.edge_px, 1),
                "lost_holes": self.lost_holes, "matches": self.matches}


def compare(first: faces_mod.Drawing, second: faces_mod.Drawing) -> RoundTrip:
    a_obj, b_obj = first.object_mask(), second.object_mask()
    s, offset = _alignment(b_obj, a_obj)
    matrix, offset = _edge_alignment(_ids(second), _ids(first), s, offset)

    def warp(m: np.ndarray) -> np.ndarray:  # second's frame -> first's
        return ndimage.affine_transform(m, matrix, offset=offset, output_shape=a_obj.shape,
                                        order=0, cval=-1 if m.dtype.kind == "i" else 0)

    b_warp = warp(b_obj.astype(np.uint8)) > 0
    obj_iou = float((a_obj & b_warp).sum() / max(1, (a_obj | b_warp).sum()))

    ids_a, ids_b = _ids(first), warp(_ids(second))
    ea, eb = render.edges(ids_a), render.edges(ids_b)
    edge_px = (render.chamfer(ea, render.edge_distance(eb), EDGE_CAP_PX)
               + render.chamfer(eb, render.edge_distance(ea), EDGE_CAP_PX)) / 2

    lost = []
    for f, _ in hole_faces(first):
        ring = ndimage.binary_dilation(f.mask, iterations=HOLE_RING_PX) & ~f.mask & a_obj
        inside, around = ids_b[f.mask], ids_b[ring]
        if not inside.size or not around.size:
            continue
        ring_face = np.bincount(around - around.min()).argmax() + around.min()
        # lost: nothing around it any more (the part with the hole is gone), or the face
        # around it runs straight across it
        if ring_face == -1 or (inside == ring_face).mean() > 0.6:
            lost.append(f.label)

    matches = {}
    for lab in sorted(first.labels()):
        votes = ids_b[first.label_mask(lab)]
        votes = votes[votes >= 0]
        if votes.size:
            fid = np.bincount(votes).argmax()
            matches[lab] = next((g.label for g in second.faces if g.id == fid), "?")

    passed = obj_iou >= MIN_OBJECT_IOU and edge_px <= MAX_EDGE_PX and not lost
    return RoundTrip(passed, obj_iou, edge_px, lost, matches, second)


async def run(esp: EspressoClient, first: faces_mod.Drawing, b: Built, cam: Camera,
              run_dir=None) -> RoundTrip:
    """The model shot goes to F13 without words. With the object's description ("...with a
    tall central cutout carry handle") F13 drew a handle with a hole onto a plain block
    that had neither, so the check would pass parts the model is missing."""
    png = shaded_png(b, cam, first.size)
    d = await esp.draw("", image=load_image(png), labels=True, run_dir=run_dir,
                       tag="round trip · F13's drawing of the model")
    rt = compare(first, faces_mod.read(d.svg))
    rt.svg, rt.png = d.svg, png
    return rt
