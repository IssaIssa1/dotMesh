"""Mirror and free objects: front, side and top silhouettes -> visual hull (manifold3d,
watertight). Mirror objects are symmetrised first; free objects are taken as drawn.

With orthographic views the visual hull is exactly the intersection of the three
silhouettes, each extruded along its line of sight. So the hull is three prisms and two
exact booleans: no voxel grid, no marching cubes, edges as sharp as the masks.

Frames (Z up, base at Z = 0, mm; image row 0 is the top of the picture):
  front  seen from -Y: image right = +X, image up = +Z
  side   seen from +X: image right = +Y (the back), image up = +Z
  top    seen from +Z: image right = +X, image up = +Y (the back)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from manifold3d import CrossSection, FillRule, JoinType, Manifold
from scipy import ndimage
from PIL import Image
from scipy.spatial import cKDTree

from ..spec import Interior, ShapeSpec
from ..vision.silhouette import mirror_iou
from .profile import RadiusProfile, mask_contours_mm, square_ends
from .solids import SEGMENTS, Solid, revolve

VIEWS = ("front", "side", "top")
# The image axis each view is mirrored about, per mirror plane: 1 = left-right, 0 = top-bottom.
# mirror_axis "x": plane X = 0, seen in the front (X across) and top (X across).
# mirror_axis "y": plane Y = 0, seen in the side (Y across) and top (Y up).
SYMMETRIC_VIEWS = {"x": {"front": 1, "top": 1}, "y": {"side": 1, "top": 0}}
# A horizontal axis no mirror pins down is shared by the top view and one other view, which
# may have been drawn facing the other way. These are the views to try mirrored: X is shared
# by front and top, Y by side and top. A free object has both axes free.
FLIP_OPTIONS = {"x": [("side",)], "y": [("front",)], None: [("front",), ("side",), ("front", "side")]}
MARGIN_MM = 1.0


def mirror_axis(spec: ShapeSpec) -> str | None:
    """The mirror plane of a mirror object ("x": X = 0, "y": Y = 0); None for a free one."""
    if spec.symmetry != "mirror":
        return None
    return spec.mirror_axis or ("y" if spec.appendage else "x")


def symmetric_image_axis(spec: ShapeSpec, view: str) -> int | None:
    """Image axis a mirror object's view must be symmetric about (None: no constraint)."""
    return SYMMETRIC_VIEWS.get(mirror_axis(spec), {}).get(view)


def view_mirror_iou(mask: np.ndarray, image_axis: int) -> float:
    return mirror_iou(mask if image_axis == 1 else mask.T)[0]


# ---------------------------------------------------------------------------- masks

def _crop(m: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _mirror_line(m: np.ndarray, span: float = 0.1) -> tuple[float, int]:
    """Best mirror line as n = 2 x axis column, so column c mirrors to n - c, searched within
    ±span of the width around the centre. The coarse search runs on a downsampled copy (off
    by up to half its factor), so it is refined here at full resolution."""
    iou, a = mirror_iou(m, span)
    n0 = int(round(2 * a))
    f = max(1, m.shape[1] // 256)
    cols = np.arange(m.shape[1])
    best = (iou, n0)
    for n in range(n0 - f, n0 + f + 1):
        src = n - cols
        ok = (src >= 0) & (src < m.shape[1])
        mir = np.zeros_like(m)
        mir[:, ok] = m[:, src[ok]]
        union = np.logical_or(m, mir).sum()
        i = float(np.logical_and(m, mir).sum() / union) if union else 0.0
        if i > best[0] + 1e-9:
            best = (i, n)
    return best


def _padded_about(m: np.ndarray, n: int, p: int = 2) -> np.ndarray:
    """m padded so that a plain left-right flip mirrors column c to n - c."""
    h, w = m.shape
    lo, hi = min(0, n - (w - 1)), max(w - 1, n)  # lo + hi == n
    big = np.zeros((h + 2 * p, hi - lo + 1 + 2 * p), bool)
    big[p:p + h, p - lo:p - lo + w] = m
    return big


def symmetrise(mask: np.ndarray, image_axis: int) -> tuple[np.ndarray, float]:
    """Average the mask's signed distance field with its reflection about the best mirror
    line, then threshold. The result is exactly symmetric, without the shrink of an
    intersection or the growth of a union. Returns the tight mask and the IoU before."""
    m = mask if image_axis == 1 else mask.T
    iou, n = _mirror_line(m)
    big = _padded_about(m, n)
    sdf = ndimage.distance_transform_edt(big) - ndimage.distance_transform_edt(~big)
    sym = (sdf + sdf[:, ::-1]) > 0
    if not sym.any():
        return mask, iou
    sym = _crop(sym)
    return (sym if image_axis == 1 else sym.T), iou


def body_without_appendage(mask: np.ndarray, two_sided: bool = False) -> tuple[np.ndarray, float]:
    """The view with the appendage cut off, and the body's axis column (px): the view
    intersected with its reflection about the body's own mirror line. The appendage has no
    mirror partner, so it drops out. The line is searched wide (±30 %), since the appendage
    shifts the bounding box.

    two_sided: appendages stick out both ways (a watering can's spout and handle). Each then
    overlaps the other's reflection, and the overlap survives the intersection: pieces away
    from the body (spout over the mirrored handle loop) and, where both are attached at the
    same height, a thin bar on each side, and the two pull the mirror line off the body's
    axis (the can's depth came out 3.5 % short). So the line is found on the body's thick
    core (the view eroded by 15 % of its height, which takes off spout, handle and bars),
    only what touches that line is kept, and the width is bounded by the core."""
    core, r = None, 0.0
    if two_sided:
        r = max(1.0, 0.15 * mask.shape[0])
        core = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > r
        core = core if core.any() else None
    _, n = _mirror_line(mask if core is None else core, span=0.3)
    big = _padded_about(mask, n)
    body = big & big[:, ::-1]
    if two_sided and body.any():
        lo = min(0, n - (mask.shape[1] - 1))
        axis = int(round(2 - lo + n / 2))  # the mirror line in big's columns (_padded_about, p = 2)
        lab, _ = ndimage.label(body)
        touching = np.unique(lab[:, max(0, axis - 1):axis + 2])
        body = np.isin(lab, touching[touching > 0])
        if core is not None:
            cols = np.flatnonzero(core.any(axis=0)) + (2 - lo)  # the core's columns in big
            body[:, :max(0, int(cols[0] - r))] = False
            body[:, int(cols[-1] + r) + 1:] = False
    return (_crop(body) if body.any() else mask), n / 2


def body_span(mask: np.ndarray, memo: dict | None = None, two_sided: bool = False) -> tuple[float, int]:
    """Axis column (px) and width (px) of the body, the part symmetric about its own line.
    `memo` keeps results for masks that stay alive during one build (the search is the most
    expensive step there, and the same masks are asked for again on every carve)."""
    key = (mask.__array_interface__["data"][0], mask.shape, mask.strides, two_sided)
    if memo is not None and key in memo:
        return memo[key]
    body, axis = body_without_appendage(mask, two_sided)
    out = (axis, body.shape[1])
    if memo is not None:
        memo[key] = out
    return out


def _monotone_out(d: np.ndarray, tol: float) -> bool:
    """Depth never comes back up by more than tol moving outward from the lowest point."""
    return bool(np.all(d >= np.maximum.accumulate(d) - tol))


def flatten_end(mask: np.ndarray, frac: float = 0.08, notch: bool = False) -> tuple[np.ndarray, int]:
    """Square off the bottom end of a front or side view (pass mask[::-1] for the top).

    Drawings show a round body's base as an arc, because the object is seen slightly from
    above, so the hull would rock instead of standing. Within the bottom `frac` of the
    height, a run of columns is filled down to the base row when it is one arc: a single
    dip whose two ends both rise. Legs stay separate (the gaps between them end far above
    the window), a low underbody between two wheels is left alone (two dips), and the slope
    up from a corner is not an arc (one end does not rise).

    notch=True also fills the hollow between two corners: an open top whose rim ellipse was
    dropped leaves the rim's near edge as a notch between the two rim corners.
    Returns the mask and the depth filled, in px."""
    h, w = mask.shape
    win = max(2, int(round(frac * h)))
    tol = max(1.0, 0.15 * win)
    has = mask.any(axis=0)
    lowest = np.where(has, h - 1 - mask[::-1].argmax(axis=0), -1)
    depth = np.where(has, h - 1 - lowest, h).astype(float)
    runs, n = ndimage.label(depth <= win)
    out = mask.copy()
    filled = 0
    for k in range(1, n + 1):
        cols = np.flatnonzero(runs == k)
        d = depth[cols]
        if d.max() <= tol:
            continue  # already flat
        contact, groups = ndimage.label(d <= tol)
        if groups == 1:
            i = int(d.argmin())
            arc = (min(d[0], d[-1]) >= 0.5 * d.max()
                   and _monotone_out(d[i:], tol) and _monotone_out(d[i::-1], tol))
            if not arc:
                continue
            sel = cols
        elif groups > 1 and notch:
            touch = np.flatnonzero(contact)
            sel = cols[touch[0]:touch[-1] + 1]
        else:
            continue
        for c in sel:
            out[lowest[c] + 1:, c] = True
        filled = max(filled, int(depth[sel].max()))
    return out, filled


@dataclass
class Prepared:
    masks: dict[str, np.ndarray]
    W: float
    D: float
    H: float
    notes: list[str] = field(default_factory=list)
    mirror_iou: dict[str, float] = field(default_factory=dict)
    side_derived: bool = False
    stand_in: str | None = None   # the view that could not be drawn and was stood in for
    fit: float = 1.0              # how far the three drawn views disagree on the size (1 = not at all)

    @property
    def front_derived(self) -> bool:
        return self.stand_in == "front"


def end_on_front(h: int, aspect: float, rounded: bool) -> np.ndarray:
    """A stand-in front view, h px tall and aspect x h wide, for an object whose end-on view
    could not be drawn. Rounded, it is a superellipse dome (|x|^3 + z^3 <= 1, full width at
    the base): the shoulders a mirror object's cross-section has, where the side and top
    alone would leave square edges. Not rounded (no mirror plane to justify a guess), it
    carves nothing."""
    w = max(1, int(round(h * aspect)))
    if not rounded:
        return np.ones((h, w), bool)
    x = (np.arange(w) + 0.5) / w * 2 - 1
    z = (h - np.arange(h) - 0.5) / h
    return np.abs(x)[None, :] ** 3 + z[:, None] ** 3 <= 1


def size_fit(front: np.ndarray, side: np.ndarray, top: np.ndarray) -> tuple[float, float, float]:
    """W/H, D/H from three drawn views, and how far they disagree. Each axis is seen twice
    (X: front and top, Y: side and top), so W:H from the front, D:H from the side and W:D
    from the top over-determine the two unknowns; the least-squares fit in log space spreads
    a disagreement over all three views (a cube root each) instead of stretching the top
    view by all of it, as taking W from the front and D from the side did (the mouse's top
    view was squashed 3x). The disagreement is (W:H / D:H) / W:D as drawn, 1 when they agree."""
    af, as_, at = (m.shape[1] / m.shape[0] for m in (front, side, top))
    e = np.log(af) - np.log(as_) - np.log(at)
    return float(af * np.exp(-e / 3)), float(as_ * np.exp(e / 3)), float(np.exp(e))


SIZE_SPREAD = 1.15    # the views' size disagreement spread over all three without comment (G7)
SIZE_LIMIT = 1.5      # beyond this one view is not what it claims to be
SAME_DRAWING = 0.95   # outline overlap (scaled to the same box) of the same picture drawn twice
SAME_ASPECT = 0.10


def _overlap(a: np.ndarray, b: np.ndarray, n: int = 160) -> float:
    """IoU of two outlines each scaled to an n x n box (proportions compared separately)."""
    sa = np.asarray(Image.fromarray(a).resize((n, n))) > 0
    sb = np.asarray(Image.fromarray(b).resize((n, n))) > 0
    return float((sa & sb).sum() / max(1, (sa | sb).sum()))


def check_views(masks: dict[str, np.ndarray], spec: ShapeSpec) -> dict:
    """Cross-view checks on the drawn views before the hull. The three must agree on the size
    (front W:H over side D:H equals the top's W:D; the mouse's were 3x apart), and no two
    may be the same picture (Espresso drew the stool's front again for the side: outline
    overlap 0.98 at the same proportions). When either fails, the suspect is the view
    furthest from the planner's proportions (spec.bbox_mm, the plan, not the built size).
    Leaving it out is safe even when the views were right: two identical outlines carve the
    same solid as one."""
    a = {v: m.shape[1] / m.shape[0] for v, m in masks.items() if v in VIEWS}
    b = spec.bbox_mm
    planned = {"front": b.W / b.H, "side": b.D / b.H, "top": b.W / b.D}
    out: dict = {"pass": True}
    suspects: set[str] = set()
    if all(v in a for v in VIEWS):
        ratio = (a["front"] / a["side"]) / a["top"]
        out["size_ratio"] = round(ratio, 3)
        if not 1 / SIZE_LIMIT <= ratio <= SIZE_LIMIT:
            suspects |= set(VIEWS)
    same = {}
    views = [v for v in VIEWS if v in a]
    for i, p in enumerate(views):
        for q in views[i + 1:]:
            iou = _overlap(masks[p], masks[q])
            same[f"{p}-{q}"] = round(iou, 3)
            if iou > SAME_DRAWING and abs(np.log(a[p] / a[q])) < SAME_ASPECT:
                suspects |= {p, q}
    out["overlap"] = same
    if suspects:
        out["pass"] = False
        out["suspect"] = max(sorted(suspects), key=lambda v: abs(np.log(a[v] / planned[v])))
        out["off_plan"] = {v: round(a[v] / planned[v], 2) for v in sorted(suspects)}
    return out


def prepare(masks: dict[str, np.ndarray], spec: ShapeSpec, rim_views: set[str] = frozenset()) -> Prepared:
    """Symmetrise the views the mirror plane crosses, square drawn base (and rim) arcs, and
    derive W and D: fitted to all three views when all are drawn (size_fit).

    Without a side view (an appendage cannot be drawn end-on), the side is the front view's
    body without the appendage, and D comes from the top view.

    One view that could not be drawn (Espresso drew another view, or a three-quarter one)
    is stood in for from the other two. Without a front (a long object such as a mouse seen
    end-on comes back as its side profile), D comes from the side, W from the top view's
    proportions, and the front is end_on_front. Without a side or a top, the missing one
    is left uncarved, its size taken from the other two views."""
    axis = mirror_axis(spec)
    H = spec.bbox_mm.H
    out, notes, ious = {}, [], {}
    for v in VIEWS:
        if v not in masks:
            continue
        m = masks[v].astype(bool)
        ia = SYMMETRIC_VIEWS.get(axis, {}).get(v)
        if ia is not None:
            m, ious[v] = symmetrise(m, ia)
        if v in ("front", "side"):
            m, px = flatten_end(m)
            if px:
                notes.append(f"{v} view: base arc flattened over {px * H / m.shape[0]:.1f} mm so the object stands flat")
            if v in rim_views:
                flipped, px = flatten_end(m[::-1], frac=0.12, notch=True)
                m = flipped[::-1]
                if px:
                    notes.append(f"{v} view: rim squared over {px * H / m.shape[0]:.1f} mm")
        elif spec.interior.type == "hollow":
            # the cavity comes from the spec; a hole in the plan view is the opening seen
            # from above, not a hole through the whole height
            filled = ndimage.binary_fill_holes(m)
            if filled.sum() > m.sum():
                notes.append("top view: opening filled; the cavity comes from the spec")
            m = filled
        out[v] = np.ascontiguousarray(m)
    # a mirror object's appendage cannot be drawn end-on: its side is derived from the front
    side_from_front = bool(spec.appendage) and axis is not None
    if sum(v not in out for v in VIEWS) > 1 and not (side_from_front and set(out) == {"front", "top"}):
        raise ValueError(f"the hull needs at least two drawn views; drawn: {', '.join(out) or 'none'}")
    if "front" not in out:
        D = H * out["side"].shape[1] / out["side"].shape[0]
        W = D * out["top"].shape[1] / out["top"].shape[0]
        out["front"] = end_on_front(out["side"].shape[0], W / H, rounded=axis == "x")
        notes.append("front view not drawn (Espresso drew no end-on view): W from the top view's "
                     "proportions" + (", rounded across like a mirror object's cross-section"
                                      if axis == "x" else ", the front left uncarved"))
        return Prepared(out, round(W, 2), round(D, 2), H, notes, ious, stand_in="front")
    if "top" not in out:
        if side_from_front:
            raise ValueError("an object with an appendage needs a drawn top view")
        W = H * out["front"].shape[1] / out["front"].shape[0]
        D = H * out["side"].shape[1] / out["side"].shape[0]
        w = out["front"].shape[1]
        out["top"] = np.ones((max(1, int(round(w * D / W))), w), bool)
        notes.append("top view not drawn: W from the front view, D from the side view, "
                     "the top left uncarved")
        return Prepared(out, round(W, 2), round(D, 2), H, notes, ious, stand_in="top")
    if "side" not in out and not side_from_front:
        W = H * out["front"].shape[1] / out["front"].shape[0]
        D = W * out["top"].shape[0] / out["top"].shape[1]
        h = out["front"].shape[0]
        out["side"] = np.ones((h, max(1, int(round(h * D / H)))), bool)
        notes.append("side view not drawn: D from the top view's proportions, the side left uncarved")
        return Prepared(out, round(W, 2), round(D, 2), H, notes, ious, stand_in="side")
    derived = "side" not in out
    if derived:
        W = H * out["front"].shape[1] / out["front"].shape[0]
        two = bool(spec.second_appendage)
        out["side"] = np.ascontiguousarray(body_without_appendage(out["front"], two)[0])
        # the top view's body is scaled isotropically onto the front view's (registered_top)
        D = out["top"].shape[0] * _top_scale(out["front"], out["top"], W, two_sided=two)
        notes.append("side view derived from the front view's body (an appendage cannot be drawn "
                     "end-on); depth from the top view")
        notes.append("top view placed on the front view by the body; the appendage's length "
                     "follows the front view")
        return Prepared(out, round(W, 2), round(D, 2), H, notes, ious, side_derived=True)
    w_h, d_h, fit = size_fit(out["front"], out["side"], out["top"])
    W, D = H * w_h, H * d_h
    if abs(np.log(fit)) > 0.01:
        notes.append(f"the three views disagree on the size by {abs(fit - 1):.0%}: W and D fitted to all "
                     f"three, each view stretched by {abs(np.exp(abs(np.log(fit)) / 3) - 1):.1%}")
    return Prepared(out, round(W, 2), round(D, 2), H, notes, ious, fit=fit)


# ---------------------------------------------------------------------------- solids

def _top_scale(front: np.ndarray, top: np.ndarray, W: float, memo: dict | None = None,
               two_sided: bool = False) -> float:
    """mm per top-view pixel that makes the top view's body as wide as the front view's."""
    return (body_span(front, memo, two_sided)[1] * W / front.shape[1]) / body_span(top, memo, two_sided)[1]


def _clean(cs: CrossSection) -> CrossSection:
    """Drop collinear vertices. They split one flat prism face into several coplanar ones,
    and where two prisms do that at the same height (a box grown onto two views, a densified
    outline), the booleans leave zero-area slivers: valid to manifold3d, but a slicer that
    merges vertices by position reads a broken mesh (the live mug: 118 bodies)."""
    return cs.simplify(1e-3)


def _densify(c: np.ndarray, step: float) -> np.ndarray:
    """Insert points so no segment is longer than step (a warp bends long segments)."""
    nxt = np.roll(c, -1, axis=0)
    k = np.maximum(1, np.ceil(np.linalg.norm(nxt - c, axis=1) / step).astype(int))
    t = np.concatenate([np.arange(n) / n for n in k])
    i = np.repeat(np.arange(len(c)), k)
    return c[i] + (nxt[i] - c[i]) * t[:, None]


def registered_top(front: np.ndarray, top: np.ndarray, W: float, D: float,
                   memo: dict | None = None, two_sided: bool = False) -> CrossSection:
    """The top view placed on the front view piecewise along X. The body is scaled
    isotropically so it is as wide as the front view's body and sits on it; beyond each body
    edge, the appendage is stretched to the front view's extent on that side, because the
    front view shows the appendage in full while the top view mostly gives its thickness.
    Stretching both views to one overall width instead misplaces the body whenever the two
    drawings give the appendage different lengths: the hull then cuts a flat face into the
    body, or, scaled on the body alone, cuts through the handle loop."""
    s = _top_scale(front, top, W, memo, two_sided)
    tw = top.shape[1] * s
    (fa, fbw), (ta, _) = body_span(front, memo, two_sided), body_span(top, memo, two_sided)
    fx = (fa + 0.5) * W / front.shape[1] - W / 2    # body axis, front frame (mm)
    tx = (ta + 0.5) * s - tw / 2                    # body axis, centred top frame (mm)
    half = fbw * W / front.shape[1] / 2
    b0, b1 = fx - half, fx + half                   # body edges
    t0, t1 = -tw / 2 - tx + fx, tw / 2 - tx + fx    # top extent once its body is registered
    f0, f1 = -W / 2, W / 2                          # front extent
    tol = 0.02 * W

    def warp_x(x: np.ndarray) -> np.ndarray:
        out = x.copy()
        if t1 - b1 > tol and f1 - b1 > tol:         # appendage beyond the body on +X in both
            r = x > b1
            out[r] = b1 + (x[r] - b1) * (f1 - b1) / (t1 - b1)
        if b0 - t0 > tol and b0 - f0 > tol:
            l = x < b0
            out[l] = b0 + (x[l] - b0) * (f0 - b0) / (t0 - b0)
        return out

    contours = []
    for c in mask_contours_mm(top, tw, D, simplify_mm=max(0.05, 0.5 * s)):
        c = _densify(c, max(0.5, 2 * s))
        contours.append(np.column_stack([warp_x(c[:, 0] - tx + fx), c[:, 1]]))
    return _clean(CrossSection(contours, FillRule.EvenOdd))


def section(mask: np.ndarray, view: str, W: float, D: float, H: float,
            size: tuple[float, float] | None = None) -> CrossSection:
    """A view's mask as a 2D region in mm, in that view's own frame (see module doc).
    Front and side run from Z = 0 to H; everything is centred across."""
    width, height = size or {"front": (W, H), "side": (D, H), "top": (W, D)}[view]
    px = width / mask.shape[1]
    contours = mask_contours_mm(mask, width, height, simplify_mm=max(0.05, 0.5 * px))
    if view != "top":
        contours = [c + np.array([0.0, height / 2]) for c in contours]
    return _clean(CrossSection(contours, FillRule.EvenOdd))


def prism(cs: CrossSection, view: str, W: float, D: float, H: float,
          z_range: tuple[float, float] | None = None) -> Manifold:
    """Extrude a view's region along its line of sight, a little past the bounding box."""
    m = MARGIN_MM
    if view == "top":
        z0, z1 = z_range or (-m, H + m)
        return Manifold.extrude(cs, z1 - z0).translate((0, 0, z0))
    L = (D if view == "front" else W) + 2 * m
    p = Manifold.extrude(cs, L)                  # (u, v, t), t from 0 to L
    if view == "front":                          # -> (X = u, Y = t - L/2, Z = v)
        return p.rotate((90, 0, 0)).translate((0, L / 2, 0))
    return p.rotate((90, 0, 90)).translate((-L / 2, 0, 0))  # side -> (X = t - L/2, Y = u, Z = v)


def intersect(sections: dict[str, CrossSection], W: float, D: float, H: float, **kw) -> Manifold:
    a, b, c = (prism(sections[v], v, W, D, H, **(kw if v == "top" else {})) for v in VIEWS)
    return a ^ b ^ c


def project(m: Manifold, view: str) -> CrossSection:
    """Outline of a solid seen from a view, in that view's frame."""
    if view == "front":
        m = m.rotate((-90, 0, 0))                    # (x, y, z) -> (x, z, -y)
    elif view == "side":
        m = m.rotate((0, 0, -90)).rotate((-90, 0, 0))  # (x, y, z) -> (y, z, x)
    return CrossSection(m.project().to_polygons(), FillRule.Positive)


def reprojection_iou(m: Manifold, view: str, cs: CrossSection) -> float:
    """IoU of the solid's outline with the view it was carved from. Below 1 means the
    other views carved away part of this one: the drawings disagree."""
    p = project(m, view)
    union = (p + cs).area()
    return float((p ^ cs).area() / union) if union > 0 else 0.0


def _open_cavity(cav: Manifold, H: float, interior: Interior) -> tuple[Manifold, str | None]:
    """When the cavity comes apart (a narrow neck, odd shapes): with an open end, keep the
    pieces that reach it and leave sealed ones solid, since a sealed void is a second shell
    inside the part; with no open end, keep the largest."""
    parts = cav.decompose()
    if len(parts) <= 1:
        return cav, None
    def is_open(p):
        _, _, z0, _, _, z1 = p.bounding_box()
        return (interior.open_top and z1 >= H) or (interior.open_bottom and z0 <= 0)
    keep = [p for p in parts if is_open(p)]
    if keep:
        return Manifold.compose(keep), (f"cavity came apart in {len(parts)} pieces; kept the "
                                        f"{len(keep)} open to the outside, the rest stays solid")
    return max(parts, key=lambda p: p.volume()), "cavity pinched apart; kept the largest part"


def _largest(m: Manifold) -> tuple[Manifold, int]:
    """The largest piece of m, and how many others were dropped."""
    parts = m.decompose()
    if len(parts) <= 1:
        return m, 0
    return max(parts, key=lambda p: p.volume()), len(parts) - 1


def _main_bodies(m: Manifold, min_share: float = 0.02) -> tuple[Manifold, int]:
    """Drop fragments where the views disagree (each under min_share of the volume)."""
    parts = m.decompose()
    if len(parts) <= 1:
        return m, 0
    total = sum(p.volume() for p in parts)
    keep = [p for p in parts if p.volume() >= min_share * total]
    return Manifold.compose(keep), len(parts) - len(keep)


def _cavity_section(cs: CrossSection, view: str, H: float, wall: float) -> CrossSection:
    """The view's region offset inward by the wall, grown past both ends first (as an open
    end in solids._hollow_2d), so the cavity runs out through them; floor and lid are cut
    afterwards as exact planes. Cavity parts narrower than two walls are dropped (a handle
    stays solid)."""
    if view != "top":
        x0, _, x1, _ = cs.bounds()
        eps = max(0.01 * H, 0.2)
        grown = cs
        for z_band, z_box in ((H - eps, (H - eps, H + 3 * wall)), (0.0, (-3 * wall, eps))):
            band = cs ^ CrossSection.square((x1 - x0 + 2, eps)).translate((x0 - 1, z_band))
            if band.is_empty():
                continue
            bx0, _, bx1, _ = band.bounds()
            grown = grown + CrossSection.square((bx1 - bx0, z_box[1] - z_box[0])).translate((bx0, z_box[0]))
        cs = grown
    inner = cs.offset(-wall, JoinType.Miter)
    return _clean(inner.offset(-wall, JoinType.Miter).offset(wall, JoinType.Miter))


def _main_hull(hull: Manifold) -> tuple[Manifold, list[str]]:
    hull, dropped = _main_bodies(hull)
    if hull.is_empty():
        raise RuntimeError("the three views do not overlap: the visual hull is empty")
    return hull, ([f"dropped {dropped} small fragment(s) where the views disagree"] if dropped else [])


def _hollowed(hull: Manifold, secs: dict[str, CrossSection], spec: ShapeSpec,
              W: float, D: float, H: float) -> tuple[Manifold, list[str]]:
    """The hull with the spec's cavity taken out, and notes on what was done."""
    notes: list[str] = []
    wall = float(spec.interior.wall_mm or 0)
    if spec.interior.type != "hollow" or wall <= 0:
        return hull, notes
    cav_secs = {v: _cavity_section(secs[v], v, H, wall) for v in VIEWS}
    cavity = Manifold()
    if not any(cs.is_empty() for cs in cav_secs.values()):
        # Floor and lid as exact planes: offset from two views each, they would be two
        # nearly coplanar pixel-traced surfaces whose intersection leaves slivers.
        z0 = -3 * wall if spec.interior.open_bottom else wall
        z1 = H + 3 * wall if spec.interior.open_top else H - wall
        cavity, note = _open_cavity(intersect(cav_secs, W, D, H, z_range=(z0, z1)), H, spec.interior)
        if note:
            notes.append(note)
    if cavity.is_empty():
        notes.append(f"hollow skipped: walls of {wall} mm leave no cavity")
        return hull, notes
    _, _, z0, _, _, z1 = cavity.bounding_box()
    if (spec.interior.open_top and z1 < H) or (spec.interior.open_bottom and z0 > 0):
        notes.append("the cavity does not reach the open end: the views leave it sealed")
    return hull - cavity, notes


def _touches_itself(m: Manifold, tol: float = 1e-4) -> bool:
    """Whether two distinct vertices sit within tol mm: the solid touches itself there.
    manifold3d keeps such vertices apart by topology; a slicer welds them by position and
    gets an open mesh."""
    v = np.asarray(m.to_mesh().vert_properties)[:, :3]
    return bool(cKDTree(v).query_pairs(tol))
def round_body(top: np.ndarray) -> bool:
    """The top view's body (appendage cut off) is a circle: square bounding box, filled like
    a disc. Then the body is a solid of revolution (a mug), and a hull of two views would
    leave it square where it tapers below the rim."""
    body, _ = body_without_appendage(top)
    h, w = body.shape
    fill = body.sum() / float(h * w)
    return 0.87 <= w / h <= 1.15 and abs(fill - np.pi / 4) <= 0.06


def _front_body(front: np.ndarray) -> tuple[np.ndarray, float]:
    """The front view's body in the mask's own pixel frame (appendage removed) and its axis
    column. Same construction as body_without_appendage, without the crop."""
    h, w = front.shape
    _, n = _mirror_line(front, span=0.3)
    p = 2
    big = _padded_about(front, n, p)
    lo = min(0, n - (w - 1))
    body = (big & big[:, ::-1])[p:p + h, p - lo:p - lo + w]
    return body, n / 2


def appendage_side(mask: np.ndarray) -> int:
    """+1 when the appendage sticks out to the image's right of the body, -1 to the left, 0
    when no appendage shows."""
    body, axis = _front_body(mask)
    app = ndimage.binary_opening(mask & ~body, iterations=2)
    c = int(axis)
    right, left = int(app[:, c + 1:].sum()), int(app[:, :c].sum())
    if max(right, left) < 0.01 * mask.sum():
        return 0
    return 1 if right > left else -1


def revolved_body_with_appendage(hull: Manifold, front_raw: np.ndarray, front: np.ndarray,
                                 top: np.ndarray, W: float, H: float, interior: Interior,
                                 rim: bool = False) -> tuple[Manifold, list[str]] | None:
    """A round body revolved from the front view's body profile, plus the appendage taken
    from the hull. The appendage is the hull where the front view shows the appendage,
    grown a little into the body so the two overlap, and only as deep as the top view shows
    it, so the hull's square flanks beside the body do not come with it.

    The profile comes from the drawing as traced (front_raw), not from the mask whose base
    arc was filled: filling makes a foot as wide as the arc, a ledge once revolved. The base
    (and an open rim) are squared on the profile instead, as for a revolved object.
    None when no appendage shows."""
    h, w = front.shape
    px = W / w
    body_raw, _ = _front_body(front_raw)
    if body_raw.any(axis=1).sum() < 0.8 * h:
        return None
    has = body_raw.any(axis=1)
    left = body_raw.argmax(axis=1)
    right = w - 1 - body_raw[:, ::-1].argmax(axis=1)
    half = np.where(has, (right - left + 1) / 2.0, 0.0)
    half = ndimage.median_filter(half, size=5, mode="nearest")
    z = (h - np.arange(h) - 0.5) * (H / h)
    order = np.argsort(z)
    zs = np.linspace(0, H, max(200, h // 2))
    prof = RadiusProfile(zs, np.interp(zs, z[order], half[order] * px), 1.0, 0.0)
    prof, _ = square_ends(prof, bottom_frac=0.08, top_frac=0.04 if rim else 0.0)

    body, axis = _front_body(front)
    fx = (axis + 0.5) * px - W / 2
    appendage = front & ~body
    appendage[:, :int(axis) + 1] = False  # the appendage is on +X (the hull mirrors the front view to put it there)
    appendage = ndimage.binary_opening(appendage, iterations=2)  # drop the body's edge fringe
    if appendage.sum() < 0.01 * front.sum():
        return None

    # the appendage's depth (Y) from the top view, in the frame registered_top uses
    tbody, taxis = _front_body(top)
    tapp = top & ~tbody
    tapp[:, :int(taxis) + 1] = False
    tapp = ndimage.binary_opening(tapp, iterations=2)
    rows = np.flatnonzero(tapp.any(axis=1))
    if not len(rows):
        return None
    s = _top_scale(front, top, W)
    D = top.shape[0] * s
    # padded by a pixel: the hull's own appendage faces come from these rows, and a box face
    # coplanar with them leaves slivers after the intersection
    pad = s + 0.2
    y1 = (top.shape[0] - rows[0]) * s - D / 2 + pad
    y0 = (top.shape[0] - rows[-1] - 1) * s - D / 2 - pad
    zone = Manifold.cube((4 * W, y1 - y0, H + 4)).translate((-2 * W, y0, -2))

    k_mm = max(1.5, 0.02 * W)
    grown = ndimage.binary_dilation(appendage, iterations=max(1, int(round(k_mm / px))))
    part = hull ^ prism(section(grown, "front", W, W, H), "front", W, 4 * W, H) ^ zone
    if part.is_empty():
        return None

    # Turned by an odd fraction of a facet, so neither a meridian (an edge on Y = 0) nor a
    # facet (a face square to X, a hair off the hull's own face at the body's edge) lines up
    # with the appendage: near-coincident faces leave zero-area slivers after the union.
    turn = 0.37 * 360.0 / SEGMENTS

    def place(m: Manifold) -> Manifold:
        return m.rotate((0, 0, turn)).translate((fx, 0, 0))

    shell = revolve(prof.z, prof.r, interior)
    solid = place(shell.manifold)
    wall = float(interior.wall_mm or 0) if interior.type == "hollow" else 0.0
    if wall > 0:
        # Keep the appendage out of the cavity: trim it to the outer part of the wall, which
        # it still overlaps. (Cutting the cavity out of the union instead, as outer - shell,
        # leaves skins: the two revolves are simplified separately and differ by a hair.)
        inset = np.maximum(prof.r - 0.5 * min(k_mm, wall), 0.0)
        part = part - place(revolve(prof.z, inset, Interior()).manifold)
    solid = solid + part
    solid, dropped = _largest(solid)
    notes = ["round body revolved from the front view's body profile; the appendage is taken "
             f"from the visual hull, {y1 - y0 - 2 * pad:.1f} mm deep as the top view shows it"] + shell.notes
    if dropped:
        notes.append(f"dropped {dropped} piece(s) of the appendage that did not touch the body")
    return solid, notes


@dataclass
class Hull:
    solid: Solid
    axis: str | None             # mirror plane; None for a free object
    W: float
    D: float
    masks: dict[str, np.ndarray]
    gates: dict
    flipped: list[str] = field(default_factory=list)  # views mirrored to agree with the top view
    mirror_iou: dict[str, float] = field(default_factory=dict)  # before symmetrising


def build(masks: dict[str, np.ndarray], spec: ShapeSpec, rim_views: set[str] = frozenset()) -> Hull:
    axis = mirror_axis(spec)
    prep = prepare(masks, spec, rim_views)
    W, D, H = prep.W, prep.D, prep.H
    notes = list(prep.notes)
    src = {"front": ("the top view", "the side view"), "side": ("the front view", "the top view"),
           "top": ("the front view", "the side view")}.get(prep.stand_in)
    if prep.side_derived:
        src = ("the front view", "the top view")
    notes.append(f"W {W} mm and D {D} mm from " + (f"{src[0]} and {src[1]}" if src else "all three views")
                 + f", H {H} mm from the spec")
    drawn = [v for v in VIEWS if v != prep.stand_in]
    memo: dict = {}  # body spans of the masks below, which stay alive for the whole build

    # Two views share each axis (front and side: Z; front and top: X; side and top: Y), and
    # where their outlines have vertices at exactly the same coordinate (identical drawings,
    # a shared pixel grid, the side derived from the front, the top registered on it) the
    # prisms' creases meet and the solid pinches: valid to manifold3d, but a slicer merging
    # vertices by position sees an open mesh in several pieces. Shifting the side up and the
    # top across by a fraction of a pixel, below what the drawings resolve, keeps every pair
    # apart. A rarer three-way coincidence can survive one shift, so the solid is checked
    # and, if it still touches itself, rebuilt with another. It is moved back onto Z = 0.
    px = min(H / prep.masks["front"].shape[0], W / prep.masks["front"].shape[1],
             D / prep.masks["side"].shape[1], W / prep.masks["top"].shape[1])
    nudges = [f * px for f in (0.13, 0.29, 0.41)]

    def carve(ms, nudge):
        secs = {v: section(ms[v], v, W, D, H) for v in VIEWS}
        if prep.side_derived:
            secs["top"] = registered_top(ms["front"], ms["top"], W, D, memo, two_sided=bool(spec.second_appendage))
        secs["side"] = secs["side"].translate((0, nudge))
        secs["top"] = secs["top"].translate((nudge, nudge))
        return secs, intersect(secs, W, D, H)

    # A horizontal axis no mirror pins down is shared by the top view and one other; that
    # one may be drawn facing the other way (a handle on the left). Mismatched views carve
    # each other away, yet each silhouette can still reproject fully (G9 stays at 1), so the
    # orientation that keeps clearly more volume wins; ties keep the drawings as they are.
    # An appendage is a few percent of the volume, too little for that test: with one, which
    # side of the body it is on is read directly in the front and in the top view.
    carved = carve(prep.masks, nudges[0])
    drawn_volume, flipped = carved[1].volume(), []
    sf = st = 0
    if prep.side_derived:
        sf, st = appendage_side(prep.masks["front"]), appendage_side(prep.masks["top"])
    if sf and st:
        if sf != st:
            alt = dict(prep.masks, front=prep.masks["front"][:, ::-1])
            carved, flipped, prep.masks = carve(alt, nudges[0]), ["front"], alt
            notes.append("front view mirrored: its appendage was on the other side from the top view's")
    else:
        for views in FLIP_OPTIONS[axis]:
            if not set(views) <= set(drawn):
                continue  # the stand-in front is symmetric
            alt = dict(prep.masks, **{v: prep.masks[v][:, ::-1] for v in views})
            alt_carved = carve(alt, nudges[0])
            if alt_carved[1].volume() > max(1.03 * drawn_volume, carved[1].volume()):
                carved, flipped, best_masks = alt_carved, list(views), alt
        if flipped:
            prep.masks = best_masks
            notes.append(f"{' and '.join(flipped)} view{'s' if len(flipped) > 1 else ''} mirrored to agree "
                         f"with the top view (hull volume {drawn_volume / carved[1].volume():.0%} of the mirrored "
                         f"one as drawn)")

    for attempt, nudge in enumerate(nudges):
        secs, hull = carved if attempt == 0 else carve(prep.masks, nudge)
        ious = {v: reprojection_iou(hull, v, secs[v]) for v in drawn}  # only for the solid kept
        hull, solid_notes = _main_hull(hull)
        # a round body with an appendage (a mug) is revolved from the front view's body profile;
        # a hull of two views would leave it square where it tapers below the rim
        revolved = None
        if prep.side_derived and round_body(prep.masks["top"]):
            raw = masks["front"].astype(bool)
            revolved = revolved_body_with_appendage(
                hull, raw[:, ::-1] if "front" in flipped else raw, prep.masks["front"], prep.masks["top"],
                W, H, spec.interior, rim="front" in rim_views)
        if revolved is not None:
            solid, more = revolved
            solid_notes += more
        else:
            solid, hollow_notes = _hollowed(hull, secs, spec, W, D, H)
            solid_notes += hollow_notes
        if not _touches_itself(solid):
            break
    else:
        solid_notes.append("the mesh touches itself along an edge; a slicer may need to repair it")
    notes += solid_notes

    gates = {
        # G9: how much of each drawing survives the other two
        "G9_reprojection": {"pass": min(ious[v] for v in drawn) >= 0.90,
                            **{v: round(ious[v], 3) for v in drawn}},
    }
    if not (prep.side_derived or prep.stand_in):
        # G7: the three drawn views agree on the size (W and D are fitted to all three)
        a = {v: prep.masks[v].shape[1] / prep.masks[v].shape[0] for v in VIEWS}
        gates["G7_cross_view"] = {"pass": 1 / 1.15 <= prep.fit <= 1.15, "top_aspect": round(a["top"], 3),
                                  "front_side_aspect": round(a["front"] / a["side"], 3)}
    solid = solid.translate((0, 0, -solid.bounding_box()[2]))  # back onto Z = 0 (see nudge)
    x0, y0, _, x1, y1, _ = solid.bounding_box()  # the solid's own size, after carving
    return Hull(Solid(solid, notes), axis, round(x1 - x0, 2), round(y1 - y0, 2), prep.masks, gates, flipped,
                {v: round(i, 3) for v, i in prep.mirror_iou.items()})
