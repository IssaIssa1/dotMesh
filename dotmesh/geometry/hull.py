"""Mirror objects: front, side and top silhouettes -> visual hull (manifold3d, watertight).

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

from ..spec import Interior, ShapeSpec
from ..vision.silhouette import mirror_iou
from .profile import RadiusProfile, mask_contours_mm, square_ends
from .solids import SEGMENTS, Solid, revolve

VIEWS = ("front", "side", "top")
# The image axis each view is mirrored about, per mirror plane: 1 = left-right, 0 = top-bottom.
# mirror_axis "x": plane X = 0, seen in the front (X across) and top (X across).
# mirror_axis "y": plane Y = 0, seen in the side (Y across) and top (Y up).
SYMMETRIC_VIEWS = {"x": {"front": 1, "top": 1}, "y": {"side": 1, "top": 0}}
# The horizontal axis the mirror leaves free is shared by the top view and one other view;
# that view may have been drawn facing the other way.
FREE_AXIS_VIEW = {"x": "side", "y": "front"}
MARGIN_MM = 1.0


def mirror_axis(spec: ShapeSpec) -> str:
    return spec.mirror_axis or ("y" if spec.appendage else "x")


def symmetric_image_axis(spec: ShapeSpec, view: str) -> int | None:
    """Image axis a mirror object's view must be symmetric about (None: no constraint)."""
    if spec.symmetry != "mirror":
        return None
    return SYMMETRIC_VIEWS[mirror_axis(spec)].get(view)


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


def body_without_appendage(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """The view with the appendage cut off, and the body's axis column (px): the view
    intersected with its reflection about the body's own mirror line. The appendage has no
    mirror partner, so it drops out. The line is searched wide (±30 %), since the appendage
    shifts the bounding box."""
    _, n = _mirror_line(mask, span=0.3)
    big = _padded_about(mask, n)
    body = big & big[:, ::-1]
    return (_crop(body) if body.any() else mask), n / 2


def body_span(mask: np.ndarray) -> tuple[float, int]:
    """Axis column (px) and width (px) of the body, the part symmetric about its own line."""
    body, axis = body_without_appendage(mask)
    return axis, body.shape[1]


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


def prepare(masks: dict[str, np.ndarray], spec: ShapeSpec, rim_views: set[str] = frozenset()) -> Prepared:
    """Symmetrise the views the mirror plane crosses, square drawn base (and rim) arcs, and
    derive W and D: the front view fixes W:H, the side view D:H at the same H.

    Without a side view (an appendage cannot be drawn end-on), the side is the front view's
    body without the appendage, and D comes from the top view."""
    axis = mirror_axis(spec)
    H = spec.bbox_mm.H
    out, notes, ious = {}, [], {}
    for v in VIEWS:
        if v not in masks:
            continue
        m = masks[v].astype(bool)
        ia = SYMMETRIC_VIEWS[axis].get(v)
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
    W = H * out["front"].shape[1] / out["front"].shape[0]
    derived = "side" not in out
    if derived:
        out["side"] = np.ascontiguousarray(body_without_appendage(out["front"])[0])
        # the top view's body is scaled isotropically onto the front view's (registered_top)
        D = out["top"].shape[0] * _top_scale(out["front"], out["top"], W)
        notes.append("side view derived from the front view's body (an appendage cannot be drawn "
                     "end-on); depth from the top view")
        notes.append("top view placed on the front view by the body; the appendage's length "
                     "follows the front view")
    else:
        D = H * out["side"].shape[1] / out["side"].shape[0]
    return Prepared(out, round(W, 2), round(D, 2), H, notes, ious, derived)


# ---------------------------------------------------------------------------- solids

def _top_scale(front: np.ndarray, top: np.ndarray, W: float) -> float:
    """mm per top-view pixel that makes the top view's body as wide as the front view's."""
    return (body_span(front)[1] * W / front.shape[1]) / body_span(top)[1]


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


def registered_top(front: np.ndarray, top: np.ndarray, W: float, D: float) -> CrossSection:
    """The top view placed on the front view piecewise along X. The body is scaled
    isotropically so it is as wide as the front view's body and sits on it; beyond each body
    edge, the appendage is stretched to the front view's extent on that side, because the
    front view shows the appendage in full while the top view mostly gives its thickness.
    Stretching both views to one overall width instead misplaces the body whenever the two
    drawings give the appendage different lengths: the hull then cuts a flat face into the
    body, or, scaled on the body alone, cuts through the handle loop."""
    s = _top_scale(front, top, W)
    tw = top.shape[1] * s
    (fa, fbw), (ta, _) = body_span(front), body_span(top)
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


def _largest(m: Manifold) -> tuple[Manifold, int]:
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
    axis: str
    W: float
    D: float
    masks: dict[str, np.ndarray]
    gates: dict
    flipped: str | None = None   # view mirrored to agree with the top view
    mirror_iou: dict[str, float] = field(default_factory=dict)  # before symmetrising


def build(masks: dict[str, np.ndarray], spec: ShapeSpec, rim_views: set[str] = frozenset()) -> Hull:
    axis = mirror_axis(spec)
    prep = prepare(masks, spec, rim_views)
    W, D, H = prep.W, prep.D, prep.H
    notes = list(prep.notes)
    notes.append(f"W {W} mm from the front view, D {D} mm from the "
                 f"{'top' if prep.side_derived else 'side'} view, H {H} mm from the spec")

    def carve(ms):
        secs = {v: section(ms[v], v, W, D, H) for v in VIEWS}
        if prep.side_derived:
            secs["top"] = registered_top(ms["front"], ms["top"], W, D)
        hull = intersect(secs, W, D, H)
        return secs, hull, {v: reprojection_iou(hull, v, secs[v]) for v in VIEWS}

    # The free horizontal axis is shared by the top view and one other; that one may be
    # drawn facing the other way (a handle on the left). Mismatched views carve each other
    # away, yet each silhouette can still reproject fully (G9 stays at 1), so the
    # orientation that keeps clearly more volume wins; ties keep the drawing as it is.
    secs, hull, ious = carve(prep.masks)
    fv, flipped = FREE_AXIS_VIEW[axis], None
    alt = dict(prep.masks, **{fv: prep.masks[fv][:, ::-1]})
    if prep.side_derived and fv == "front":
        # An appendage is a few percent of the volume, too little for the volume test: ask
        # directly which side of the body it is on in the front and in the top view.
        sf, st = appendage_side(prep.masks["front"]), appendage_side(prep.masks["top"])
        if sf and st and sf != st:
            notes.append("front view mirrored: its appendage was on the other side from the top view's")
            secs, hull, ious = carve(alt)
            flipped, prep.masks = fv, alt
    elif (secs2_hull := carve(alt))[1].volume() > 1.03 * hull.volume():
        secs2, hull2, ious2 = secs2_hull
        notes.append(f"{fv} view mirrored to agree with the top view "
                     f"(hull volume {hull.volume() / hull2.volume():.0%} of the mirrored one as drawn)")
        secs, hull, ious, flipped = secs2, hull2, ious2, fv
        prep.masks = alt

    hull, dropped = _main_bodies(hull)
    if dropped:
        notes.append(f"dropped {dropped} small fragment(s) where the views disagree")
    if hull.is_empty():
        raise RuntimeError("the three views do not overlap: the visual hull is empty")

    solid = hull
    wall = float(spec.interior.wall_mm or 0)
    revolved = None
    if prep.side_derived and round_body(prep.masks["top"]):
        raw = masks["front"].astype(bool)
        revolved = revolved_body_with_appendage(
            hull, raw[:, ::-1] if flipped == "front" else raw, prep.masks["front"], prep.masks["top"],
            W, H, spec.interior, rim="front" in rim_views)
    if revolved is not None:
        solid, more = revolved
        notes += more
    elif spec.interior.type == "hollow" and wall > 0:
        cav_secs = {v: _cavity_section(secs[v], v, H, wall) for v in VIEWS}
        cavity = Manifold()
        if not any(cs.is_empty() for cs in cav_secs.values()):
            # Floor and lid as exact planes: offset from two views each, they would be two
            # nearly coplanar pixel-traced surfaces whose intersection leaves slivers.
            z0 = -3 * wall if spec.interior.open_bottom else wall
            z1 = H + 3 * wall if spec.interior.open_top else H - wall
            cavity, pieces = _largest(intersect(cav_secs, W, D, H, z_range=(z0, z1)))
            if pieces:
                notes.append("cavity pinched apart; kept the largest part")
        if cavity.is_empty():
            notes.append(f"hollow skipped: walls of {wall} mm leave no cavity")
        else:
            _, _, z0, _, _, z1 = cavity.bounding_box()
            if (spec.interior.open_top and z1 < H) or (spec.interior.open_bottom and z0 > 0):
                notes.append("the cavity does not reach the open end: the views leave it sealed")
            solid = hull - cavity

    gates = {
        # G9: how much of each drawing survives the other two
        "G9_reprojection": {"pass": min(ious.values()) >= 0.90,
                            **{v: round(i, 3) for v, i in ious.items()}},
    }
    if not prep.side_derived:
        # G7: the top view must agree with W and D found from the front and side
        top_aspect = prep.masks["top"].shape[1] / prep.masks["top"].shape[0]
        ratio = top_aspect / (W / D)
        gates["G7_cross_view"] = {"pass": 1 / 1.15 <= ratio <= 1.15, "top_aspect": round(top_aspect, 3),
                                  "front_side_aspect": round(W / D, 3)}
    x0, y0, _, x1, y1, _ = solid.bounding_box()  # the solid's own size, after carving
    return Hull(Solid(solid, notes), axis, round(x1 - x0, 2), round(y1 - y0, 2), prep.masks, gates, flipped,
                {v: round(i, 3) for v, i in prep.mirror_iou.items()})
