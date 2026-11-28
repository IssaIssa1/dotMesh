"""Radial objects: n identical legs spaced evenly around a vertical axis, under a round or
rounded-polygon top (a three-legged stool, a round table, a tripod, a plant stand). Built
from the front view alone, row by row.

A visual hull cannot make these. The front and side views show the legs in different
places, and the prisms of the two views cross into a leg at every pairing: a three-legged
stool came out with six legs (run 20261128-164401). Espresso also drew every top view of
that stool as the same three-quarter elevation, so no plan view was there to cut them away.

Rows of the symmetrised front mask (Z up, mm, axis at X = 0):
- one run across the axis: body (seat, table top, a central column). Its section is the
  body outline (a circle, or a rounded n-gon with a leg under each corner), scaled so its
  width seen from the front matches the run.
- runs off the axis: legs. The outermost run is the leg nearest the edge of the picture;
  its centre and half-width give every leg's distance from the axis and its radius at that
  height. Legs sit at azimuths 90° + 360° k / n from +X (+Y is the back), so an odd count
  has a leg straight at the back, seen on the axis; an even count is turned half a step,
  unless the drawing shows a leg on the axis.
- a run across the axis among leg rows that is clearly wider than a leg: body as well (a
  central column, or the underside of a seat seen slightly from above).

Each body stretch and each leg is lofted through its horizontal sections: rings with one
vertex count, joined by quads and capped, so every piece is watertight by construction.
The pieces are joined with exact booleans.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, FillRule, JoinType, Manifold, Mesh, OpType
from scipy import ndimage
from shapely.geometry import LineString

from ..spec import ShapeSpec
from .hull import reprojection_iou, section, symmetrise
from .solids import Solid

LEG_RING = 48          # vertices per leg section
BODY_RING = 192        # vertices per body section
CORNER = 0.5           # corner radius of a polygon outline, as a share of its inradius
WIDE_CENTRE = 1.6      # a run on the axis wider than this many leg widths is body
MIN_R_MM = 0.25


def azimuths(n: int, leg_on_axis: bool) -> np.ndarray:
    """Leg directions (radians from +X, +Y is the back)."""
    step = 2 * np.pi / n
    start = np.pi / 2 if (n % 2 or leg_on_axis) else np.pi / 2 + step / 2
    return start + step * np.arange(n)


def outline(kind: str, angles: np.ndarray) -> np.ndarray:
    """Unit body outline seen from above, counter-clockwise: a circle, or a regular polygon
    with a corner over each leg, its corners rounded. Scaled per row by the caller."""
    if kind != "polygon" or len(angles) < 3:
        t = np.linspace(0, 2 * np.pi, BODY_RING, endpoint=False)
        return np.column_stack([np.cos(t), np.sin(t)])
    n = len(angles)
    rc = CORNER * np.cos(np.pi / n)  # inradius of a unit-circumradius n-gon
    poly = CrossSection([np.column_stack([np.cos(angles), np.sin(angles)])], FillRule.Positive)
    seg = max(8, BODY_RING // n)
    rounded = poly.offset(-rc, JoinType.Miter).offset(rc, JoinType.Round, circular_segments=seg * n)
    ring = np.asarray(max(rounded.to_polygons(), key=len), float)
    if _signed_area(ring) < 0:
        ring = ring[::-1]
    return ring


def _signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def loft(rings: list[np.ndarray], zs: list[float]) -> Manifold:
    """Watertight solid through horizontal convex rings, all counter-clockwise with the same
    vertex count, at ascending heights; flat caps at both ends."""
    m, n = len(rings), len(rings[0])
    verts = np.zeros((m * n + 2, 3))
    for i, (ring, z) in enumerate(zip(rings, zs)):
        verts[i * n:(i + 1) * n, :2] = ring
        verts[i * n:(i + 1) * n, 2] = z
    bot, top = m * n, m * n + 1
    verts[bot] = [*rings[0].mean(axis=0), zs[0]]
    verts[top] = [*rings[-1].mean(axis=0), zs[-1]]
    j = np.arange(n)
    jn = (j + 1) % n
    tris = []
    for i in range(m - 1):
        a0, a1, b0, b1 = i * n + j, i * n + jn, (i + 1) * n + j, (i + 1) * n + jn
        tris += [np.column_stack([a0, a1, b1]), np.column_stack([a0, b1, b0])]
    tris.append(np.column_stack([np.full(n, bot), jn, j]))
    t0 = (m - 1) * n
    tris.append(np.column_stack([np.full(n, top), t0 + j, t0 + jn]))
    mesh = Mesh(vert_properties=verts.astype(np.float32), tri_verts=np.vstack(tris).astype(np.uint32))
    return Manifold(mesh)


# ---------------------------------------------------------------------------- rows

@dataclass
class Rows:
    """Per-row reading of the front mask, bottom row first. NaN where a row has no body
    (hw) or no leg (c, r)."""
    z: np.ndarray        # row centre, mm
    hw: np.ndarray       # body half-width, mm
    c: np.ndarray        # outermost leg's centre, mm from the axis
    r: np.ndarray        # its half-width, mm
    leg_on_axis: bool    # leg rows show a narrow run on the axis (a leg at the back)


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def read_rows(mask: np.ndarray, H: float) -> Rows:
    """mask is symmetric about its centre column (see hull.symmetrise)."""
    h, w = mask.shape
    px = H / h
    half = w / 2
    z = (h - np.arange(h) - 0.5) * px
    hw, c, r = (np.full(h, np.nan) for _ in range(3))
    centre_w = np.full(h, np.nan)
    for i in range(h):
        right, centre = [], None
        for a, b in _runs(mask[i]):
            x0, x1 = a - half, b - half
            if x0 < 0 < x1:
                centre = max(-x0, x1)
            elif x0 >= 0:
                right.append((x0, x1))
        if right:
            x0, x1 = max(right, key=lambda t: t[1])
            c[i], r[i] = (x0 + x1) / 2, (x1 - x0) / 2
            if centre is not None:
                centre_w[i] = centre
        elif centre is not None:
            hw[i] = centre
    legs = ~np.isnan(c)
    on_axis = False
    if legs.any():
        r_typ = float(np.nanmedian(r))
        wide = ~np.isnan(centre_w) & (centre_w > WIDE_CENTRE * r_typ)
        hw[wide] = centre_w[wide]
        narrow = ~np.isnan(centre_w) & ~wide
        on_axis = bool(narrow.sum() > 0.3 * legs.sum())
    order = np.arange(h)[::-1]
    return Rows(z[order], hw[order] * px, c[order] * px, r[order] * px, on_axis)


def trim_top_face(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Espresso draws stools and tables from a little above, even when asked for an
    eye-level elevation (all nine drawings of the stool run), so the flat top shows as an
    arc or a point rising over the top edge, and a solid built from it gets a domed seat.
    The top body stretch is cut at its shoulder (the highest row at full width) when above
    that it closes to a point, no higher than 0.8 of the half-width: the top face seen
    obliquely. A lamp shade or a pedestal top stays, because its top row is still wide.
    Returns the mask without those rows and how many rows were cut."""
    h, w = mask.shape
    half = w / 2
    hw = []
    for i in range(h):
        runs = _runs(mask[i])
        if len(runs) != 1 or not (runs[0][0] - half < 0 < runs[0][1] - half):
            break
        hw.append(max(half - runs[0][0], runs[0][1] - half))
    if len(hw) < 4:
        return mask, 0
    hw = np.asarray(hw, float)
    top = hw.max()
    shoulder = int(np.flatnonzero(hw >= 0.97 * top)[0])
    if shoulder == 0 or hw[0] > 0.3 * top or shoulder > 0.8 * top or shoulder >= len(hw) - 2:
        return mask, 0
    return mask[shoulder:], shoulder


def _stretches(ok: np.ndarray, min_len: int = 2) -> list[np.ndarray]:
    lab, n = ndimage.label(ok)
    return [s for s in (np.flatnonzero(lab == k) for k in range(1, n + 1)) if len(s) >= min_len]


def _keep(z: np.ndarray, *ys: np.ndarray, tol: float) -> np.ndarray:
    """Indices of samples that keep each curve y(z) within tol (Douglas-Peucker), ends kept."""
    keep = {0, len(z) - 1}
    for y in ys:
        pts = LineString(np.column_stack([z, y])).simplify(tol, preserve_topology=False).coords
        keep |= set(np.searchsorted(z, [p[0] for p in pts]).tolist())
    return np.array(sorted(i for i in keep if 0 <= i < len(z)))


def _square_foot(z: np.ndarray, c: np.ndarray, r: np.ndarray, H: float, max_slope: float = 0.3) -> int:
    """A drawn leg ends in a rounded tip, so the solid would stand on points. Within the
    bottom 6 % of the height, find where the leg stops narrowing steeply toward the floor
    (dr/dz over ~1 % of H at most max_slope), and hold the radius and the centreline's
    slope from the end of that window down. A tapered leg narrows far less steeply and is
    left alone. Returns how many rows were changed."""
    n = int(np.searchsorted(z, 0.06 * H))
    span = max(1, int(np.searchsorted(z, z[0] + 0.01 * H)))
    for i in range(0, max(0, n - span)):
        slope = (r[i + span] - r[i]) / max(z[i + span] - z[i], 1e-9)
        if slope <= max_slope:
            if i == 0:
                return 0
            k = i + span
            j = min(k + 4 * span, len(z) - 1)
            lean = (c[j] - c[k]) / max(z[j] - z[k], 1e-9)
            r[:k] = r[k]
            c[:k] = c[k] + lean * (z[:k] - z[k])
            return k
    return 0


# ---------------------------------------------------------------------------- build

@dataclass
class Radial:
    solid: Solid
    W: float
    D: float
    mask: np.ndarray            # the symmetrised front view the solid was read from
    gates: dict
    angles_deg: list[float]     # leg directions from +X, +Y is the back
    mirror_iou: float           # of the drawing, before symmetrising


def build(mask: np.ndarray, spec: ShapeSpec) -> Radial:
    n = int(spec.radial_count or 3)
    H = spec.bbox_mm.H
    m, iou = symmetrise(mask.astype(bool), 1)
    notes: list[str] = []
    m, cut = trim_top_face(m)
    if cut:
        notes.append(f"top face seen from above cut off the drawing ({cut / (cut + m.shape[0]):.0%} of its "
                     f"height) so the top is flat; the rest is scaled to {H} mm")
    m = np.ascontiguousarray(m)
    h, w = m.shape
    px = H / h
    W_front = w * px
    rows = read_rows(m, H)
    angles = azimuths(n, rows.leg_on_axis)
    reach = float(np.max(np.abs(np.cos(angles))))  # the outermost leg's x per unit distance
    unit = outline(spec.body_outline, angles)
    unit_hx = float(np.abs(unit[:, 0]).max())
    pieces: list[Manifold] = []
    tol = max(0.1, 0.3 * px)
    body = ~np.isnan(rows.hw)

    # body: one loft per stretch of body rows
    for s in _stretches(body):
        z = np.concatenate([[rows.z[s[0]] - px / 2], rows.z[s], [rows.z[s[-1]] + px / 2]])
        hw = np.concatenate([[rows.hw[s[0]]], rows.hw[s], [rows.hw[s[-1]]]])
        keep = _keep(z, hw, tol=tol)
        scale = np.maximum(hw[keep], MIN_R_MM) / unit_hx
        pieces.append(loft([unit * k for k in scale], z[keep].tolist()))

    # legs: one loft per leg per stretch of leg rows
    legs = ~np.isnan(rows.c)
    stretches = _stretches(legs)
    body_runs = _stretches(body)
    # how far the unit outline reaches toward a leg (legs sit under the corners)
    support = float(np.max(unit @ np.array([np.cos(angles[0]), np.sin(angles[0])])))
    pulled_in = False
    for s in stretches:
        z, c, r = rows.z[s].copy(), rows.c[s].copy(), rows.r[s].copy()
        size = max(3, int(round(0.015 * H / px)) | 1)
        c = ndimage.uniform_filter1d(ndimage.median_filter(c, size, mode="nearest"), size, mode="nearest")
        r = ndimage.uniform_filter1d(ndimage.median_filter(r, size, mode="nearest"), size, mode="nearest")
        if z[0] <= px and (k := _square_foot(z, c, r, H)):
            notes.append(f"leg tips squared over {z[k]:.1f} mm so the object stands on flat feet")
        z = np.concatenate([[max(0.0, z[0] - px / 2)], z, [z[-1] + px / 2]])
        c, r = np.concatenate([[c[0]], c, [c[-1]]]), np.concatenate([[r[0]], r, [r[-1]]])
        # Run into the body above and below, by a fraction of a row more than a whole number
        # of rows so no leg cap is coplanar with a body section. Where the leg would stand
        # outside the body there (the drawing's legs and the assumed arrangement or outline
        # disagree), its end is pulled in under the body so the two still join.
        for end, nxt in ((-1, s[-1] + 1), (0, s[0] - 1)):
            if not (0 <= nxt < len(rows.z) and body[nxt]):
                continue
            thick = next((len(b) for b in body_runs if nxt in b), 1)
            d = (min(thick // 2, max(1, int(0.02 * H / px))) + 0.37) * px
            inside = (support * rows.hw[nxt] / unit_hx - r[end]) * reach
            ce = min(c[end], max(inside, 0.0))
            if ce < c[end] - 0.5 * px:
                pulled_in = True
            if end == -1:
                z, c, r = np.append(z, z[-1] + d), np.append(c, ce), np.append(r, r[-1])
            else:
                z, c, r = np.insert(z, 0, z[0] - d), np.insert(c, 0, ce), np.insert(r, 0, r[0])
        keep = _keep(z, c, r, tol=tol)
        z, rho, r = z[keep], c[keep] / reach, np.maximum(r[keep], MIN_R_MM)
        t = np.linspace(0, 2 * np.pi, LEG_RING, endpoint=False)
        circle = np.column_stack([np.cos(t), np.sin(t)])
        for a in angles:
            u = np.array([np.cos(a), np.sin(a)])
            pieces.append(loft([u * p + circle * q for p, q in zip(rho, r)], z.tolist()))

    if not pieces:
        raise RuntimeError("the front view has no rows to build from")
    solid = Manifold.batch_boolean(pieces, OpType.Add)
    parts = solid.decompose()
    if len(parts) > 1:
        total = sum(p.volume() for p in parts)
        keep_parts = [p for p in parts if p.volume() >= 0.02 * total]
        if len(keep_parts) < len(parts):
            notes.append(f"dropped {len(parts) - len(keep_parts)} small fragment(s)")
        solid = Manifold.compose(keep_parts) if len(keep_parts) > 1 else keep_parts[0]

    if stretches:
        z_top = max(rows.z[s[-1]] for s in stretches)
        notes.append(f"{n} legs at {', '.join(f'{np.degrees(a) % 360:.0f}°' for a in angles)} "
                     f"(+Y is the back), up to {z_top:.0f} mm")
        if pulled_in:
            notes.append("leg ends pulled in under the top to meet it: the drawn legs stand wider "
                         "than the outline allows")
    else:
        notes.append("no legs in the front view: built as a body of the outline alone")
    notes.append(f"body outline: {'rounded ' + str(n) + '-gon' if spec.body_outline == 'polygon' and n >= 3 else 'round'}; "
                 f"width {W_front:.1f} mm from the front view, height {H} mm from the spec")
    if spec.interior.type == "hollow":
        notes.append("hollow interior is not built for radial objects yet: the solid is filled")

    # G9: the solid seen from the front against the drawing. Looser than the hull's 0.90: a
    # drawing seen from a little above shows the back leg ending above the floor, and the
    # solid stands it on the floor with the others (0.90 and 0.86 on the stool run).
    front = section(m, "front", W_front, W_front, H)
    rep = reprojection_iou(solid, "front", front)
    gates = {"G9_reprojection": {"pass": rep >= 0.85, "front": round(rep, 3)}}
    x0, y0, _, x1, y1, _ = solid.bounding_box()
    return Radial(Solid(solid, notes), round(x1 - x0, 2), round(y1 - y0, 2), m, gates,
                  [round(float(np.degrees(a)) % 360, 1) for a in angles], round(iou, 3))
