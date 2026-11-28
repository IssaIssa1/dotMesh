"""Colour-coded parts -> one visual hull per object, with the views registered by the objects.

The user paints the parts of each drawing; one colour is one physical object in every view
it is painted in (the seat red in front, side and top; each leg its own colour). Two uses:

1. Spatial reference. An object seen in two views spans the same interval on the axis the
   views share: the seat's X extent in the front view is its X extent in the top view, its Z
   extent in the front is its Z extent in the side. So each view's pixels are mapped to
   millimetres by fitting those shared extents, instead of stretching every drawing to the
   whole outline's box, which misplaces parts whenever the drawings frame the object
   differently.
2. One hull per object. Each object is the intersection of its own outline extruded from
   every view it is painted in; in a view where it is not painted it may be hidden behind
   another part, so the drawing's whole outline bounds it there. The objects are then
   joined. A single hull of three legs leaves phantom legs where the views' leg columns
   cross; per-object hulls do not.

Parts left unpainted form one more object, "rest", but unpainted parts may hide behind
painted ones in some view (a table's legs under its top, seen from above), so the rest is
not cut by its own outline view by view: it is the hull of the whole outlines, kept where
some view shows it unpainted. Frames as in hull.py (Z up, mm):
front (X, Z), side (Y, Z), top (X, Y); image row 0 is the top of the picture.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from manifold3d import CrossSection, FillRule, Manifold, OpType
from scipy import ndimage
from skimage import measure

from . import hull
from .profile import _simplify
from .solids import Solid

REST = "rest"
BIG = 1e5


@dataclass
class PartView:
    whole: np.ndarray                                   # bool, cropped to the object
    parts: dict[str, np.ndarray] = field(default_factory=dict)  # colour -> bool, same frame


@dataclass
class Frame:
    """Pixel centre (row, col) -> view plane (u, v) in mm: u = su*(col+0.5) + bu,
    v = sv*(row+0.5) + bv. sv < 0: image up is +v."""
    su: float
    bu: float
    sv: float
    bv: float


def _cols(m: np.ndarray) -> tuple[int, int]:
    c = np.flatnonzero(m.any(axis=0))
    return int(c[0]), int(c[-1]) + 1  # pixel edges


def _rows(m: np.ndarray) -> tuple[int, int]:
    r = np.flatnonzero(m.any(axis=1))
    return int(r[0]), int(r[-1]) + 1


def _fit(pairs: list[tuple[float, float]], base: float, span_px: float) -> tuple[float, float, str] | None:
    """mm = s * px + b from shared objects' extents. The scale is fitted only when those
    extents spread over at least half the view (a seat's thickness is too short a ruler: a
    few pixels off and the whole view is scaled wrong); otherwise the scale is `base`, from
    the whole outline, and the shared objects only place the view. None without pairs or
    when the fitted scale is implausible."""
    if not pairs:
        return None
    px = np.array([p for p, _ in pairs], float)
    mm = np.array([q for _, q in pairs], float)
    if len(pairs) >= 2 and np.ptp(px) >= 0.5 * span_px:
        s, b = np.polyfit(px, mm, 1)
        if 0.67 * abs(base) <= abs(s) <= 1.5 * abs(base) and np.sign(s) == np.sign(base):
            return float(s), float(b), "scaled and placed"
    return base, float(np.mean(mm - base * px)), "placed"


def _robust(pairs: dict[str, list[tuple[float, float]]], base: float, span_px: float, span_mm: float
            ) -> tuple[tuple[float, float, str] | None, list[str], list[str]]:
    """_fit over the colours shared by two views, leaving out the colour that lines up
    worst while it is off by more than 6 % of the view: one part painted on the wrong
    object (or drawn very differently in the two views) must not drag the whole view.
    Returns the fit, the colours used and the colours left out."""
    used = [c for c in pairs if pairs[c]]
    left_out: list[str] = []
    while True:
        fit = _fit([pq for c in used for pq in pairs[c]], base, span_px)
        if fit is None or len(used) < 2:
            return fit, used, left_out
        s, b, _ = fit
        err = {c: max(abs(s * px + b - mm) for px, mm in pairs[c]) for c in used}
        worst = max(err, key=err.get)
        if err[worst] <= 0.06 * span_mm:
            return fit, used, left_out
        used.remove(worst)
        left_out.append(worst)


def _shared(a: PartView, b: PartView) -> list[str]:
    return [c for c in a.parts if c != REST and c in b.parts and a.parts[c].any() and b.parts[c].any()]


def register(views: dict[str, PartView], H: float) -> tuple[dict[str, Frame], list[str]]:
    """A Frame per view. The front view fixes the scale (its whole height is H) and X, Z;
    the side's Z and the top's X are fitted to the front through shared colours, and the
    top's Y to the side's. Without a shared colour a view falls back to its whole outline."""
    notes: list[str] = []
    fr: dict[str, Frame] = {}
    f = views["front"]
    h, w = f.whole.shape
    s = H / h
    fr["front"] = Frame(s, -s * w / 2, -s, H)
    F = fr["front"]

    def x_of(col_edge: float) -> float:
        return F.su * col_edge + F.bu

    def z_of(row_edge: float) -> float:
        return F.sv * row_edge + F.bv

    if "side" in views:
        sd = views["side"]
        sh, sw = sd.whole.shape
        pairs = {}
        for c in _shared(f, sd):
            (r0, r1), (q0, q1) = _rows(sd.parts[c]), _rows(f.parts[c])
            pairs[c] = [(r0, z_of(q0)), (r1, z_of(q1))]
        base = -H / sh
        fit, cols, out = _robust(pairs, base, sh, H)
        if out:
            notes.append(f"{', '.join(out)} not used to place the side view: it does not line up with the front")
        if fit:
            sv, bv, how = fit
            notes.append(f"side view {how} by {len(cols)} shared object(s): {', '.join(cols)}")
        else:
            sv, bv = base, H
        fr["side"] = Frame(-sv, sv * sw / 2, sv, bv)  # same scale across, centred on Y = 0

    if "top" in views:
        t = views["top"]
        th, tw = t.whole.shape
        pairs = {}
        for c in _shared(f, t):
            (c0, c1), (q0, q1) = _cols(t.parts[c]), _cols(f.parts[c])
            pairs[c] = [(c0, x_of(q0)), (c1, x_of(q1))]
        fc0, fc1 = _cols(f.whole)
        base = (x_of(fc1) - x_of(fc0)) / tw
        fit, cols, out = _robust(pairs, base, tw, x_of(fc1) - x_of(fc0))
        if out:
            notes.append(f"{', '.join(out)} not used to place the top view: it does not line up with the front")
        if fit:
            su, bu, how = fit
            notes.append(f"top view {how} on the front by {len(cols)} shared object(s): {', '.join(cols)}")
        else:
            su, bu = base, x_of(fc0)
        sv = -su
        bv = su * th / 2  # centred on Y = 0 until a colour shared with the side places it
        if "side" in views:
            sd, S = views["side"], fr["side"]
            # image up in the top view is +Y (the back); in the side view +Y is image right
            pairs = {}
            for c in _shared(t, sd):
                (r0, r1), (c0, c1) = _rows(t.parts[c]), _cols(sd.parts[c])
                pairs[c] = [(r0, S.su * c1 + S.bu), (r1, S.su * c0 + S.bu)]
            fit, cols, out = _robust(pairs, sv, 10 * th, abs(sv) * th)  # offset only: scale kept
            if out:
                notes.append(f"{', '.join(out)} not used to place the top view on the side: it does not line up")
            if fit:
                bv = fit[1]
                notes.append(f"top view placed on the side by {len(cols)} shared object(s): {', '.join(cols)}")
        fr["top"] = Frame(su, bu, sv, bv)
    return fr, notes


def section(mask: np.ndarray, fr: Frame) -> CrossSection:
    padded = np.pad(mask.astype(float), 1)
    contours = []
    for c in measure.find_contours(padded, 0.5):
        if len(c) < 4:
            continue
        rows, cols = c[:, 0] - 1, c[:, 1] - 1
        pts = np.column_stack([fr.su * (cols + 0.5) + fr.bu, fr.sv * (rows + 0.5) + fr.bv])
        pts = _simplify(pts, max(0.05, 0.5 * abs(fr.su)))
        if len(pts) >= 3:
            contours.append(pts)
    return hull._clean(CrossSection(contours, FillRule.EvenOdd))


def _prism(cs: CrossSection, view: str) -> Manifold:
    return hull.prism(cs, view, BIG, BIG, BIG, z_range=(-BIG, BIG)) if view == "top" else hull.prism(cs, view, BIG, BIG, BIG)


@dataclass
class PartsHull:
    solid: Solid
    W: float
    D: float
    gates: dict
    objects: dict[str, dict]


def _grown(views: dict[str, PartView]) -> dict[str, PartView]:
    """Each painted part grown by 2 % of the drawing, inside the drawing's outline: it can
    only grow into the parts it touches (a leg up into the seat), never into empty space.
    Neighbouring objects then overlap and join into one body even when two views disagree
    a little on where they meet (a seat drawn thinner in the side view than in the front).
    Registration uses the parts as drawn."""
    out = {}
    for v, pv in views.items():
        k = max(2, round(0.02 * max(pv.whole.shape)))
        out[v] = PartView(pv.whole, {c: ndimage.binary_dilation(m, iterations=k) & pv.whole
                                     for c, m in pv.parts.items()})
    return out


def _coverage(m: Manifold, v: str, cs: CrossSection) -> float:
    """Share of a painted part's outline that the built object fills, seen from view v."""
    a = cs.area()
    return float((hull.project(m, v) ^ cs).area() / a) if a > 0 else 1.0


def _object(g: str, shown: list[str], views: dict[str, PartView], frames: dict[str, Frame],
            whole: dict[str, CrossSection], ground: Manifold) -> tuple[Manifold, list[str]]:
    """One painted object: its own outline in each view it is painted in, the whole outline
    elsewhere. Drawings from different sources rarely agree exactly (a bentwood leg in the
    front view, only its knuckle in the top view), and a strict intersection then wipes the
    object out. So while the object fills under 70 % of its own outline in some painted
    view, one constraint is loosened, the one that helps most: a painted view falls back to
    its whole outline, or, while the paint still pins the object in two views, a view it is
    not painted in stops bounding it at all (two views bound all three axes)."""
    own = {v: section(views[v].parts[g], frames[v]) for v in shown}
    state = {v: ("own" if v in shown else "whole") for v in views}

    def carve(st: dict[str, str]) -> Manifold:
        m = ground
        for v, k in st.items():
            if k != "none":
                m = m ^ _prism(own[v] if k == "own" else whole[v], v)
        return m

    def score(m: Manifold) -> float:
        return min(_coverage(m, v, own[v]) for v in shown)

    m = carve(state)
    changes: list[str] = []
    while score(m) < 0.7:
        options = []
        n_own = sum(k == "own" for k in state.values())
        n_bound = sum(k != "none" for k in state.values())
        for v, k in state.items():
            if k == "own" and n_own > 1:
                options.append((v, "whole"))
            elif k == "whole" and n_own >= 2 and n_bound > 2:
                options.append((v, "none"))
        if not options:
            break
        best = None
        for v, k in options:
            trial = carve({**state, v: k})
            sc = score(trial)
            if best is None or sc > best[0]:
                best = (sc, v, k, trial)
        _, v, k, m = best
        state[v] = k
        changes.append(f"{v} {'outline as a whole' if k == 'whole' else 'not used'}")
    return m, changes


def build(views: dict[str, PartView], H: float) -> PartsHull:
    if "front" not in views or len(views) < 2:
        raise ValueError("colour-coded parts need the front view and at least one more")
    frames, notes = register(views, H)
    views = _grown(views)
    whole = {v: section(pv.whole, frames[v]) for v, pv in views.items()}
    groups = sorted({c for pv in views.values() for c, m in pv.parts.items() if m.any()})
    ground = Manifold.cube((2 * BIG, 2 * BIG, H)).translate((-BIG, -BIG, 0))  # stand on Z = 0
    whole_hull = ground
    for v in views:
        whole_hull = whole_hull ^ _prism(whole[v], v)
    objects, solids = {}, []
    for g in groups:
        shown = [v for v, pv in views.items() if g in pv.parts and pv.parts[g].any()]
        if g == REST:
            seen = [_prism(section(views[v].parts[g], frames[v]), v) for v in shown]
            m = whole_hull ^ (Manifold.batch_boolean(seen, OpType.Add) if len(seen) > 1 else seen[0])
            m, dropped = hull._main_bodies(m)  # only unpainted leftovers are dropped as fragments
            if dropped:
                notes.append(f"dropped {dropped} small unpainted fragment(s)")
        else:
            m, relaxed = _object(g, shown, views, frames, whole, ground)
            if relaxed:
                notes.append(f"object {g} did not agree across the views, loosened: {'; '.join(relaxed)}")
        objects[g] = {"views": shown, "volume_mm3": round(m.volume(), 1)}
        if m.is_empty():
            notes.append(f"object {g}: its outlines do not overlap, nothing built")
            continue
        if len(shown) == 1:
            notes.append(f"object {g} is painted in the {shown[0]} view only: the other views' whole outline bounds it")
        solids.append(m)
    if not solids:
        raise ValueError("no object could be built from the painted parts")
    solid = Manifold.batch_boolean(solids, OpType.Add) if len(solids) > 1 else solids[0]
    # Objects cut from the same pixel edges meet in coplanar faces; collapsing edges shorter
    # than a hair removes the zero-area slivers those leave (a slicer reads them as bodies).
    solid = solid.simplify(max(0.01, 1e-4 * H))
    parts = solid.decompose()
    if len(parts) > 1:
        total = sum(p.volume() for p in parts)
        solid = Manifold.compose([p for p in parts if p.volume() > 1e-6 * total])
    pieces = solid.decompose()
    if len(pieces) > 1:
        total = sum(p.volume() for p in pieces)
        keep = [p for p in pieces if p.volume() >= 0.005 * total]
        if len(keep) < len(pieces):
            notes.append(f"dropped {len(pieces) - len(keep)} loose crumb(s) under 0.5 % of the volume")
            solid = Manifold.compose(keep)
        if len(keep) > 1:
            notes.append(f"the objects form {len(keep)} separate bodies: they do not touch in the drawings")
    ious = {v: round(hull.reprojection_iou(solid, v, whole[v]), 3) for v in views}
    gates = {"G9_reprojection": {"pass": min(ious.values()) >= 0.85, **ious}}
    x0, y0, _, x1, y1, _ = solid.bounding_box()
    notes.insert(0, f"built per object from {len(groups)} colour group(s): "
                    f"{', '.join(g for g in groups)}")
    return PartsHull(Solid(solid, notes), round(x1 - x0, 2), round(y1 - y0, 2), gates, objects)
