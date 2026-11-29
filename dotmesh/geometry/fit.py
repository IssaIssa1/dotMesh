"""F13's labelled drawing -> a fitted part program.

propose(): F13's labels decide the parts. A keyword table sorts each label into the tray,
a plate or a hole. Plates seen face-on (wide faces) stand across the tray (an "xz" plate,
like a central divider with a handle); plates seen edge-on (narrow faces) stand front to
back ("yz"). A plate's outline is F13's own polygon lifted onto the plate's plane through
the fitted camera, swept down to the floor where the drawing hides its foot; a hole's
outline is lifted the same way.

fit(): what lifting cannot tell (where each plate stands, how high a divider's shoulders
reach) is found by rendering the program and comparing it with F13's drawing: per label,
the overlap with F13's faces of that label; and the model's edges against F13's face
boundaries, which catches what labels cannot (F13 named a divider's shoulder "inner wall",
like the end wall behind it).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from shapely.geometry import MultiPoint, Polygon, box
from shapely.ops import unary_union

from ..vision.faces import Drawing, Face
from . import camera as cam_mod
from . import parts, render

HOLE_WORDS = ("cutout", "cut-out", "hole", "slot", "opening", "grip", "window", "aperture")
PLATE_WORDS = ("partition", "divider", "handle", "panel", "shelf", "fin", "separator", "board",
               "plate", "insert", "spine")
TRAY_WORDS = cam_mod.TRAY_WORDS

FIT_SCALE = 0.5      # fit at half the face frame's resolution
EDGE_CAP_PX = 12.0   # edge distances are capped here (at fit resolution)
EDGE_WEIGHT = 0.5


def kind(label: str) -> str:
    low = label.lower()
    for k, words in (("hole", HOLE_WORDS), ("plate", PLATE_WORDS), ("tray", TRAY_WORDS)):
        if any(w in low for w in words):
            return k
    return "unknown"


@dataclass
class PlateSpec:
    label: str
    plane: str                  # "xz" or "yz"
    faces: list[Polygon]        # F13 polygons in face-frame px
    offset: float               # Y for xz, X for yz, in L
    bounds: tuple[float, float]
    shoulder: float = 0.0       # xz plates: height of the wall-to-wall part, 0 for none
    holes: list[tuple[str, Polygon]] = field(default_factory=list)
    mirror_x: bool = False
    mirror_y: bool = False


@dataclass
class Recipe:
    tray: cam_mod.TrayFit
    plates: list[PlateSpec]
    unknown: list[str]          # labels placed nowhere: left out of the label score
    tray_names: dict[str, str] = field(default_factory=dict)  # tray role -> the F13 label used for it
    aliases: dict[str, str] = field(default_factory=dict)     # F13 label -> the model label it is scored as


def hole_faces(d: Drawing) -> list[tuple[Face, Face | None]]:
    """(hole face, the face it is a hole in). A face is a hole when it lies inside another
    face's hole (F13 drew what is seen through the opening, whatever it called it: "handle
    cutout" once, "handle" the next time), or when its label says so (host unknown)."""
    out = []
    for f in d.faces:
        pt = f.polygon.representative_point()
        host = next((g for g in d.faces if g is not f and g.polygon.interiors
                     and any(Polygon(r).contains(pt) for r in g.polygon.interiors)), None)
        if host is not None or kind(f.label) == "hole":
            out.append((f, host))
    return out


TRAY_ROLES = ("exterior", "inner", "floor")


def _tray_names(d: Drawing, tf: cam_mod.TrayFit, labels: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Which of F13's wall and floor labels is the tray's outside, its inner walls and its
    floor, by where they lie on the bare fitted tray (F13 called the tote's front "exterior
    wall" once and "body" the next time). Labels sharing a role are scored together."""
    bare = parts.build(parts.PartProgram(tray=parts.Tray(W=tf.box.W, H=tf.box.H, inset=tf.box.inset,
                                                         exterior_label="exterior", inner_label="inner",
                                                         floor_label="floor")))
    lm = render.label_map(bare, tf.camera, d.size)
    role_of, pixels = {}, {}
    for lab in labels:
        m = d.label_mask(lab)
        votes = [int((m & (lm == bare.labels.index(r))).sum()) for r in TRAY_ROLES]
        if max(votes) == 0:
            continue
        role_of[lab] = TRAY_ROLES[int(np.argmax(votes))]
        pixels[lab] = int(m.sum())
    names = {}
    for role in TRAY_ROLES:
        mine = [lab for lab, r in role_of.items() if r == role]
        if mine:
            names[role] = max(mine, key=pixels.get)
    aliases = {lab: names[r] for lab, r in role_of.items() if lab != names[r]}
    return names, aliases


FIN_ASPECT = 0.5      # width / height below this: a plate seen edge-on
FIN_SHARE = 0.03      # of the object's area, at most
FIN_INSET_PX = 8.0    # this far inside the object's outline, at least


def _fin_like(f: Face, outline: Polygon, object_px: int) -> bool:
    """A face F13 named as a wall that is really a plate seen edge-on: narrow, small and
    away from the object's outline (the tote's fins came back as "inner wall" on one call
    and "partition" on another). The tray's own walls touch the outline or are large."""
    if "wall" not in f.label.lower():  # floors between fins and rim slivers are narrow too
        return False
    x0, y0, x1, y1 = f.polygon.bounds
    return ((x1 - x0) < FIN_ASPECT * (y1 - y0) and f.area < FIN_SHARE * object_px
            and f.polygon.distance(outline.exterior) > FIN_INSET_PX)


def propose(d: Drawing, tf: cam_mod.TrayFit, mirror: str | None = None) -> Recipe:
    cam, bx = tf.camera, tf.box
    obj = d.object_mask()
    ys, xs = np.nonzero(obj)
    outline = MultiPoint(np.stack([xs, ys], 1)[:: max(1, len(xs) // 4000)]).convex_hull
    object_px = int(obj.sum())
    plates: list[PlateSpec] = []
    across: dict[str, PlateSpec] = {}
    holes = hole_faces(d)
    hole_ids = {id(f) for f, _ in holes}
    host_of: dict[int, PlateSpec] = {}   # id(face) -> the plate built from it
    unknown, tray_labels = [], []
    for f in d.faces:
        if id(f) in hole_ids:
            continue
        k = kind(f.label)
        if k == "tray" and _fin_like(f, outline, object_px):
            k = "plate"
        if k in ("unknown", "hole") or f.label.startswith("component"):
            unknown.append(f.label)
        elif k == "tray":
            tray_labels.append(f.label)
        elif k == "plate":
            x0, y0, x1, y1 = f.polygon.bounds
            if (x1 - x0) >= 0.6 * (y1 - y0):            # seen face-on: stands across the tray
                if f.label not in across:
                    across[f.label] = PlateSpec(f.label, "xz", [], 0.0, (-bx.W / 3, bx.W / 3),
                                                shoulder=0.6 * bx.H)
                across[f.label].faces.append(f.polygon)
                host_of[id(f)] = across[f.label]
            else:                                        # seen edge-on: stands front to back
                c = np.array([[f.polygon.centroid.x, f.polygon.centroid.y]])
                x = float(np.mean([cam_mod.lift(cam, c, (0, 1, 0), y)[0, 0] for y in (0.0, -bx.W / 4)]))
                plates.append(PlateSpec(f.label, "yz", [f.polygon], x, (x - 0.1, x + 0.1),
                                        mirror_y=mirror == "y", mirror_x=mirror == "x"))
                host_of[id(f)] = plates[-1]
    plates = list(across.values()) + plates
    for h, host_face in holes:
        host = host_of.get(id(host_face)) if host_face is not None else None
        if host is None:  # named a hole, host unknown: the plate standing across it
            c = h.polygon.centroid
            hosts = [p for p in plates if p.plane == "xz"]
            host = next((p for p in hosts if any(fp.buffer(5).contains(c) for fp in p.faces)), None)
        if host is None:
            unknown.append(h.label)
            continue
        host.holes.append((h.label, h.polygon))
    names, aliases = _tray_names(d, tf, sorted(set(tray_labels)))
    return Recipe(tf, plates, sorted(set(unknown) - set(tray_labels) - {p.label for p in plates}
                                     - {lab for p in plates for lab, _ in p.holes}), names, aliases)


def _lift_poly(cam, poly: Polygon, plane: str, offset: float) -> Polygon:
    pts = np.asarray(poly.exterior.coords)
    if plane == "xz":
        p3 = cam_mod.lift(cam, pts, (0, 1, 0), offset)
        uv = p3[:, [0, 2]]
    else:
        p3 = cam_mod.lift(cam, pts, (1, 0, 0), offset)
        uv = p3[:, [1, 2]]
    if not np.isfinite(uv).all():
        return Polygon()
    return Polygon(uv).buffer(0)


def _swept_down(p: Polygon) -> Polygon:
    """p together with everything straight below it, down to Z = 0: the drawing hides a
    plate's foot behind the walls in front of it."""
    if p.is_empty:
        return p
    c = np.asarray(p.exterior.coords)
    quads = [Polygon([a, b, (b[0], 0.0), (a[0], 0.0)]).buffer(0) for a, b in zip(c[:-1], c[1:])
             if abs(a[0] - b[0]) > 1e-9]
    out = unary_union([p] + quads)
    out = out.intersection(box(-10, 0, 10, 10))
    if out.geom_type != "Polygon":
        out = max(getattr(out, "geoms", [out]), key=lambda g: g.area)
    return out


def _largest_polygon(g) -> Polygon:
    """The biggest polygon in whatever a shapely operation returned (a clip can leave a
    line, a point, or several pieces)."""
    if g.geom_type == "Polygon":
        return g
    polys = [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon"]
    return max(polys, key=lambda x: x.area) if polys else Polygon()


def _outline(poly) -> list[tuple[float, float]]:
    return [tuple(map(float, q)) for q in np.asarray(poly.simplify(0.002).exterior.coords)[:-1]]


def realize(r: Recipe, offsets: list[float], shoulders: list[float]) -> parts.PartProgram:
    cam, bx = r.tray.camera, r.tray.box
    tray = parts.Tray(W=bx.W, H=bx.H, inset=bx.inset,
                      **{f"{role}_label": name for role, name in r.tray_names.items()})
    # a front-to-back plate stops at a divider standing across the tray, on its own side
    dividers = [off for p, off in zip(r.plates, offsets) if p.plane == "xz"]
    placed: list[tuple[float, float]] = []  # (x, side) of every yz plate, mirrored copies included
    out = []
    for p, off, sh in zip(r.plates, offsets, shoulders):
        shape = unary_union([_swept_down(_lift_poly(cam, fp, p.plane, off)) for fp in p.faces])
        if p.plane == "yz" and dividers and not shape.is_empty:
            front = shape.centroid.x < dividers[0]
            shape = shape.intersection(box(-10, -10, dividers[0], 10) if front else box(dividers[0], -10, 10, 10))
            side = -1.0 if front else 1.0
            # a mirrored copy of an earlier plate already stands here: this face is that copy
            if any(abs(x - off) < 0.03 and s == side for x, s in placed):
                continue
            placed.append((off, side))
            if p.mirror_y:
                placed.append((off, -side))
            if p.mirror_x:
                placed += [(-off, side)] + ([(-off, -side)] if p.mirror_y else [])
        if p.plane == "xz" and sh > 0.01:
            shape = shape.union(box(-bx.L / 2, 0, bx.L / 2, sh))
        shape = _largest_polygon(shape)
        if shape.is_empty or shape.area < 1e-5:
            continue
        hs = []
        for lab, hp in p.holes:
            hl = _lift_poly(cam, hp, p.plane, off - tray.wall / 2)
            if not hl.is_empty and shape.contains(hl.representative_point()):
                hs.append(parts.Hole(outline=_outline(hl), label=lab))
        out.append(parts.Plate(label=p.label, plane=p.plane, offset=off, outline=_outline(shape),
                               holes=hs, mirror_x=p.mirror_x, mirror_y=p.mirror_y))
    return parts.PartProgram(tray=tray, plates=out)


@dataclass
class Target:
    size: tuple[int, int]
    labels: dict[str, np.ndarray]
    edge_dist: np.ndarray
    edges: np.ndarray


def target(d: Drawing, r: Recipe | None = None, scale: float = FIT_SCALE) -> Target:
    """F13's drawing as the fit compares against it: per model label the union of F13's
    faces scored as it (aliases merged, labels placed nowhere left out), and F13's edges."""
    step = round(1 / scale)
    ids = np.full(d.size[::-1], -1, np.int32)
    for f in d.faces:
        ids[f.mask] = f.id
    ids = ids[::step, ::step]
    labs: dict[str, np.ndarray] = {}
    skip = set(r.unknown) if r else set()
    for lab in d.labels():
        if lab in skip:
            continue
        name = r.aliases.get(lab, lab) if r else lab
        m = d.label_mask(lab)[::step, ::step]
        labs[name] = labs[name] | m if name in labs else m
    e = render.edges(ids)
    return Target((ids.shape[1], ids.shape[0]), labs, render.edge_distance(e), e)


@dataclass
class Score:
    cost: float
    ious: dict[str, float]
    edge_model: float          # mean capped px from the model's edges to F13's
    edge_drawing: float        # and from F13's edges to the model's
    areas: dict[str, int] = field(default_factory=dict)  # F13's pixels per label

    @property
    def mean_iou(self) -> float:
        return float(np.mean(list(self.ious.values()))) if self.ious else 0.0

    @property
    def weighted_iou(self) -> float:
        """IoU weighted by each label's area: a fin a few pixels wide loses most of its IoU
        to a one-pixel shift, so the plain mean understates a good fit."""
        total = sum(self.areas.get(k, 0) for k in self.ious)
        return float(sum(self.areas.get(k, 0) * v for k, v in self.ious.items()) / total) if total else 0.0


def score(prog: parts.PartProgram, cam, t: Target, scale: float = FIT_SCALE) -> Score:
    try:
        b = parts.build(prog)
    except Exception:  # noqa: BLE001 - a degenerate program scores worst
        return Score(10.0, {}, EDGE_CAP_PX, EDGE_CAP_PX)
    lab, srf = render.maps(b, cam, t.size, scale)
    ious = render.label_ious(lab, b.labels, t.labels)
    me = render.edges(srf)
    em = render.chamfer(me, t.edge_dist, EDGE_CAP_PX)
    ed = render.chamfer(t.edges, render.edge_distance(me), EDGE_CAP_PX)
    cost = (1 - float(np.mean(list(ious.values())))) + EDGE_WEIGHT * (em + ed) / (2 * EDGE_CAP_PX)
    return Score(cost, ious, em, ed, {k: int(v.sum()) for k, v in t.labels.items()})


@dataclass
class Fitted:
    program: parts.PartProgram
    score: Score
    offsets: list[float]
    shoulders: list[float]
    evaluations: int


def fit(d: Drawing, r: Recipe, passes: int = 2) -> Fitted:
    cam = r.tray.camera
    t = target(d, r)
    offsets = [p.offset for p in r.plates]
    shoulders = [p.shoulder for p in r.plates]
    n = [0]

    def cost_with(i: int, off: float, sh: float) -> float:
        o, s = list(offsets), list(shoulders)
        o[i], s[i] = off, sh
        n[0] += 1
        return score(realize(r, o, s), cam, t).cost

    H = r.tray.box.H
    for _ in range(passes):
        for i, p in enumerate(r.plates):
            if p.plane == "xz":  # where it stands and how high its shoulders reach
                best = None
                for sh0 in (0.0, 0.5 * H, 1.0 * H):
                    res = minimize(lambda x: cost_with(i, x[0], x[1]), [offsets[i], sh0], method="Powell",
                                   bounds=[p.bounds, (0.0, 1.3 * H)],
                                   options={"xtol": 1e-3, "ftol": 1e-4, "maxfev": 80})
                    if best is None or res.fun < best.fun:
                        best = res
                offsets[i], shoulders[i] = float(best.x[0]), float(best.x[1])
            else:
                res = minimize_scalar(lambda x: cost_with(i, x, 0.0), bounds=p.bounds, method="bounded",
                                      options={"xatol": 2e-3, "maxiter": 30})
                offsets[i] = float(res.x)
    prog = realize(r, offsets, shoulders)
    return Fitted(prog, score(prog, cam, t), offsets, shoulders, n[0])
