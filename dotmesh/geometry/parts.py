"""A part program -> a solid made of parts, with every triangle knowing its F13 label.

The program is what the labelled drawing implies: an open tapered tray, flat plates
standing in it (partitions, a handle, a divider), and holes cut through plates. Plates are
given for one side and mirrored. Units are the camera's (tray top length L = 1); the
caller scales to millimetres.

Frame: X across the front, +Y to the back, Z up, base at Z = 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType
from pydantic import BaseModel, Field

Pt = tuple[float, float]


class Tray(BaseModel):
    L: float = 1.0
    W: float
    H: float
    inset: float = 0.0          # bottom smaller than top by this on every side
    wall: float = 0.01
    floor: float = 0.01
    corner_r: float = 0.02
    exterior_label: str = "exterior wall"
    inner_label: str = "inner wall"
    floor_label: str = "compartment floor"


class Hole(BaseModel):
    outline: list[Pt]           # in the plate's (u, z) coordinates
    label: str | None = None    # F13's name for what is seen through it ("handle cutout")


class Plate(BaseModel):
    label: str
    plane: Literal["xz", "yz"]  # xz: runs along X at Y = offset; yz: runs along Y at X = offset
    offset: float
    outline: list[Pt]           # (u, z): u is X for an xz plate, Y for a yz plate
    thickness: float = 0.01
    holes: list[Hole] = []
    mirror_x: bool = False      # also build the copy at -X
    mirror_y: bool = False      # also build the copy at -Y


class PartProgram(BaseModel):
    tray: Tray
    plates: list[Plate] = Field(default_factory=list)


@dataclass
class Built:
    solid: Manifold
    triangles: np.ndarray       # (T, 3, 3) world coordinates
    tri_label: np.ndarray       # (T,) index into labels
    labels: list[str]
    tri_piece: np.ndarray       # (T,) 0 tray outside, 1 tray inside, 2+ the plates in build order
    extra: list[tuple[np.ndarray, str]]  # see-through surfaces (a hole's opening), for rendering only


def _half(tr: Tray, z: float, shrink: float) -> tuple[float, float]:
    """Half length and half width of the tray's outside at height z, shrunk by `shrink`."""
    k = tr.inset * (1 - z / tr.H)
    return tr.L / 2 - k - shrink, tr.W / 2 - k - shrink


def _rounded(hx: float, hy: float, r: float) -> CrossSection:
    r = max(0.0, min(r, hx * 0.9, hy * 0.9))
    base = CrossSection.square((2 * (hx - r), 2 * (hy - r)), center=True)
    return base.offset(r, JoinType.Round, circular_segments=24) if r > 0 else base


def _tapered(tr: Tray, z0: float, z1: float, shrink: float) -> Manifold:
    hx0, hy0 = _half(tr, z0, shrink)
    hx1, hy1 = _half(tr, z1, shrink)
    r = max(tr.corner_r - shrink, 0.002)
    m = Manifold.extrude(_rounded(hx0, hy0, r), z1 - z0, scale_top=(hx1 / hx0, hy1 / hy0))
    return m.translate((0, 0, z0))


def _section(outline: list[Pt]) -> CrossSection:
    """A polygon as a cross-section, whichever way it winds (manifold reads a clockwise
    outline as empty)."""
    a = np.asarray(outline, float)
    x, y = a[:, 0], a[:, 1]
    if np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) < 0:
        a = a[::-1]
    return CrossSection([a])


def _plate(p: Plate) -> Manifold:
    cs = _section(p.outline)
    for h in p.holes:
        cs = cs - _section(h.outline)
    m = Manifold.extrude(cs, p.thickness)  # section (u, z) at height e in [0, t]
    o = p.offset - p.thickness / 2
    if p.plane == "xz":   # (u, z, e) -> (u, o + e, z)
        M = [[1, 0, 0, 0], [0, 0, 1, o], [0, 1, 0, 0]]
    else:                 # (u, z, e) -> (o + e, u, z)
        M = [[0, 0, 1, o], [1, 0, 0, 0], [0, 1, 0, 0]]
    return m.transform(np.array(M, float))


def _hole_surface(p: Plate, h: Hole, x_sign: float, y_sign: float) -> np.ndarray:
    """The hole's opening as triangles on the plate's front face (a fan; holes are convex enough)."""
    uv = np.asarray(h.outline, float)
    c = uv.mean(axis=0)
    o = p.offset - p.thickness / 2
    if p.plane == "xz":
        pts = np.stack([uv[:, 0], np.full(len(uv), o), uv[:, 1]], 1)
        cen = np.array([c[0], o, c[1]])
    else:
        pts = np.stack([np.full(len(uv), o), uv[:, 0], uv[:, 1]], 1)
        cen = np.array([o, c[0], c[1]])
    tris = np.stack([np.repeat(cen[None], len(pts), 0), pts, np.roll(pts, -1, 0)], 1)
    return tris * np.array([x_sign, y_sign, 1.0])


def build(prog: PartProgram) -> Built:
    tr = prog.tray
    outer = _tapered(tr, 0.0, tr.H, 0.0).as_original()
    cavity = _tapered(tr, tr.floor, tr.H + 0.05, tr.wall).as_original()
    tray = outer - cavity
    # plates stop half a wall into the tray's walls, so they fuse with them
    room = _tapered(tr, 0.0, 4 * tr.H, tr.wall / 2)

    labels = [tr.exterior_label, tr.inner_label, tr.floor_label, "rim", "bottom"]
    owner: dict[int, str] = {}  # original id -> plate label
    piece_of: dict[int, int] = {outer.original_id(): 0, cavity.original_id(): 1}
    pieces, extra = [tray], []
    for p in prog.plates:
        base = _plate(p)
        variants = [(base, 1.0, 1.0)]
        if p.mirror_x:
            variants += [(v.mirror((1, 0, 0)), -sx, sy) for v, sx, sy in variants]
        if p.mirror_y:
            variants += [(v.mirror((0, 1, 0)), sx, -sy) for v, sx, sy in variants]
        for v, sx, sy in variants:
            v = (v ^ room).as_original()
            owner[v.original_id()] = p.label
            piece_of[v.original_id()] = len(piece_of)
            pieces.append(v)
            for h in p.holes:
                if h.label:
                    extra.append((_hole_surface(p, h, sx, sy), h.label))
        if p.label not in labels:
            labels.append(p.label)
    for _, lab in extra:
        if lab not in labels:
            labels.append(lab)
    solid = Manifold.batch_boolean(pieces, OpType.Add)

    mesh = solid.to_mesh()
    vp = np.asarray(mesh.vert_properties)[:, :3]
    tv = np.asarray(mesh.tri_verts)
    tris = vp[tv]
    run_index = np.asarray(mesh.run_index)
    run_ids = np.asarray(mesh.run_original_id)
    tri_label = np.zeros(len(tv), np.int16)
    tri_piece = np.zeros(len(tv), np.int16)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    zc = tris[:, :, 2].mean(axis=1)
    for k, oid in enumerate(run_ids):
        a, b = int(run_index[k]) // 3, int(run_index[k + 1]) // 3
        sl = slice(a, b)
        if oid == outer.original_id():
            lab = np.where(n[sl, 2] < -0.9, labels.index("bottom"),
                           np.where((n[sl, 2] > 0.9) & (zc[sl] > tr.H - 1e-6), labels.index("rim"),
                                    labels.index(tr.exterior_label)))
        elif oid == cavity.original_id():
            # the cavity's triangles face inwards on the tray: its floor points up
            lab = np.where(n[sl, 2] > 0.9, labels.index(tr.floor_label), labels.index(tr.inner_label))
        else:
            lab = labels.index(owner.get(int(oid), tr.inner_label))
        tri_label[sl] = lab
        tri_piece[sl] = piece_of.get(int(oid), 0)
    return Built(solid, tris, tri_label, labels, tri_piece, extra)
