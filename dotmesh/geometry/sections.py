"""A stack of horizontal cross-sections -> watertight solid (manifold3d).

The Gemini route describes an object as sections from its base to its top instead of as
drawn views: each section is a height and a few regions, each region a superellipse (or a
polygon for outlines no superellipse fits). Between two neighbouring sections, matching
superellipses are lofted as the convex hull of their two outlines; anything else (a
polygon, a change in the number of regions where a leg meets a seat) is extruded straight
up from the lower section. The pieces are unioned, so the solid is watertight whatever the
sections say.

Frame as everywhere else: millimetres, Z up, base at Z = 0, X across the front, +Y the back.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
from manifold3d import CrossSection, FillRule, Manifold, OpType
from pydantic import BaseModel, Field, field_validator

from ..spec import Interior
from .solids import Solid

RING_POINTS = 72
N_MIN, N_MAX = 1.0, 12.0


class Region(BaseModel):
    kind: Literal["superellipse", "polygon"] = "superellipse"
    cx: float = 0.0
    cy: float = 0.0
    w: float = 0.0          # full width along X before rotation, mm
    d: float = 0.0          # full depth along Y before rotation, mm
    n: float = 2.0          # 1 diamond, 2 ellipse, 4 rounded box, 10+ nearly a box
    rot_deg: float = 0.0    # counter-clockwise seen from above
    points: list[tuple[float, float]] = []

    @field_validator("n", mode="before")
    @classmethod
    def _clamp_n(cls, v):  # below 1 the outline turns concave and the hull loft would fill it
        try:
            return min(N_MAX, max(N_MIN, float(v)))
        except (TypeError, ValueError):
            return 2.0

    @property
    def usable(self) -> bool:
        if self.kind == "polygon":
            return len(self.points) >= 3 and abs(_area(np.asarray(self.points, float))) > 1e-6
        return self.w > 0 and self.d > 0

    def ring(self) -> np.ndarray:
        """Outline as (k, 2) mm, counter-clockwise."""
        if self.kind == "polygon":
            p = np.asarray(self.points, float)
            return p if _area(p) > 0 else p[::-1]
        t = np.linspace(0, 2 * np.pi, RING_POINTS, endpoint=False)
        e = 2.0 / self.n
        c, s = np.cos(t), np.sin(t)
        x = np.sign(c) * np.abs(c) ** e * self.w / 2
        y = np.sign(s) * np.abs(s) ** e * self.d / 2
        a = math.radians(self.rot_deg)
        return np.column_stack([self.cx + x * math.cos(a) - y * math.sin(a),
                                self.cy + x * math.sin(a) + y * math.cos(a)])

    def scaled(self, k: float) -> "Region":
        return self.model_copy(update={"cx": self.cx * k, "cy": self.cy * k, "w": self.w * k, "d": self.d * k,
                                       "points": [(x * k, y * k) for x, y in self.points]})

    def inset(self, wall: float) -> "Region | None":
        """The region shrunk by a wall on every side (superellipses only; None if nothing is left)."""
        if self.kind != "superellipse":
            return None
        w, d = self.w - 2 * wall, self.d - 2 * wall
        return self.model_copy(update={"w": w, "d": d}) if w > 0 and d > 0 else None


class Section(BaseModel):
    z: float
    regions: list[Region] = []


class SectionStack(BaseModel):
    sections: list[Section] = Field(min_length=2)
    notes: str = ""


def _area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def normalise(stack: SectionStack, H: float) -> tuple[list[Section], list[str]]:
    """Sections sorted by height, unusable regions dropped, and everything scaled uniformly
    so the top is at H (the planned height every route shares). Proportions stay Gemini's."""
    notes: list[str] = []
    secs = sorted((Section(z=s.z, regions=[r for r in s.regions if r.usable]) for s in stack.sections),
                  key=lambda s: s.z)
    dropped = sum(len(s.regions) for s in stack.sections) - sum(len(s.regions) for s in secs)
    if dropped:
        notes.append(f"{dropped} region(s) without a size dropped")
    while secs and not secs[-1].regions:  # an empty top would leave the last solid section hanging
        secs.pop()
    z0 = secs[0].z if secs else 0.0
    if len(secs) < 2 or secs[-1].z - z0 <= 0:
        raise ValueError("the sections do not span any height")
    k = H / (secs[-1].z - z0)
    if abs(k - 1) > 0.01:
        notes.append(f"sections scaled by {k:.3f} so the top is at the planned {H:g} mm")
    out = [Section(z=(s.z - z0) * k, regions=[r.scaled(k) for r in s.regions]) for s in secs]
    return out, notes


def _cs(regions: list[Region]) -> CrossSection:
    return CrossSection([r.ring() for r in regions], FillRule.Positive) if regions else CrossSection()


def _prism(regions: list[Region], z0: float, z1: float) -> Manifold:
    cs = _cs(regions)
    if cs.is_empty() or z1 <= z0:
        return Manifold()
    return Manifold.extrude(cs, z1 - z0).translate((0, 0, z0))


def _loft(a: Region, b: Region, z0: float, z1: float) -> Manifold:
    ra, rb = a.ring(), b.ring()
    pts = np.vstack([np.column_stack([ra, np.full(len(ra), z0)]), np.column_stack([rb, np.full(len(rb), z1)])])
    return Manifold.hull_points(pts.astype(float))


def _segments(secs: list[Section]) -> tuple[list[Manifold], int, int]:
    parts: list[Manifold] = []
    lofted = stepped = 0
    for lo, hi in zip(secs, secs[1:]):
        if hi.z <= lo.z:
            continue
        pair = (len(lo.regions) == len(hi.regions)
                and all(r.kind == "superellipse" for r in lo.regions + hi.regions))
        if pair:
            parts += [_loft(a, b, lo.z, hi.z) for a, b in zip(lo.regions, hi.regions)]
            lofted += 1
        else:
            parts.append(_prism(lo.regions, lo.z, hi.z))
            stepped += 1
    return [p for p in parts if not p.is_empty()], lofted, stepped


def _union(parts: list[Manifold]) -> Manifold:
    if not parts:
        return Manifold()
    return Manifold.batch_boolean(parts, OpType.Add) if len(parts) > 1 else parts[0]


def _cavity(secs: list[Section], interior: Interior, H: float) -> tuple[Manifold, str | None]:
    wall = float(interior.wall_mm or 0)
    if interior.type != "hollow" or wall <= 0:
        return Manifold(), None
    inner = []
    for s in secs:
        regs = [r.inset(wall) for r in s.regions]
        inner.append(Section(z=s.z, regions=[r for r in regs if r is not None]))
    while inner and not inner[-1].regions:
        inner.pop()
    while inner and not inner[0].regions:
        inner.pop(0)
    if len(inner) < 2:
        return Manifold(), f"hollow skipped: walls of {wall} mm leave no cavity"
    parts, _, _ = _segments(inner)
    # run the cavity out through an open end, then cut floor and lid as exact planes
    if interior.open_top:
        parts.append(_prism(inner[-1].regions, inner[-1].z, H + 3 * wall))
    if interior.open_bottom:
        parts.append(_prism(inner[0].regions, -3 * wall, inner[0].z))
    cav = _union(parts)
    z0 = -4 * wall if interior.open_bottom else wall
    z1 = H + 4 * wall if interior.open_top else H - wall
    big = 1e4
    slab = Manifold.cube((big, big, z1 - z0)).translate((-big / 2, -big / 2, z0))
    return cav ^ slab, None


def build(stack: SectionStack, H: float, interior: Interior) -> Solid:
    secs, notes = normalise(stack, H)
    parts, lofted, stepped = _segments(secs)
    solid = _union(parts)
    if solid.is_empty():
        raise ValueError("the sections make no solid")
    notes.append(f"{len(secs)} sections: {lofted} spans lofted, {stepped} extruded straight up")
    cav, note = _cavity(secs, interior, H)
    if note:
        notes.append(note)
    if not cav.is_empty():
        solid = solid - cav
    parts_left = solid.decompose()
    if len(parts_left) > 1:  # floating bits where Gemini's regions do not touch
        total = sum(p.volume() for p in parts_left)
        keep = [p for p in parts_left if p.volume() >= 0.02 * total]
        if len(keep) < len(parts_left):
            notes.append(f"dropped {len(parts_left) - len(keep)} small floating piece(s)")
        solid = Manifold.compose(keep)
    x0, y0, z0, x1, y1, _ = solid.bounding_box()
    solid = solid.translate((-(x0 + x1) / 2, -(y0 + y1) / 2, -z0))  # centred, standing on Z = 0
    return Solid(solid, notes)
