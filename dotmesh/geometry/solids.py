"""2D geometry -> watertight solids (manifold3d). Z up, millimetres, base at Z = 0."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from manifold3d import CrossSection, FillRule, Manifold
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

from ..spec import Interior

SEGMENTS = 128


@dataclass
class Solid:
    manifold: Manifold
    notes: list[str] = field(default_factory=list)


def _contours(geom) -> list[np.ndarray]:
    """Shapely polygon(s) -> contour list for an even-odd CrossSection."""
    polys = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    out = []
    for p in polys:
        if p.is_empty:
            continue
        out.append(np.asarray(p.exterior.coords)[:-1])
        out += [np.asarray(i.coords)[:-1] for i in p.interiors]
    return out


def _clean(geom):
    geom = geom.buffer(0)
    if isinstance(geom, Polygon) or isinstance(geom, MultiPolygon):
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
    return MultiPolygon(polys) if polys else Polygon()


def _hollow_2d(section, H: float, interior: Interior, notes: list[str]):
    """Subtract the cavity from a full (two-sided) section polygon in the (x, z) plane."""
    wall = float(interior.wall_mm or 0)
    if interior.type != "hollow" or wall <= 0:
        return section
    # An open end is made by extending the outer shape past that end before offsetting
    # inward: the cavity then runs out through the end, and the wall keeps its thickness
    # everywhere, including through a flared lip (cutting a straight shaft through the top
    # would sever a lip that is wider than the neck below it).
    eps = max(0.01 * H, 0.2)
    grown = [section]
    minx, _, maxx, _ = section.bounds
    if interior.open_top:
        top = section.intersection(box(minx - 1, H - eps, maxx + 1, H + 1))
        if not top.is_empty:
            x0, _, x1, _ = top.bounds
            grown.append(box(x0, H - eps, x1, H + 3 * wall))
    if interior.open_bottom:
        bot = section.intersection(box(minx - 1, -1, maxx + 1, eps))
        if not bot.is_empty:
            x0, _, x1, _ = bot.bounds
            grown.append(box(x0, -3 * wall, x1, eps))
    cavity = unary_union(grown).buffer(-wall, join_style="mitre")
    if cavity.is_empty:
        notes.append(f"hollow skipped: walls of {wall} mm leave no cavity")
        return section
    if isinstance(cavity, MultiPolygon):  # e.g. a narrow neck pinched the cavity apart
        cavity = max(cavity.geoms, key=lambda g: g.area)
        notes.append("cavity pinched apart at a narrow neck; kept the largest part")
    return _clean(section.difference(cavity))


def revolve(z: np.ndarray, r: np.ndarray, interior: Interior) -> Solid:
    """Revolve the radius profile r(z) about Z. The cavity is an inward offset of the
    section, so walls follow the outside shape."""
    notes: list[str] = []
    H = float(z[-1])
    r = np.maximum(r, 0)
    right = np.column_stack([r, z])
    left = np.column_stack([-r[::-1], z[::-1]])
    section = _clean(Polygon(np.vstack([right, left])))
    section = _hollow_2d(section, H, interior, notes)
    half = _clean(section.intersection(box(0, -1, float(r.max()) + 1, H + 1)))
    # fewer profile points -> far fewer triangles after revolving, no visible loss
    half = _clean(half.simplify(max(0.05, H / 1500), preserve_topology=True))
    cs = CrossSection(_contours(half), FillRule.EvenOdd)
    m = Manifold.revolve(cs, circular_segments=SEGMENTS)
    return Solid(m, notes)


def extrude(contours_mm: list[np.ndarray], H: float, interior: Interior) -> Solid:
    """Extrude a footprint (even-odd contours, mm) from Z = 0 to H. Hollow: the footprint
    is offset inward by the wall, with a floor and/or lid unless open."""
    notes: list[str] = []
    cs = CrossSection(contours_mm, FillRule.EvenOdd)
    m = Manifold.extrude(cs, H)
    wall = float(interior.wall_mm or 0)
    if interior.type == "hollow" and wall > 0:
        inner = cs.offset(-wall)
        if inner.area() <= 0:
            notes.append(f"hollow skipped: walls of {wall} mm leave no cavity")
        else:
            z0 = -1.0 if interior.open_bottom else wall
            z1 = H + 1.0 if interior.open_top else H - wall
            if z1 > z0:
                m = m - Manifold.extrude(inner, z1 - z0).translate((0, 0, z0))
    return Solid(m, notes)
