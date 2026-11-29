"""F13's labelled drawing -> its faces.

A labelled drawing of a photo comes back as one component per visible face, each named by
a comment (<g id="component-3"><g><!--inner wall--><path fill="#b3b4ad" .../></g></g>),
followed by the annotation groups (leader lines, dots, <text>) outside any component. So
the drawing is already a face segmentation with part names: this module reads it.

Every component is kept, whatever its name. silhouette.NOT_OBJECT would drop "compartment
floor", which here is part of the object.
"""
from __future__ import annotations

import copy
import io
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

import numpy as np
import resvg_py
from PIL import Image
from shapely.geometry import Polygon
from skimage import measure

from .silhouette import SVG_NS, _components, _local, _style_get

FACE_PX = 1024  # long side of the pixel frame every face lives in


@dataclass
class Face:
    id: int                 # data-component-id
    label: str              # the component's comment, e.g. "inner wall"
    fill: str | None        # the face's own colour: shading, a hint at its direction
    mask: np.ndarray        # bool, the whole frame
    polygon: Polygon        # outline in frame pixels (x right, y down), holes included

    @property
    def area(self) -> int:
        return int(self.mask.sum())


@dataclass
class Drawing:
    faces: list[Face]
    size: tuple[int, int]               # frame (width, height) in px
    view_box: tuple[float, float, float, float]
    scale: float                        # frame px per SVG unit

    def labels(self) -> Counter:
        return Counter(f.label for f in self.faces)

    def label_mask(self, label: str) -> np.ndarray:
        """The union of every face with this label."""
        out = np.zeros(self.size[::-1], bool)
        for f in self.faces:
            if f.label == label:
                out |= f.mask
        return out

    def label_map(self) -> tuple[np.ndarray, list[str]]:
        """Per pixel the index into the returned label list, -1 for background."""
        names = sorted(self.labels())
        out = np.full(self.size[::-1], -1, np.int16)
        for f in self.faces:
            out[f.mask] = names.index(f.label)
        return out, names

    def object_mask(self) -> np.ndarray:
        out = np.zeros(self.size[::-1], bool)
        for f in self.faces:
            out |= f.mask
        return out


def _parse(svg: str) -> ET.Element:
    return ET.fromstring(svg, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))


def _view_box(root: ET.Element) -> tuple[float, float, float, float]:
    vb = [float(x) for x in re.split(r"[ ,]+", (root.get("viewBox") or "").strip()) if x]
    if len(vb) == 4:
        return tuple(vb)
    return 0.0, 0.0, float(root.get("width") or 1024), float(root.get("height") or 1024)


def _fill(g: ET.Element) -> str | None:
    for el in g.iter():
        if el.tag is not ET.Comment and _local(el.tag) in ("path", "polygon", "rect", "circle", "ellipse"):
            f = _style_get(el, "fill")
            if f and f != "none":
                return f
    return None


def _black(g: ET.Element) -> ET.Element:
    g = copy.deepcopy(g)
    for el in g.iter():
        if el.tag is ET.Comment:
            continue
        el.attrib.pop("style", None)
        for prop in ("opacity", "fill-opacity", "filter", "mask", "clip-path"):
            el.attrib.pop(prop, None)
        if el.get("fill") not in (None, "none"):
            el.set("fill", "#000")
        if el.get("stroke") not in (None, "none"):
            el.set("stroke", "#000")
    return g


def _render(g: ET.Element, vb, size) -> np.ndarray:
    svg = (f'<svg xmlns="{SVG_NS}" width="{size[0]}" height="{size[1]}" '
           f'viewBox="{vb[0]} {vb[1]} {vb[2]} {vb[3]}">{ET.tostring(g, encoding="unicode")}</svg>')
    png = bytes(resvg_py.svg_to_bytes(svg_string=svg, background="#ffffff", width=size[0]))
    return np.asarray(Image.open(io.BytesIO(png)).convert("L")) < 128


def _polygon(mask: np.ndarray, tol: float = 1.0) -> Polygon:
    """The mask's outline as a polygon: the largest outer ring and the holes inside it."""
    rings = []
    for c in measure.find_contours(np.pad(mask, 1).astype(float), 0.5):
        c = measure.approximate_polygon(c, tol)[:, ::-1] - 1  # (row, col) -> (x, y), undo pad
        if len(c) >= 4:
            rings.append(Polygon(c).buffer(0))
    if not rings:
        return Polygon()
    rings.sort(key=lambda p: p.area, reverse=True)
    outer = rings[0]
    for r in rings[1:]:
        if outer.contains(r.representative_point()):
            outer = outer.difference(r)
    return outer if isinstance(outer, Polygon) else max(outer.geoms, key=lambda p: p.area)


def read(svg: str, long_side: int = FACE_PX) -> Drawing:
    root = _parse(svg)
    vb = _view_box(root)
    scale = long_side / max(vb[2], vb[3])
    size = (round(vb[2] * scale), round(vb[3] * scale))
    faces = []
    for g, name in _components(root):
        mask = _render(_black(g), vb, size)
        if not mask.any():
            continue
        faces.append(Face(int(g.get("data-component-id") or len(faces) + 1), name.strip(),
                          _fill(g), mask, _polygon(mask)))
    return Drawing(faces, size, vb, scale)


def debug_png(d: Drawing) -> bytes:
    """Each face filled with its own F13 colour and outlined, for checking by eye."""
    from PIL import ImageDraw
    img = Image.new("RGB", d.size, "white")
    draw = ImageDraw.Draw(img)
    for f in d.faces:
        if f.polygon.is_empty:
            continue
        pts = [tuple(p) for p in np.asarray(f.polygon.exterior.coords)]
        draw.polygon(pts, fill=f.fill or "#cccccc", outline="#d0021b")
        for ring in f.polygon.interiors:  # a face's holes (a handle's opening) stay open
            draw.polygon([tuple(p) for p in np.asarray(ring.coords)], fill="white", outline="#d0021b")
        c = f.polygon.representative_point()
        draw.text((c.x, c.y), f"{f.id} {f.label}", fill="#000")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
