"""SVG drawing -> binary silhouette mask, plus the cheap gates G1-G4.

Espresso SVGs are flat filled paths grouped per part, each group named by a comment
(probe: <g id="component-1"><!--vase--><path .../>). So the silhouette is the union of
the part shapes, independent of colour: every shape is recoloured black and rendered.
Colour-distance thresholding is not used; it fails on white objects (the mug is #e7e7e7).
"""
from __future__ import annotations

import copy
import io
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np
import resvg_py
from PIL import Image
from scipy import ndimage
from skimage import morphology

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
SHAPES = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}

# Part names are matched against the comment that names each component. Paint on the
# object (a label, a highlight, a "top surface") is never dropped: recoloured black it is
# part of the outline, and dropping it either punches a hole or, for a step block whose top
# was named "top surface", throws away 84 % of the object.
#
# Not the object at all: dropped wherever it is.
NOT_OBJECT = re.compile(r"\b(shadow|reflection|ground|floor|background|backdrop|steam|smoke|sparkle|text)\b", re.I)
# The object's inside, seen through an opening. Dropped where it sticks out of the outline
# (a rim ellipse seen slightly from above). Where the object surrounds it, dropping it would
# punch a hole, and a hole in a view is a tunnel through the whole solid (the engine's
# "cylinder head cavity": two vertical tunnels), so it is kept, unless it is a real hole.
SEE_THROUGH = re.compile(r"\b(opening|mouth|interior|inside|cavity|hole|bore)\b", re.I)
THROUGH_HOLE = re.compile(r"\b(hole|bore)\b", re.I)
STICKS_OUT = 0.1        # a see-through part with more than this outside the rest's outline is at the edge
MAX_DROP_SHARE = 0.25   # see-through parts never take away more of the silhouette than this
DECIDE_PX = 512         # render size for the drop decisions
# Espresso stops at 200 parts (27 engine drawings had exactly 200, finish "stop"), so a
# drawing with that many is probably cut off.
PART_CAP = 200

LONG_SIDE_PX = 2048


@dataclass
class Silhouette:
    mask: np.ndarray            # bool, cropped tight to the object, row 0 = top
    full_mask: np.ndarray       # bool, whole canvas
    bbox_px: tuple[int, int, int, int]  # x0, y0, x1, y1 in full_mask
    aspect: float               # width / height of the crop
    parts: list[str]
    dropped: list[str]
    gates: dict = field(default_factory=dict)
    kept_back: list[str] = field(default_factory=list)  # see-through parts kept: dropping them punches a hole

    @property
    def passed(self) -> bool:
        return all(g["pass"] for g in self.gates.values())

    def failed(self) -> list[str]:
        return [k for k, g in self.gates.items() if not g["pass"]]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _style_get(el: ET.Element, prop: str) -> str | None:
    style = el.get("style") or ""
    m = re.search(rf"(?:^|;)\s*{prop}\s*:\s*([^;]+)", style)
    return m.group(1).strip() if m else el.get(prop)


def _num(v: str | None, default: float = 1.0) -> float:
    try:
        return float(v) if v is not None else default
    except ValueError:
        return default


def _part_name(g: ET.Element) -> str | None:
    for child in g.iter():
        if child.tag is ET.Comment and child.text:
            return child.text.strip()
    return None


def _components(root: ET.Element) -> list[tuple[ET.Element, str]]:
    return [(g, _part_name(g) or g.get("id") or "") for g in root.iter(f"{{{SVG_NS}}}g")
            if (g.get("id") or "").startswith("component")]


def _without(root: ET.Element, keep) -> str:
    """The black SVG with only the components keep(index) accepts."""
    r = copy.deepcopy(root)
    parent = {c: p for p in r.iter() for c in p}
    for i, (g, _) in enumerate(_components(r)):
        if not keep(i):
            parent[g].remove(g)
    return ET.tostring(r, encoding="unicode")


def _decide_mask(svg: str) -> np.ndarray:
    png = render_png(svg, long_side=DECIDE_PX, background="#ffffff")
    return close_seams(np.asarray(Image.open(io.BytesIO(png)).convert("L")) < 128)


def _decide_drops(root: ET.Element, through: bool) -> tuple[set[int], list[str]]:
    """Indices of the components to drop, and the names of see-through parts kept back."""
    comps = _components(root)
    drop = {i for i, (_, n) in enumerate(comps) if NOT_OBJECT.search(n)}
    see = [i for i, (_, n) in enumerate(comps) if i not in drop and SEE_THROUGH.search(n)]
    if not see:
        return drop, []
    rest = _decide_mask(_without(root, lambda i: i not in drop and i not in see))
    inside = ndimage.binary_fill_holes(rest)
    full = _decide_mask(_without(root, lambda i: i not in drop))
    out, kept_back = set(), []
    for i in see:
        name = comps[i][1]
        part = _decide_mask(_without(root, lambda j: j == i))
        outside = (part & ~inside).sum() / max(1, part.sum())
        if outside <= STICKS_OUT and not (through or THROUGH_HOLE.search(name)):
            kept_back.append(name)
        else:
            out.add(i)
    if out:
        kept = _decide_mask(_without(root, lambda i: i not in drop and i not in out))
        if (full & ~kept).sum() > MAX_DROP_SHARE * max(1, full.sum()):
            kept_back += [comps[i][1] for i in sorted(out)]  # too much of the object to be an opening
            out = set()
    return drop | out, kept_back


def _parse(svg: str) -> ET.Element:
    return ET.fromstring(svg, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))


def list_parts(svg: str) -> list[dict]:
    """The drawing's parts (Espresso's <g id="component-N"><!--name-->), in drawing order,
    with whether the rules below drop them by default (for the view editor)."""
    root = _parse(svg)
    try:
        black = _parse(prepare_svg(svg, name_rule=False)[0])
        drop, _ = _decide_drops(black, False)
    except Exception:  # noqa: BLE001 - listing never fails on a drawing the rules cannot judge
        drop = set()
    return [{"id": g.get("id"), "name": name, "dropped": i in drop}
            for i, (g, name) in enumerate(_components(root))]


def remove_parts(svg: str, ids: set[str]) -> tuple[str, list[str]]:
    """The drawing without the parts the user removed (colours kept, for showing it), and
    the removed parts' names."""
    root = _parse(svg)
    parent = {c: p for p in root.iter() for c in p}
    names = []
    for g in list(root.iter(f"{{{SVG_NS}}}g")):
        if (g.get("id") or "") in ids and g in parent:
            names.append(_part_name(g) or g.get("id"))
            parent[g].remove(g)
    return ET.tostring(root, encoding="unicode"), names


def rotate_svg(svg: str, degrees: int) -> str:
    """The drawing turned clockwise by a quarter turn, two or three (the view editor lets a
    face's drawing be turned): its content wrapped in a transform, the frame's width and
    height swapped for a quarter turn. Parts keep their ids and names."""
    deg = degrees % 360
    if deg == 0:
        return svg
    if deg not in (90, 180, 270):
        raise ValueError(f"a drawing turns by quarter turns, not {degrees} degrees")
    root = _parse(svg)
    vb = [float(v) for v in re.split(r"[ ,]+", (root.get("viewBox") or "").strip()) if v]
    x, y, w, h = vb if len(vb) == 4 else (0.0, 0.0, _num(root.get("width"), 1024), _num(root.get("height"), 1024))
    tx, ty = {90: (h, 0.0), 180: (w, h), 270: (0.0, w)}[deg]
    g = ET.Element(f"{{{SVG_NS}}}g", {"transform": f"translate({tx:g} {ty:g}) rotate({deg}) translate({-x:g} {-y:g})"})
    for child in list(root):
        root.remove(child)
        g.append(child)
    root.append(g)
    nw, nh = (h, w) if deg in (90, 270) else (w, h)
    root.set("viewBox", f"0 0 {nw:g} {nh:g}")
    if deg in (90, 270) and root.get("width") and root.get("height"):
        width, height = root.get("width"), root.get("height")
        root.set("width", height)
        root.set("height", width)
    return ET.tostring(root, encoding="unicode")


def prepare_svg(svg: str, through: bool = False, name_rule: bool = True
                ) -> tuple[str, list[str], list[str], tuple[float, float], list[str]]:
    """Return a black-on-transparent SVG of only the solid parts, the part names kept and
    dropped, the viewBox size, and the see-through parts kept because the object surrounds
    them. `through`: such a part is a real hole (the top view of a flat-sided object).
    name_rule=False keeps every part: the user chose which to remove (remove_parts) in the
    view editor, which overrides the rules."""
    root = _parse(svg)
    vb = [float(x) for x in re.split(r"[ ,]+", (root.get("viewBox") or "").strip()) if x] or \
        [0, 0, _num(root.get("width"), 1024), _num(root.get("height"), 1024)]
    vw, vh = vb[2], vb[3]

    parent = {c: p for p in root.iter() for c in p}
    kept, dropped = [], []

    def remove(el: ET.Element) -> None:
        p = parent.get(el)
        if p is not None and el in list(p):
            p.remove(el)

    # 1. text, invisible and faint elements, full-canvas background rects
    for el in list(root.iter()):
        if el.tag is ET.Comment:
            continue
        tag = _local(el.tag)
        if tag in ("text", "tspan", "title", "desc", "image"):
            remove(el)
            continue
        op = _num(_style_get(el, "opacity")) * _num(_style_get(el, "fill-opacity"))
        if op < 0.5 or (_style_get(el, "display") == "none") or (_style_get(el, "visibility") == "hidden"):
            remove(el)
            continue
        if tag == "rect":
            w, h = _num(el.get("width"), 0), _num(el.get("height"), 0)
            if w >= 0.9 * vw and h >= 0.9 * vh:
                dropped.append("background-rect")
                remove(el)

    # 2. recolour: every filled shape solid black, every stroke black
    for el in root.iter():
        if el.tag is ET.Comment:
            continue
        tag = _local(el.tag)
        for prop in ("opacity", "fill-opacity", "stroke-opacity", "filter", "mask", "clip-path"):
            el.attrib.pop(prop, None)
        fill = _style_get(el, "fill")
        stroke = _style_get(el, "stroke")
        el.attrib.pop("style", None)
        if tag in SHAPES or tag == "g":
            if fill is not None:
                el.set("fill", "none" if fill == "none" else "#000")
            if stroke is not None and stroke != "none":
                el.set("stroke", "#000")
        if tag in SHAPES and fill is None and tag not in ("line", "polyline"):
            el.set("fill", "#000")  # SVG default fill is black anyway; make it explicit

    # 3. whole parts by name (decided on the black drawing, so every part is solid)
    drop, kept_back = _decide_drops(root, through) if name_rule else (set(), [])
    for i, (g, name) in enumerate(_components(root)):
        if i in drop:
            dropped.append(name)
            remove(g)
        else:
            kept.append(name)
    return ET.tostring(root, encoding="unicode"), kept, dropped, (vw, vh), kept_back


def close_seams(raw: np.ndarray, frac: float = 0.004) -> np.ndarray:
    """Close gaps up to frac of the image's long side: a morphological closing by a disk,
    done with two distance transforms (the same pixels as binary_closing with a disk of
    that radius, about 3x faster on a 2048 px drawing)."""
    rad = max(1, round(frac * max(raw.shape)))
    p = np.pad(raw, rad + 1)
    grown = ndimage.distance_transform_edt(~p) <= rad
    closed = ndimage.distance_transform_edt(grown) > rad
    return closed[rad + 1:-rad - 1, rad + 1:-rad - 1] | raw


def render_png(svg: str, long_side: int = LONG_SIDE_PX, background: str | None = "#ffffff") -> bytes:
    root = ET.fromstring(svg)
    vb = [float(x) for x in re.split(r"[ ,]+", (root.get("viewBox") or "0 0 1 1").strip()) if x]
    vw, vh = vb[2], vb[3]
    kw = {"width": long_side} if vw >= vh else {"height": long_side}
    return bytes(resvg_py.svg_to_bytes(svg_string=svg, background=background, **kw))


def extract(svg: str, view: str = "front", through: bool = False, name_rule: bool = True) -> Silhouette:
    """`through`: a see-through part the object surrounds is a real hole (the top view of a
    flat-sided object, where an opening goes all the way through). `name_rule=False`: keep
    every part (the user chose in the view editor)."""
    gates: dict = {}
    try:
        clean, kept, dropped, _, kept_back = prepare_svg(svg, through, name_rule)
        png = render_png(clean, background="#ffffff")
        img = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
        gates["G1_renders"] = {"pass": True}
    except Exception as e:  # noqa: BLE001 - any parse/render failure rejects the candidate
        gates["G1_renders"] = {"pass": False, "error": str(e)[:200]}
        empty = np.zeros((2, 2), bool)
        return Silhouette(empty, empty, (0, 0, 1, 1), 1.0, [], [], gates)
    n_parts = len(kept) + len([d for d in dropped if d != "background-rect"])
    gates["G13_complete"] = {"pass": n_parts < PART_CAP, "parts": n_parts}

    raw = img < 128
    # Espresso leaves hairline seams between parts (gear: rim | web | hub), which would
    # split one object into several bodies. Close gaps up to ~0.4 % of the image; real
    # openings (a bore, a handle loop) are far wider.
    m = close_seams(raw)
    fg = int(m.sum())
    if fg == 0:
        gates["G3_single_object"] = {"pass": False, "share": 0.0}
        return Silhouette(m, m, (0, 0, 1, 1), 1.0, kept, dropped, gates, kept_back)

    # fill only small holes, so a handle loop survives
    m = morphology.remove_small_holes(m, max_size=max(16, int(0.005 * fg)))

    # components: keep the largest and any above 2 % of it
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, index=range(1, n + 1))
    largest = float(sizes.max())
    keep_ids = [i + 1 for i, s in enumerate(sizes) if s >= 0.02 * largest]
    share = largest / float(sizes.sum())
    m = np.isin(lab, keep_ids)

    h, w = m.shape
    border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    border_frac = float(border.mean())
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    frame = max((y1 - y0) / h, (x1 - x0) / w)

    gates["G2_clean_background"] = {"pass": border_frac <= 0.01, "border_fg": round(border_frac, 4)}
    gates["G3_single_object"] = {"pass": share >= 0.90, "share": round(share, 3), "components": len(keep_ids)}
    gates["G4_framing"] = {"pass": 0.20 <= frame <= 0.95 or (frame > 0.95 and border_frac <= 0.01),
                           "fill": round(frame, 3)}

    crop = m[y0:y1, x0:x1]
    return Silhouette(crop, m, (x0, y0, x1, y1), (x1 - x0) / (y1 - y0), kept, dropped, gates, kept_back)


def mirror_iou(mask: np.ndarray, span: float = 0.1) -> tuple[float, float]:
    """Best left-right mirror IoU of a cropped mask and the axis column (in px) that gives it,
    the axis searched within ±span of the width around the centre. Searched on a copy
    downsampled to about 256 px wide; the axis is scaled back."""
    f = max(1, mask.shape[1] // 256)
    if f > 1:
        hh, ww = (mask.shape[0] // f) * f, (mask.shape[1] // f) * f
        small = mask[:hh, :ww].reshape(hh // f, f, ww // f, f).mean(axis=(1, 3)) > 0.5
        iou, axis = mirror_iou(small, span)
        return iou, (axis + 0.5) * f - 0.5
    h, w = mask.shape
    best = (0.0, w / 2)
    cols = np.arange(w)
    for c2 in range(int((1 - 2 * span) * w), int((1 + 2 * span) * w) + 1):  # axis at c2/2
        src = c2 - 1 - cols  # mirrored column index
        valid = (src >= 0) & (src < w)
        mirrored = np.zeros_like(mask)
        mirrored[:, valid] = mask[:, src[valid]]
        inter = np.logical_and(mask, mirrored).sum()
        union = np.logical_or(mask, mirrored).sum()
        iou = inter / union if union else 0.0
        if iou > best[0]:
            best = (float(iou), (c2 - 1) / 2)
    return best
