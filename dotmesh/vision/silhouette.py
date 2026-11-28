"""SVG drawing -> binary silhouette mask, plus the cheap gates G1-G4.

Espresso SVGs are flat filled paths grouped per part, each group named by a comment
(probe: <g id="component-1"><!--vase--><path .../>). So the silhouette is the union of
the part shapes, independent of colour: every shape is recoloured black and rendered.
Colour-distance thresholding is not used; it fails on white objects (the mug is #e7e7e7).
"""
from __future__ import annotations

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

# Parts that are not solid matter seen from outside: rim ellipses showing the opening,
# shadows, reflections. Matched against the part-name comment of each component.
DROP_PART = re.compile(
    r"\b(opening|interior|inside|cavity|hole|shadow|reflection|highlight|shine|gloss|glare|"
    r"ground|floor|surface|background|backdrop|label|text|steam|smoke|sparkle)\b", re.I)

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


def _parse(svg: str) -> ET.Element:
    return ET.fromstring(svg, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))


def list_parts(svg: str) -> list[dict]:
    """The drawing's parts (Espresso's <g id="component-N"><!--name-->), in drawing order,
    with whether the name rule drops them by default."""
    out = []
    for g in _parse(svg).iter(f"{{{SVG_NS}}}g"):
        gid = g.get("id") or ""
        if gid.startswith("component"):
            name = _part_name(g) or gid
            out.append({"id": gid, "name": name, "dropped": bool(DROP_PART.search(name))})
    return out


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


def prepare_svg(svg: str, name_rule: bool = True) -> tuple[str, list[str], list[str], tuple[float, float]]:
    """Return a black-on-transparent SVG of only the solid parts, the part names kept and
    dropped, and the viewBox size. name_rule=False keeps every part: the user chose which
    parts to remove (remove_parts) and overrides the name rule."""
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

    # 1. whole parts by name
    for g in list(root.iter(f"{{{SVG_NS}}}g")):
        if not (g.get("id") or "").startswith("component"):
            continue
        name = _part_name(g) or g.get("id")
        if name_rule and DROP_PART.search(name or ""):
            dropped.append(name)
            remove(g)
        else:
            kept.append(name)

    # 2. text, invisible and faint elements, full-canvas background rects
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

    # 3. recolour: every filled shape solid black, every stroke black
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

    return ET.tostring(root, encoding="unicode"), kept, dropped, (vw, vh)


def render_png(svg: str, long_side: int = LONG_SIDE_PX, background: str | None = "#ffffff") -> bytes:
    root = ET.fromstring(svg)
    vb = [float(x) for x in re.split(r"[ ,]+", (root.get("viewBox") or "0 0 1 1").strip()) if x]
    vw, vh = vb[2], vb[3]
    kw = {"width": long_side} if vw >= vh else {"height": long_side}
    return bytes(resvg_py.svg_to_bytes(svg_string=svg, background=background, **kw))


def extract(svg: str, view: str = "front", name_rule: bool = True) -> Silhouette:
    gates: dict = {}
    try:
        clean, kept, dropped, _ = prepare_svg(svg, name_rule)
        png = render_png(clean, background="#ffffff")
        img = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
        gates["G1_renders"] = {"pass": True}
    except Exception as e:  # noqa: BLE001 - any parse/render failure rejects the candidate
        gates["G1_renders"] = {"pass": False, "error": str(e)[:200]}
        empty = np.zeros((2, 2), bool)
        return Silhouette(empty, empty, (0, 0, 1, 1), 1.0, [], [], gates)

    raw = img < 128
    # Espresso leaves hairline seams between parts (gear: rim | web | hub), which would
    # split one object into several bodies. Close gaps up to ~0.4 % of the image; real
    # openings (a bore, a handle loop) are far wider.
    rad = max(1, round(0.004 * max(raw.shape)))
    m = ndimage.binary_closing(np.pad(raw, rad), structure=morphology.disk(rad))[rad:-rad, rad:-rad]
    m = m | raw
    fg = int(m.sum())
    if fg == 0:
        gates["G3_single_object"] = {"pass": False, "share": 0.0}
        return Silhouette(m, m, (0, 0, 1, 1), 1.0, kept, dropped, gates)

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
    return Silhouette(crop, m, (x0, y0, x1, y1), (x1 - x0) / (y1 - y0), kept, dropped, gates)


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


def group_masks(svg: str, groups: dict[str, set[str]], shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """One full-canvas mask per group of parts (component ids), rendered exactly as extract()
    renders the whole drawing, so every group lines up with the whole silhouette. Used for
    colour-coded parts: the user paints parts that are one object in the same colour."""
    out: dict[str, np.ndarray] = {}
    for key, ids in groups.items():
        root = _parse(svg)
        parent = {c: p for p in root.iter() for c in p}
        for g in list(root.iter(f"{{{SVG_NS}}}g")):
            gid = g.get("id") or ""
            if gid.startswith("component") and gid not in ids and g in parent:
                parent[g].remove(g)
        clean, _, _, _ = prepare_svg(ET.tostring(root, encoding="unicode"), name_rule=False)
        img = np.asarray(Image.open(io.BytesIO(render_png(clean, background="#ffffff"))).convert("L"))
        raw = img < 128
        if raw.shape != shape:
            raw = np.asarray(Image.fromarray(raw.astype(np.uint8) * 255).resize(shape[::-1], Image.NEAREST)) > 127
        rad = max(1, round(0.004 * max(raw.shape)))  # the same seam closing as extract()
        m = ndimage.binary_closing(np.pad(raw, rad), structure=morphology.disk(rad))[rad:-rad, rad:-rad] | raw
        out[key] = m
    return out
