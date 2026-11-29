"""The run report as a PDF: the facts of report.md laid out with the run's pictures.

Espresso's drawings and the slices go in as vector graphics; photos and renders as images.
The slices get a stacked 3D view, an area profile and a grid of sample layers.
"""
from __future__ import annotations

import io
import json
import logging
import math
import re
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Line, Path as GPath, PolyLine, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

log = logging.getLogger(__name__)
logging.getLogger("svglib").setLevel(logging.ERROR)

INK, MUTED, FAINT = HexColor("#15171c"), HexColor("#666d7a"), HexColor("#9aa0ab")
RULE, PANEL, PANEL_2 = HexColor("#e4e6eb"), HexColor("#f5f6f8"), HexColor("#eceef2")
ACCENT, ACCENT_SOFT, ACCENT_DEEP = HexColor("#4357d6"), HexColor("#e6e9fb"), HexColor("#25308a")
PASS, FAIL, WARN = HexColor("#2b8a3e"), HexColor("#c92a2a"), HexColor("#d9480f")
PASS_SOFT, FAIL_SOFT, WARN_SOFT = HexColor("#e6f4ea"), HexColor("#fbe9e9"), HexColor("#fdf0e6")

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
FRAME_W = PAGE_W - 2 * MARGIN

_S = {
    "eyebrow": ParagraphStyle("eyebrow", fontName="Helvetica-Bold", fontSize=8, leading=10,
                              textColor=ACCENT),
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=21, leading=25,
                            textColor=INK, spaceBefore=4, spaceAfter=6),
    "meta": ParagraphStyle("meta", fontName="Helvetica", fontSize=9, leading=12, textColor=MUTED),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=INK),
    "h3": ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=INK,
                         spaceAfter=3),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=13, textColor=INK),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=7.8, leading=10, textColor=MUTED),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8, leading=10.2, textColor=INK),
    "cellm": ParagraphStyle("cellm", fontName="Helvetica", fontSize=7.6, leading=10, textColor=MUTED),
    "key": ParagraphStyle("key", fontName="Helvetica", fontSize=8.4, leading=11, textColor=MUTED),
    "kpi": ParagraphStyle("kpi", fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=INK),
    "kpil": ParagraphStyle("kpil", fontName="Helvetica", fontSize=7.4, leading=9, textColor=MUTED),
    "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=7.6, leading=9.6,
                              textColor=MUTED, alignment=TA_LEFT),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=8, leading=10.5, textColor=INK),
}


def _p(text, style="body") -> Paragraph:
    return Paragraph(text, _S[style])


def _e(text) -> str:
    """Escape for a Paragraph and drop characters the built-in fonts cannot draw."""
    s = escape(str(text))
    return s.encode("cp1252", "replace").decode("cp1252")


# --- formatting -----------------------------------------------------------------------------

def _num(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e6:
            return str(int(v))
        return f"{v:.3g}" if abs(v) < 1 else f"{v:,.2f}".rstrip("0").rstrip(".")
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _val(v) -> str:
    if isinstance(v, dict):
        return ", ".join(f"{k} {_val(x)}" for k, x in v.items()) or "none"
    if isinstance(v, (list, tuple)):
        return ", ".join(_val(x) for x in v) or "none"
    return _num(v)


def _mm(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def _gate_name(g: str) -> tuple[str, str]:
    m = re.match(r"(G\d+)_(.*)", g)
    return (m.group(1), m.group(2).replace("_", " ")) if m else ("", g.replace("_", " "))


def _when(run_id: str) -> str:
    try:
        return datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S").strftime("%d %b %Y, %H:%M")
    except ValueError:
        return ""


# --- pictures -------------------------------------------------------------------------------

def _svg(path: Path, max_w: float, max_h: float):
    from svglib.svglib import svg2rlg
    d = svg2rlg(str(path))
    if d is None or not d.width or not d.height:
        raise ValueError(f"cannot read {path.name}")
    s = min(max_w / d.width, max_h / d.height)
    d.scale(s, s)
    d.width, d.height = d.width * s, d.height * s
    return d


def _image(path: Path, max_w: float, max_h: float) -> Image:
    im = PILImage.open(path)
    im.load()
    if im.mode not in ("RGB", "L"):
        bg = PILImage.new("RGB", im.size, "white")
        bg.paste(im, mask=im.convert("RGBA").split()[-1])
        im = bg
    im.thumbnail((1600, 1600))
    buf = io.BytesIO()
    im.save(buf, "JPEG" if path.suffix.lower() in (".jpg", ".jpeg", ".webp", ".heic") else "PNG",
            quality=88)
    buf.seek(0)
    s = min(max_w / im.width, max_h / im.height)
    return Image(buf, width=im.width * s, height=im.height * s)


def _picture(rd: Path, rel: str | None, max_w: float, max_h: float):
    """A run file as a flowable, the SVG beside a PNG when there is one; None if neither reads."""
    if not rel:
        return None
    p = rd / rel
    for cand in ([p.with_suffix(".svg"), p] if p.suffix.lower() == ".png" else [p]):
        if not cand.exists():
            continue
        try:
            return _svg(cand, max_w, max_h) if cand.suffix.lower() == ".svg" else _image(cand, max_w, max_h)
        except Exception as e:  # noqa: BLE001 - a picture that will not read is left out
            log.warning("report: %s left out: %s", cand.name, e)
    return None


def _figure(flow, caption: str, w: float, h: float, bg=colors.white):
    """A picture centred in a framed box with a caption under it."""
    t = Table([[flow], [_p(caption, "caption")]], colWidths=[w], rowHeights=[h, None])
    t.setStyle(TableStyle([
        ("ALIGN", (0, 0), (0, 0), "CENTER"), ("VALIGN", (0, 0), (0, 0), "MIDDLE"),
        ("BACKGROUND", (0, 0), (0, 0), bg), ("BOX", (0, 0), (0, 0), 0.6, RULE),
        ("ROUNDEDCORNERS", [4, 4, 4, 4]),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 1), (0, 1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def _row(cells: list, widths: list[float], gap: float = 5 * mm):
    """Side-by-side figures with a gap between them."""
    row, cw = [], []
    for k, (c, w) in enumerate(zip(cells, widths)):
        if k:
            row.append("")
            cw.append(gap)
        row.append(c)
        cw.append(w)
    t = Table([row], colWidths=cw)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return t


# --- slices ---------------------------------------------------------------------------------

_NUM = re.compile(r"[MLZ]|-?\d+(?:\.\d+)?(?:e-?\d+)?")


def _read_layer(path: Path) -> list[list[tuple[float, float]]]:
    """A slice SVG's contours, in mm in the slice frame (svg y down)."""
    rings: list[list[tuple[float, float]]] = []
    for d in re.findall(r'\sd="([^"]*)"', path.read_text()):
        toks, k, cur = _NUM.findall(d), 0, None
        while k < len(toks):
            t = toks[k]
            if t == "M":
                cur = []
                rings.append(cur)
                k += 1
            elif t == "L":
                k += 1
            elif t == "Z":
                k += 1
            else:
                cur.append((float(t), float(toks[k + 1])))
                k += 2
    return [r for r in rings if len(r) >= 3]


def _evenodd(rings, tx) -> GPath:
    p = GPath(fillMode=0)  # FILL_EVEN_ODD
    for r in rings:
        for k, (x, y) in enumerate(r):
            u, v = tx(x, y)
            (p.moveTo if k == 0 else p.lineTo)(u, v)
        p.closePath()
    return p


def _mix(a, b, t: float):
    return colors.Color(a.red + (b.red - a.red) * t, a.green + (b.green - a.green) * t,
                        a.blue + (b.blue - a.blue) * t)


def _stack(layers: list[dict], rings_of, bbox: dict, w: float, h: float) -> Drawing:
    """The slices as stacked plates seen from above the front right."""
    W, D = bbox["W"], bbox["D"]
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))

    def proj(x, y, z):  # y is svg y (front at the bottom of the slice)
        X, Y = x, D - y
        return (X - Y) * c, (X + Y) * s * 0.85 + z

    pts = [proj(x, y, z) for x in (0, W) for y in (0, D) for z in (0, bbox["H"])]
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    sc = min((w - 8) / (max(us) - min(us) or 1), (h - 8) / (max(vs) - min(vs) or 1))
    ox = (w - (max(us) - min(us)) * sc) / 2 - min(us) * sc
    oy = (h - (max(vs) - min(vs)) * sc) / 2 - min(vs) * sc
    # plates at least 3 pt apart on the page, so thin walls read as walls and not as hatching
    n = max(2, min(len(layers), 64, int(bbox["H"] * sc / 3)))
    pick = layers if n >= len(layers) else [layers[round(i * (len(layers) - 1) / (n - 1))] for i in range(n)]
    dr = Drawing(w, h)
    n = len(pick)
    for i, L in enumerate(pick):
        rings = rings_of(L)
        if not rings:
            continue
        t = i / max(n - 1, 1)
        z = L["z_mm"]
        path = _evenodd(rings, lambda x, y, z=z: (ox + proj(x, y, z)[0] * sc, oy + proj(x, y, z)[1] * sc))
        path.fillColor = _mix(HexColor("#d5daf7"), HexColor("#f7f8fe"), t)
        path.strokeColor = _mix(ACCENT_DEEP, ACCENT, t)
        path.strokeWidth = 0.45 if i < n - 1 else 0.8
        dr.add(path)
    return dr


def _slice_tile(L: dict, rings, bbox: dict, scale: float, w: float, h: float, flagged: bool) -> Drawing:
    W, D = bbox["W"], bbox["D"]
    dr = Drawing(w, h)
    dr.add(Rect(0, 0, w, h, rx=3, ry=3, fillColor=PANEL, strokeColor=FAIL if flagged else None,
                strokeWidth=0.8))
    cap_h = 15
    ox, oy = (w - W * scale) / 2, cap_h + (h - cap_h - D * scale) / 2
    dr.add(Rect(ox, oy, W * scale, D * scale, fillColor=None, strokeColor=RULE, strokeWidth=0.4,
                strokeDashArray=[1.5, 1.5]))
    if rings:
        p = _evenodd(rings, lambda x, y: (ox + x * scale, oy + (D - y) * scale))
        p.fillColor, p.strokeColor, p.strokeWidth = ACCENT, ACCENT_DEEP, 0.3
        dr.add(p)
    dr.add(String(6, 5, f"Layer {L['index']}", fontName="Helvetica-Bold", fontSize=6.8, fillColor=INK))
    dr.add(String(w - 6, 5, f"z {L['z_mm']:.1f} mm", fontName="Helvetica", fontSize=6.8,
                  fillColor=FAIL if flagged else MUTED, textAnchor="end"))
    return dr


def _area_chart(layers: list[dict], flagged: set[int], w: float, h: float) -> Drawing:
    """Cross-section area against height, flagged jumps marked."""
    dr = Drawing(w, h)
    left, right, bottom, top = 34, 8, 20, 16
    pw, ph = w - left - right, h - bottom - top
    zs = [L["z_mm"] for L in layers]
    ar = [L["area_mm2"] / 100 for L in layers]  # cm2
    z0, z1 = 0.0, max(zs[-1] + (zs[1] - zs[0] if len(zs) > 1 else 1) / 2, 1e-6)
    a1 = max(ar) or 1
    step = _nice(a1 / 4)
    a1 = step * math.ceil(a1 / step)

    def X(z): return left + (z - z0) / (z1 - z0) * pw
    def Y(a): return bottom + a / a1 * ph

    for k in range(int(a1 / step) + 1):
        y = Y(k * step)
        dr.add(Line(left, y, left + pw, y, strokeColor=RULE, strokeWidth=0.4))
        dr.add(String(left - 4, y - 2.5, _num(round(k * step, 6)), fontName="Helvetica", fontSize=6.5,
                      fillColor=FAINT, textAnchor="end"))
    zstep = _nice(z1 / 6)
    z = 0.0
    while z <= z1 + 1e-9:
        dr.add(String(X(z), bottom - 10, _num(round(z, 6)), fontName="Helvetica", fontSize=6.5,
                      fillColor=FAINT, textAnchor="middle"))
        z += zstep
    dr.add(String(left + pw, bottom - 18, "height z (mm)", fontName="Helvetica", fontSize=6.5,
                  fillColor=MUTED, textAnchor="end"))
    dr.add(String(left - 4, bottom + ph + 8, "area (cm²)", textAnchor="end", fontName="Helvetica", fontSize=6.5, fillColor=MUTED))
    pts = []
    for z, a in zip(zs, ar):
        pts += [X(z), Y(a)]
    dr.add(Polygon([X(zs[0]), Y(0)] + pts + [X(zs[-1]), Y(0)], fillColor=ACCENT_SOFT, strokeColor=None))
    dr.add(PolyLine(pts, strokeColor=ACCENT, strokeWidth=1.2))
    for L in layers:
        if L["index"] in flagged:
            x = X(L["z_mm"])
            dr.add(Line(x, bottom, x, Y(L["area_mm2"] / 100), strokeColor=FAIL, strokeWidth=0.5,
                        strokeDashArray=[1.2, 1.2]))
            dr.add(Rect(x - 1.6, Y(L["area_mm2"] / 100) - 1.6, 3.2, 3.2, fillColor=FAIL, strokeColor=None))
    dr.add(Line(left, bottom, left + pw, bottom, strokeColor=FAINT, strokeWidth=0.6))
    return dr


def _nice(x: float) -> float:
    if x <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(x))
    return next(m * e for m in (1, 2, 2.5, 5, 10) if m * e >= x)


# --- blocks ---------------------------------------------------------------------------------

def _heading(text: str, sub: str | None = None):
    bar = Table([["", _p(_e(text), "h2")]], colWidths=[3, FRAME_W - 3])
    bar.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), ACCENT), ("LEFTPADDING", (0, 0), (0, 0), 0),
        ("RIGHTPADDING", (0, 0), (0, 0), 0), ("LEFTPADDING", (1, 0), (1, 0), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    out = [CondPageBreak(60 * mm), Spacer(1, 7 * mm), bar]
    if sub:
        out += [Spacer(1, 2), _p(_e(sub), "small")]
    out.append(Spacer(1, 4 * mm))
    return out


def _pill(text: str, fg, bg, width: float = 26 * mm):
    t = Table([[Paragraph(f"<b>{_e(text)}</b>", ParagraphStyle(
        "pill", fontName="Helvetica-Bold", fontSize=7.4, leading=9, textColor=fg, alignment=1))]],
        colWidths=[width])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("ROUNDEDCORNERS", [6, 6, 6, 6]),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return t


def _status_pill(status: str):
    fg, bg, label = {"ok": (PASS, PASS_SOFT, "BUILT OK"),
                     "best_effort": (WARN, WARN_SOFT, "BEST EFFORT")}.get(status, (FAIL, FAIL_SOFT, status.upper()))
    return _pill(label, fg, bg)


def _kpis(items: list[tuple[str, str]], weights: list[float]):
    free = FRAME_W - (len(items) - 1) * 3 * mm
    ws = [free * x / sum(weights) for x in weights]
    cells = [[_p(_e(v), "kpi"), _p(_e(k), "kpil")] for k, v in items]
    row, cw = [], []
    for k, (c, w) in enumerate(zip(cells, ws)):
        if k:
            row.append("")
            cw.append(3 * mm)
        inner = Table([[c[0]], [c[1]]], colWidths=[w])
        inner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PANEL), ("ROUNDEDCORNERS", [5, 5, 5, 5]),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (0, 0), 8),
                                   ("BOTTOMPADDING", (0, 1), (0, 1), 8), ("TOPPADDING", (0, 1), (0, 1), 1),
                                   ("BOTTOMPADDING", (0, 0), (0, 0), 0)]))
        row.append(inner)
        cw.append(w)
    t = Table([row], colWidths=cw)
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return t


def _facts(rows: list[tuple[str, str]], width: float = FRAME_W, key_w: float = 36 * mm):
    t = Table([[_p(_e(k), "key"), _p(v, "body")] for k, v in rows], colWidths=[key_w, width - key_w])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
                           ("TOPPADDING", (0, 0), (-1, -1), 4.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    return t


def _gates(gates: dict, width: float = FRAME_W):
    """Gate rows: result, code, name and the measured values."""
    head = [_p("<b>RESULT</b>", "cellm"), _p("<b>GATE</b>", "cellm"), _p("<b>CHECK</b>", "cellm"),
            _p("<b>MEASURED</b>", "cellm")]
    rows, style = [head], []
    for k, (g, d) in enumerate(gates.items(), start=1):
        ok = bool(d.get("pass"))
        code, name = _gate_name(g)
        detail = " · ".join(f"<font color='#666d7a'>{_e(key.replace('_', ' '))}</font> {_e(_val(v))}"
                            for key, v in d.items() if key != "pass")
        rows.append([_pill("PASS" if ok else "FAIL", PASS if ok else FAIL, PASS_SOFT if ok else FAIL_SOFT,
                           width=12 * mm),
                     _p(f"<b>{_e(code)}</b>", "cell"), _p(_e(name), "cell"), _p(detail or "-", "cell")])
        if not ok:
            style.append(("BACKGROUND", (0, k), (-1, k), HexColor("#fdf6f6")))
    cw = [16 * mm, 11 * mm, 30 * mm if width > 140 * mm else 24 * mm]
    t = Table(rows, colWidths=cw + [width - sum(cw)], repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
                           ("LINEBELOW", (0, 1), (-1, -2), 0.3, RULE),
                           ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)] + style))
    return t


def _callout(title: str, items: list[str], fg, bg):
    body = [_p(f"<b>{_e(title)}</b>", "body")] + [
        Paragraph(_e(i), ParagraphStyle("li", parent=_S["body"], leftIndent=9, bulletIndent=0),
                  bulletText="•") for i in items]
    t = Table([[b] for b in body], colWidths=[FRAME_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("ROUNDEDCORNERS", [5, 5, 5, 5]),
                           ("LINEBEFORE", (0, 0), (0, -1), 2.5, fg),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (0, 0), 8), ("BOTTOMPADDING", (0, -1), (0, -1), 8),
                           ("TOPPADDING", (0, 1), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -2), 1.5)]))
    return t


# --- page furniture -------------------------------------------------------------------------

class _Numbered(pdfcanvas.Canvas):
    """Draws "page n of N" once every page is known."""

    def __init__(self, *a, run_label: str = "", **kw):
        super().__init__(*a, **kw)
        self.run_label = run_label
        self._pages = []

    def showPage(self):
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        n = len(self._pages)
        for state in self._pages:
            self.__dict__.update(state)
            self._furniture(n)
            super().showPage()
        super().save()

    def _furniture(self, total: int):
        page = self._pageNumber
        self.setStrokeColor(RULE)
        self.setLineWidth(0.5)
        self.line(MARGIN, 12 * mm, PAGE_W - MARGIN, 12 * mm)
        self.setFont("Helvetica", 7)
        self.setFillColor(FAINT)
        self.drawString(MARGIN, 8 * mm, self.run_label)
        self.drawRightString(PAGE_W - MARGIN, 8 * mm, f"{page} / {total}")
        if page > 1:
            self.setFillColor(ACCENT)
            self.setFont("Helvetica-Bold", 7)
            self.drawString(MARGIN, PAGE_H - 11 * mm, "DOTMESH")
            self.setFillColor(FAINT)
            self.setFont("Helvetica", 7)
            self.drawString(MARGIN + self.stringWidth("DOTMESH  ", "Helvetica-Bold", 7), PAGE_H - 11 * mm,
                            "Run report")


# --- the report -----------------------------------------------------------------------------

def write_pdf(rd: Path, res: dict, out: Path | None = None) -> Path:
    out = out or rd / "report.pdf"
    s = res["spec"]
    b, plan = s["bbox_mm"], res.get("planned_bbox_mm") or s["bbox_mm"]
    m = res["mesh"]
    sl = res["slices"]
    manifest_path = rd / sl.get("manifest", "slices/manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    layers = manifest.get("layers") or []
    flagged = set(sl["gates"].get("G11_continuity", {}).get("flagged_layers") or [])
    sbox = manifest.get("bbox_mm") or b
    cache: dict[int, list] = {}

    def rings_of(L):
        if L["index"] not in cache:
            f = rd / "slices" / L["file"]
            cache[L["index"]] = _read_layer(f) if f.exists() else []
        return cache[L["index"]]

    # an edit run keeps its parent's photo and generated views
    assets = rd.parent / res["assets_from"] if res.get("assets_from") else rd
    story: list = []

    # cover
    story += [_p("DOTMESH  ·  RUN REPORT", "eyebrow"), _p(_e(res["description"]), "title")]
    when = _when(res.get("id") or rd.name)
    meta = " · ".join(x for x in [f"built in {_num(res['seconds'])} s", when, _e(res.get("id") or rd.name)] if x)
    head = Table([[_status_pill(res["status"]), _p(meta, "meta")]], colWidths=[29 * mm, FRAME_W - 29 * mm])
    head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    story += [head, Spacer(1, 6 * mm)]
    story.append(_kpis([
        ("size W × D × H", f"{_mm(b['W'])} × {_mm(b['D'])} × {_mm(b['H'])} mm"),
        ("layers", f"{sl['layer_count']} × {_num(s['layer_height_mm'])} mm"),
        ("volume", f"{m['volume_mm3'] / 1000:,.1f} cm³"),
        ("triangles" + ("" if m["watertight"] else ", not watertight"), f"{m['triangles']:,}"),
    ], [1.75, 1, 1, 0.8]))
    story.append(Spacer(1, 6 * mm))

    side = []
    refs = res.get("reference_images") or ([res["reference_image"]] if res.get("reference_image") else [])
    files = (res.get("volume") or {}).get("files") or {}
    for rel, cap in ([(r, "Reference photo") for r in refs[:1]]
                     + ([(files["model_shot"], "Render of the built model")] if files.get("model_shot") else [])):
        pic = _picture(rd if rel in files.values() else assets, rel, 52 * mm, 50 * mm)
        if pic:
            side.append((pic, cap))
    hero_h = 112 * mm if side else 120 * mm
    stack_w = FRAME_W - (60 * mm if side else 0)
    if layers:
        stack = _stack(layers, rings_of, sbox, stack_w - 8, hero_h - 8)
        hero = _figure(stack, f"The {sl['layer_count']} slices stacked, seen from above the front right",
                       stack_w, hero_h, bg=PANEL)
        if side:
            col = []
            each = (hero_h - (len(side) - 1) * 4 * mm - len(side) * 12) / len(side)
            for pic, cap in side:
                col += [_figure(pic, cap, 55 * mm, each), Spacer(1, 4 * mm)]
            colt = Table([[c] for c in col[:-1]], colWidths=[55 * mm])
            colt.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                      ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
            story.append(_row([hero, colt], [stack_w, 55 * mm]))
        else:
            story.append(hero)

    # specification
    facts = [
        ("Object", _e(s["object_phrase"])),
        ("Symmetry and views", _e(f"{s['symmetry']}; {', '.join(s['views'])}")
         + (_e(f" (stood in for: {', '.join(res['stood_in'])})") if res.get("stood_in") else "")),
        ("Size as built", _e(f"{_num(b['W'])} × {_num(b['D'])} × {_num(b['H'])} mm")),
        ("Size planned", _e(f"{_num(plan['W'])} × {_num(plan['D'])} × {_num(plan['H'])} mm ({s['size_source']})")),
        ("Interior", _e(s["interior"]["type"] + (f", wall {_num(s['interior']['wall_mm'])} mm"
                                                  if s["interior"]["type"] == "hollow" else ""))),
        ("Layers", _e(f"{sl['layer_count']} at {_num(s['layer_height_mm'])} mm")),
    ]
    pvs = s.get("photo_views") or []
    for k, name in enumerate(res.get("reference_images") or []):
        v = pvs[k] if k < len(pvs) else None
        traced = v and res["views"].get(v, {}).get("from_image")
        facts.append((f"Reference photo {k + 1}" if len(refs) > 1 else "Reference photo",
                      _e(f"{name}, " + (f"traced for the {v} view" if traced else "used for the plan only"))))
    story += _heading("Specification", "What the planner decided before any drawing was made.")
    story.append(_facts(facts))

    gen = {v: pic for v, p in (res.get("generated_views") or {}).items()
           if (pic := _picture(assets, p, (FRAME_W - 10 * mm) / 3 - 6, 46 * mm))}
    if gen:
        story += _heading("Generated views", "Drawn by Gemini from the reference photo.")
        w = (FRAME_W - (len(gen) - 1) * 5 * mm) / len(gen)
        cells = [_figure(pic, _e(v), w, 50 * mm) for v, pic in gen.items()]
        story.append(_row(cells, [w] * len(cells)))

    # accepted views
    views = res.get("views") or {}
    if views:
        story += _heading("Accepted views", "The Espresso drawings the solid was built from, and the checks each passed.")
        for v, info in views.items():
            pic = _picture(rd, info.get("svg") or info.get("png"), 62 * mm, 50 * mm)
            src = " (drawn from the reference photo)" if info.get("from_image") else ""
            right = [_p(_e(v.capitalize()), "h3"), _p(f"Prompt{_e(src)}", "small"),
                     _p(_e(info.get("prompt", "")), "code"), Spacer(1, 3 * mm),
                     _gates(info.get("gates") or {}, FRAME_W - 72 * mm)]
            rt = Table([[x] for x in right], colWidths=[FRAME_W - 72 * mm])
            rt.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                    ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
            fig = _figure(pic or _p("no drawing", "small"), f"{v} view", 66 * mm, 54 * mm)
            story += [KeepTogether([_row([fig, rt], [66 * mm, FRAME_W - 72 * mm], gap=6 * mm)]), Spacer(1, 6 * mm)]

    # volume
    vol = res.get("volume")
    if vol:
        how = (f"mirror plane {vol['mirror_axis'].upper()} = 0" if vol.get("mirror_axis")
               else vol.get("detail") or "no mirror plane")
        flipped = " and ".join(vol.get("flipped_views") or [])
        story += _heading("Volume", "How the solid was made from the drawings.")
        story += [_facts([("Method", _e(vol["method"])), ("Detail", _e(how + (
            f"; mirrored to agree with the top view: {flipped}" if flipped else "")))]), Spacer(1, 4 * mm)]
        gates = dict(vol.get("gates") or {})
        if vol.get("cross_view"):
            gates["cross_view"] = vol["cross_view"]
        if gates:
            story.append(_gates(gates))
        figs = [(k, t) for k, t in (("fit", "The fitted parts over Espresso's face outlines"),
                                    ("round_trip", "Espresso's drawing of the built 3D model")) if k in files]
        if figs:
            w = (FRAME_W - (len(figs) - 1) * 5 * mm) / len(figs)
            cells = [_figure(_picture(rd, files[k], w - 8, 62 * mm) or _p("missing", "small"), _e(t), w, 66 * mm)
                     for k, t in figs]
            story += [Spacer(1, 5 * mm), KeepTogether([_row(cells, [w] * len(cells))])]

    # mesh
    story += _heading("Mesh")
    bb = m.get("bbox_mm")
    story.append(_facts([
        ("Watertight", "<font color='#2b8a3e'><b>yes</b></font>" if m["watertight"]
         else "<font color='#c92a2a'><b>no</b></font>"),
        ("Bodies", _e(m["bodies"])), ("Triangles", _e(f"{m['triangles']:,}")),
        ("Volume", _e(f"{m['volume_mm3']:,.0f} mm³ ({m['volume_mm3'] / 1000:,.1f} cm³)")),
    ] + ([("Bounds", _e("x {} to {}, y {} to {}, z {} to {} mm".format(*[_num(round(v, 2)) for v in (
        bb[0], bb[3], bb[1], bb[4], bb[2], bb[5])])))] if bb and len(bb) == 6 else [])
        + [("Files", _e(", ".join(x for x in (m.get("stl"), m.get("glb")) if x)))]))

    # slices
    if layers:
        story += _heading("Slices", f"{len(layers)} layers of {_num(s['layer_height_mm'])} mm, one SVG each, "
                                    "1 unit = 1 mm, seen from the top with the back of the object up.")
        story.append(_figure(_area_chart(layers, flagged, FRAME_W - 8, 52 * mm),
                             "Cross-section area by height" + (
                                 f"; red marks an area jump over 25 % ({len(flagged)} layers)" if flagged else ""),
                             FRAME_W, 54 * mm))
        story.append(Spacer(1, 5 * mm))
        cols = 4
        n = min(12, len(layers))
        idx = sorted({round(i * (len(layers) - 1) / max(n - 1, 1)) for i in range(n)})
        tw = (FRAME_W - (cols - 1) * 3 * mm) / cols
        th = min(tw * 0.9, 52 * mm)
        scale = min((tw - 10) / sbox["W"], (th - 15 - 8) / sbox["D"])
        tiles = [_slice_tile(layers[i], rings_of(layers[i]), sbox, scale, tw, th, layers[i]["index"] in flagged)
                 for i in idx]
        grid, cw = [], []
        for r in range(0, len(tiles), cols):
            row = []
            for k, tile in enumerate(tiles[r:r + cols]):
                row += ([""] if k else []) + [tile]
            row += [""] * (2 * cols - 1 - len(row))
            grid.append(row)
        cw = [tw if k % 2 == 0 else 3 * mm for k in range(2 * cols - 1)]
        g = Table(grid, colWidths=cw, rowHeights=[th + 3 * mm] * len(grid))
        g.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                               ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 3 * mm),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story += [CondPageBreak(th * 2), _p(f"<b>Sample layers</b> &nbsp;<font color='#666d7a'>{len(idx)} of "
                                            f"{len(layers)}, all at the same scale</font>", "body"),
                  Spacer(1, 3 * mm), g]

    # notes
    notes, best = res.get("notes") or [], res.get("best_effort") or []
    if notes or best:
        story += _heading("Notes")
        if best:
            story += [_callout("Below threshold: the result is the best that could be made", best, WARN, WARN_SOFT),
                      Spacer(1, 4 * mm)]
        if notes:
            story.append(_callout("What happened during the run", notes, ACCENT, PANEL))

    label = f"dotMesh run {res.get('id') or rd.name}"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=18 * mm, title=res["description"],
                            author="dotMesh", subject="dotMesh run report")
    doc.build(story, canvasmaker=lambda *a, **kw: _Numbered(*a, run_label=label, **kw))
    return out
