"""One run: description -> spec -> views -> solid -> mesh + slices + report.

Every artefact lands in runs/<id>/; status.json is rewritten at each stage so a UI can poll.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from . import gemini_route, parts_route, report_pdf
from .config import Settings, get_settings
from .espresso import prompts as esp_prompts
from .espresso.client import EspressoClient, EspressoError, ImageRejected, KeyExpired, UnsupportedRequest
from .espresso.reference_image import ReferenceImage
from .geometry import export, hull, profile, radial, slicing, solids
from .llm.gemini import get_llm
from .llm.views import ViewGenerator
from .spec import Question, ShapeSpec, default_layer_height
from .vision import silhouette

log = logging.getLogger(__name__)

SUPPORTED = {"axisymmetric", "prismatic", "radial", "mirror", "free"}
RIM_PART = re.compile(r"\b(opening|interior|inside|rim|mouth)\b", re.I)

# A drawing is used only when it passes the hard gates, the visual check among them. The
# others (proportions against the planner's guess, mirror symmetry, framing, the part cap)
# are reported: the planner's sizes are estimates, and the views are symmetrised anyway.
HARD_GATES = ("G1_renders", "G2_clean_background", "G3_single_object", "G5_visual")
# Proportions this far from the plan are another view or a cut-off drawing, not an estimate
# that was off (live mouse: its "front" was the top seen from above, 2.6x off the plan).
FAR_FROM_PLAN = 2.5
SEEN_FROM = {"front": "level, from the front", "side": "level, from the right side",
             "top": "straight down from above"}


class NeedsInput(Exception):
    def __init__(self, question: str):
        super().__init__(question)
        self.question = question


class ViewsUnavailable(Exception):
    """Espresso could not draw enough usable views: a straight-on photo of each missing side
    is the way to get them (it draws a photo from the photo's own viewpoint)."""

    def __init__(self, message: str, missing: list[str]):
        super().__init__(message)
        self.missing = missing


@dataclass
class Candidate:
    view: str
    index: int
    prompt: str
    svg_file: str
    png_file: str
    gates: dict
    sil: silhouette.Silhouette | None = None
    verdict: dict | None = None
    call_id: str = ""
    label: str = ""  # "wording 2", or "the photo" for the drawing of the reference image
    from_image: bool = False

    @property
    def score(self) -> int:
        return sum(1 for g in self.gates.values() if g.get("pass"))

    @property
    def passed(self) -> bool:
        return all(g.get("pass") for g in self.gates.values())

    @property
    def hard_failures(self) -> list[str]:
        out = [k for k in HARD_GATES if k in self.gates and not self.gates[k].get("pass")]
        if self.gates.get("G6_aspect", {}).get("far"):
            out.append("G6_aspect")
        return out

    @property
    def usable(self) -> bool:
        """Passes the hard gates and was seen by the visual check (or the check could not run)."""
        return "G5_visual" in self.gates and not self.hard_failures

    @property
    def soft_failures(self) -> list[str]:
        return [k for k, g in self.gates.items() if not g.get("pass") and k not in self.hard_failures]

    def shows(self) -> str:
        """What the drawing shows, in a few words, for messages about a view that failed."""
        if self.verdict and self.verdict.get("view_shown"):
            return self.verdict["view_shown"]
        if "G6_aspect" in self.hard_failures:
            return "proportions far from the plan"
        return "unusable (" + ", ".join(self.hard_failures) + ")"


@dataclass
class Run:
    dir: Path
    description: str
    emit: Callable[[str, str], None] | None = None
    events: list = field(default_factory=list)

    def status(self, stage: str, message: str, **extra) -> None:
        rec = {"ts": round(time.time(), 2), "stage": stage, "message": message, **extra}
        self.events.append(rec)
        (self.dir / "status.json").write_text(json.dumps({**rec, "events": self.events}, indent=1))
        if self.emit:
            self.emit(stage, message)


def new_run_dir(settings: Settings, description: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", description.lower()).strip("-")[:40] or "object"
    base = f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    for n in range(1, 100):  # two runs started in the same second must not share a folder
        d = settings.runs_dir / (base if n == 1 else f"{base}-{n}")
        try:
            d.mkdir()
            return d
        except FileExistsError:
            continue
    raise RuntimeError(f"could not make a new run folder for {base}")


def _aspect_gate(spec: ShapeSpec, view: str, sil: silhouette.Silhouette) -> dict:
    """G6: drawn proportions vs the planner's estimate. Width/height for front and side,
    width/depth for top. Soft within 1.3x; beyond FAR_FROM_PLAN it is a hard failure."""
    b = spec.bbox_mm
    expected = {"front": b.W / b.H, "side": b.D / b.H, "top": b.W / b.D}[view]
    ratio = sil.aspect / expected
    return {"pass": 1 / 1.3 <= ratio <= 1.3, "drawn": round(sil.aspect, 3), "expected": round(expected, 3),
            "far": not 1 / FAR_FROM_PLAN <= ratio <= FAR_FROM_PLAN}


Source = tuple[str, "ReferenceImage | None", str, str]  # prompt, photo, label for messages, tag for the log


def _sources(spec: ShapeSpec, view: str, photos: list[tuple[int, ReferenceImage]] = (),
             generated: ReferenceImage | None = None) -> list[Source]:
    """What a view can be drawn from, in order: a picture Gemini generated of that side from
    the user's photo (straight on, on white), the user's photos of that side, then the
    wordings."""
    words = esp_prompts.wordings(spec, view)
    out: list[Source] = []
    if generated is not None:
        out.append((esp_prompts.image_prompt(spec), generated, "the generated view", f"{view} · from the generated view"))
    out += [(esp_prompts.image_prompt(spec), img, "the photo" if len(photos) == 1 else f"photo {k + 1}",
             f"{view} · from your photo") for k, img in photos]
    return out + [(w, None, f"wording {n + 1}", f"{view} · wording {n + 1}") for n, w in enumerate(words)]


async def _draw_view(run: Run, esp: EspressoClient, llm, spec: ShapeSpec, view: str, sources: list[Source],
                     start: int = 0, once: bool = False) -> tuple[Candidate | None, list[Candidate], int]:
    """Draw one view from `sources[start:]`, one at a time, until a drawing is usable (`once`:
    stop after one drawing, for the picker's "draw another"). Returns the usable drawing,
    every drawing made, and the next source. One at a time because only two drawings are in
    flight at once (shared by all views): a second wording drawn on speculation held the
    other views back (live mouse: the side waited 12 s, the top 22 s) and rarely differs
    from the first. The photo goes first and alone, so a quicker drawing from words cannot
    win over it."""
    tried: list[Candidate] = []
    n_words = sum(1 for s in sources if s[1] is None)
    i = start
    while i < len(sources) and not (once and tried):
        prompt, img, label, tag = sources[i]
        i += 1
        run.status("draw", f"{view} view: drawing from {label}" if img else
                   f"{view} view: drawing {label} of {n_words}", view=view)
        try:
            d = await esp.draw(prompt, image=img, run_dir=run.dir, tag=tag)
        except (UnsupportedRequest, ImageRejected) as e:
            run.status("draw", f"{view} view: Espresso could not draw {label}"
                       + (f" ({e.message[:120]})" if img else ""))
            continue
        cand = await _evaluate(run, llm, spec, view, i - 1, prompt, d.svg, d.call_id,
                               label=label, from_image=img is not None)
        tried.append(cand)
        if cand.usable:
            return cand, tried, i
    return None, tried, i


# Web runs pause after the drawings for the user to pick the one each view is built from:
# run id -> {"queue": messages from the server, "allowed": {view: indices}, "more": views}
_pending_choices: dict[str, dict] = {}
LEAVE_OUT = -1  # a pick that stands in for the view from the other two


def _offer(run: Run, c: Candidate) -> dict:
    """What the viewer needs to show one drawing as a choice."""
    return {"index": c.index, "label": c.label, "from_image": c.from_image,
            "png": c.png_file if (run.dir / c.png_file).exists() else None,
            "usable": c.usable, "failed": c.hard_failures,
            "shows": (c.verdict or {}).get("view_shown")}


def submit_choice(run_id: str, picks: dict[str, int]) -> None:
    """The web app's answer for a run waiting at the choose stage: one drawing index per view
    (LEAVE_OUT for one view a hull object can do without). Raises KeyError when the run is
    not waiting, ValueError when a pick is not on offer."""
    if run_id not in _pending_choices:
        raise KeyError(run_id)
    allowed = _pending_choices[run_id]["allowed"]
    missing = set(allowed) - set(picks)
    if missing:
        raise ValueError(f"pick a drawing for: {', '.join(sorted(missing))}")
    for view, idx in picks.items():
        if view not in allowed or idx not in allowed[view]:
            raise ValueError(f"{view} view: drawing {idx} is not one of the choices")
    if sum(i == LEAVE_OUT for i in picks.values()) > 1:
        raise ValueError("only one view can be left out")
    _pending_choices[run_id]["queue"].put_nowait(("pick", {v: int(picks[v]) for v in allowed}))


def request_more(run_id: str, view: str) -> None:
    """The picker's "draw another": one more drawing of `view`, from its next wording."""
    if run_id not in _pending_choices:
        raise KeyError(run_id)
    if view not in _pending_choices[run_id]["more"]:
        raise ValueError(f"{view} view: no other wording to draw it from")
    _pending_choices[run_id]["queue"].put_nowait(("more", view))


async def _choose(run: Run, esp: EspressoClient, llm, spec: ShapeSpec, sources: dict[str, list[Source]],
                  tried: dict[str, list[Candidate]], accepted: dict[str, Candidate], next_src: dict[str, int],
                  can_leave_out: bool) -> dict[str, Candidate]:
    """Pause at "choose" until the user picks a drawing per view. Every drawing made is on
    offer, the usable one preselected; one that failed a check can be picked too (the report
    says so). "Draw another" draws the view's next wording and offers it as well."""
    queue: asyncio.Queue = asyncio.Queue()
    auto = {v: (accepted[v].index if v in accepted else None) for v in spec.views}
    try:
        while True:
            offers = {v: [_offer(run, c) for c in tried[v] if c.sil is not None and c.sil.mask.size > 4]
                      for v in spec.views}
            more = {v for v in spec.views if next_src[v] < len(sources[v])}
            _pending_choices[run.dir.name] = {
                "queue": queue, "more": more,
                "allowed": {v: {o["index"] for o in offers[v]} | ({LEAVE_OUT} if can_leave_out else set())
                            for v in spec.views}}
            run.status("choose", "pick the drawing each view is built from", done=False, offers=offers,
                       auto=auto, more=sorted(more), leave_out=can_leave_out)
            kind, arg = await queue.get()
            if kind == "more":
                cand, new, next_src[arg] = await _draw_view(run, esp, llm, spec, arg, sources[arg],
                                                            start=next_src[arg], once=True)
                tried[arg] += new
                if cand is not None and auto[arg] is None:
                    auto[arg] = cand.index
                continue
            return {v: next(c for c in tried[v] if c.index == i) for v, i in arg.items() if i != LEAVE_OUT}
    finally:
        _pending_choices.pop(run.dir.name, None)


def _record(run: Run, rec: dict) -> None:
    """Dev-mode trace of what the pipeline did with each Espresso output, keyed by call id."""
    with open(run.dir / "candidates.jsonl", "a") as f:
        f.write(json.dumps({"ts": round(time.time(), 3), **rec}, default=str) + "\n")


async def _evaluate(run: Run, llm, spec: ShapeSpec, view: str, i: int, prompt: str, svg: str,
                    call_id: str = "", label: str = "", from_image: bool = False) -> Candidate:
    label = label or f"wording {i + 1}"
    cand = await _evaluate_inner(run, llm, spec, view, i, prompt, svg, label, from_image)
    cand.call_id = call_id
    _record_evaluation(run, cand)
    return cand


def _record_evaluation(run: Run, c: Candidate) -> None:
    """The candidate's gates as they stand; a later record for the same call replaces it."""
    mask = f"masks/{c.view}_{c.index}.png"
    _record(run, {"event": "evaluated", "call_id": c.call_id, "view": c.view, "wording": c.index + 1,
                  "label": c.label, "from_image": c.from_image,
                  "gates": c.gates, "verdict": c.verdict, "passed": c.passed, "usable": c.usable,
                  "mask": mask if (run.dir / mask).exists() else None,
                  "render": c.png_file, "parts": c.sil.parts if c.sil else [],
                  "dropped": c.sil.dropped if c.sil else [],
                  "kept_back": c.sil.kept_back if c.sil else []})


def _render(svg: str) -> bytes:
    try:
        return silhouette.render_png(svg, long_side=768)
    except Exception:  # noqa: BLE001
        return b""


async def _evaluate_inner(run: Run, llm, spec: ShapeSpec, view: str, i: int, prompt: str, svg: str,
                          label: str, from_image: bool) -> Candidate:
    """Cheap deterministic gates first, then the visual check for every drawing that passes
    the hard ones, whatever the soft ones say: a drawing is never used unseen (18 of 22
    failed views used before this were never shown to the check). The pixel work runs in a
    thread so the server keeps answering while it does."""
    stem = f"{view}_{i}"
    (run.dir / "views" / f"{stem}.svg").write_text(svg)
    through = spec.symmetry == "prismatic" and view == "top"  # an opening goes right through
    sil, png = await asyncio.gather(asyncio.to_thread(silhouette.extract, svg, view, through),
                                    asyncio.to_thread(_render, svg))
    gates = dict(sil.gates)
    png_name = f"{stem}.png"
    if png:
        (run.dir / "views" / png_name).write_bytes(png)
    if sil.mask.size > 4:
        Image.fromarray(sil.mask).save(run.dir / "masks" / f"{stem}.png")
        gates["G6_aspect"] = _aspect_gate(spec, view, sil)
        if spec.symmetry == "axisymmetric" and view == "front":
            iou, _ = silhouette.mirror_iou(sil.mask)
            gates["G5_mirror"] = {"pass": iou >= 0.92, "iou": round(iou, 3)}
        elif spec.symmetry == "radial" and view == "front":
            # looser: legs drawn from a little above are not quite symmetric, and the view is
            # symmetrised before the legs are read
            iou, _ = silhouette.mirror_iou(sil.mask)
            gates["G5_mirror"] = {"pass": iou >= 0.85, "iou": round(iou, 3)}
        elif (ia := hull.symmetric_image_axis(spec, view)) is not None:
            # looser than axisymmetric: these views are symmetrised before the hull anyway
            iou = hull.view_mirror_iou(sil.mask, ia)
            gates["G5_mirror"] = {"pass": iou >= 0.85, "iou": round(iou, 3),
                                  "about": "left-right" if ia == 1 else "top-bottom"}
    cand = Candidate(view, i, prompt, f"views/{stem}.svg", f"views/{png_name}", gates, sil,
                     label=label, from_image=from_image)
    if cand.hard_failures or not png:
        failed = cand.hard_failures or ["render"]
        run.status("gate", f"{view} view: {label} failed {', '.join(failed)}")
        return cand
    run.status("judge", f"{view} view: checking {label}")
    try:
        v = await llm.judge(png, spec, view, from_image=from_image)
    except Exception as e:  # noqa: BLE001 - the check being down must not stop the run
        cand.gates["G5_visual"] = {"pass": True, "unchecked": True, "error": f"{type(e).__name__}: {str(e)[:150]}"}
        run.status("judge", f"{view} view: could not check {label} ({type(e).__name__}); using it unchecked")
        return cand
    cand.verdict = v.model_dump()
    cand.gates["G5_visual"] = {"pass": v.passed, "view_shown": v.view_shown, "reason": v.reason}
    if not v.passed:
        run.status("judge", f"{view} view: {label} rejected ({v.reason[:120]})")
    return cand


def _missing_message(spec: ShapeSpec, missing: list[str], tried: dict[str, list[Candidate]],
                     why: dict[str, str] | None = None) -> str:
    """Why the run stops, and what would let it through: a straight-on photo of each side."""
    parts = []
    for v in missing:
        if why and v in why:
            parts.append(f"{v}: {why[v]}")
        else:
            shown = ", ".join(c.shows() for c in tried.get(v, [])) or "nothing"
            parts.append(f"{v}: the drawings show {shown}")
    photos = "; ".join(f"the {v} taken {SEEN_FROM[v]}" for v in missing)
    return (f"Espresso could not draw a usable {' or '.join(missing)} view of {spec.object_phrase} "
            f"({'; '.join(parts)}). Add a straight-on photo of {photos}, and run again.")


def _volume(spec: ShapeSpec, sils: dict[str, silhouette.Silhouette], rd: Path) -> tuple:
    """The solid from the accepted views: (solid, notes, volume info, best-effort reasons).
    Plain CPU work: the caller runs it in a thread."""
    notes: list[str] = []
    best_effort: list[str] = []
    volume: dict = {}
    if spec.symmetry == "axisymmetric":
        c = sils["front"]
        prof = profile.radius_profile(c.mask, spec.bbox_mm.H)
        rim = any(RIM_PART.search(n or "") for n in c.dropped)
        prof, sq = profile.square_ends(prof, bottom_frac=0.08, top_frac=0.04 if rim else 0.0)
        W = round(prof.drawn_aspect * spec.bbox_mm.H, 2)
        spec.bbox_mm.W = spec.bbox_mm.D = W
        notes.append(f"width {W} mm taken from the drawing; height {spec.bbox_mm.H} mm from the spec")
        if sq.get("base_squared_mm"):
            notes.append(f"base arc flattened over {sq['base_squared_mm']} mm so the object stands flat")
        solid = solids.revolve(prof.z, prof.r, spec.interior)
    elif spec.symmetry == "prismatic":
        c = sils["top"]
        h, w = c.mask.shape
        long_mm = max(spec.bbox_mm.W, spec.bbox_mm.D)
        W, D = (long_mm, long_mm * h / w) if w >= h else (long_mm * w / h, long_mm)
        spec.bbox_mm.W, spec.bbox_mm.D = round(W, 2), round(D, 2)
        notes.append(f"footprint {W:.1f} x {D:.1f} mm from the drawing's proportions")
        contours = profile.mask_contours_mm(c.mask, W, D)
        solid = solids.extrude(contours, spec.bbox_mm.H, spec.interior)
    elif spec.symmetry == "radial":
        rb = radial.build(sils["front"].mask, spec)
        spec.bbox_mm.W, spec.bbox_mm.D = rb.W, rb.D
        Image.fromarray(rb.mask).save(rd / "masks" / "radial_front.png")
        volume = {"method": "radial legs from the front view", "mirror_axis": None,
                  "detail": f"{spec.radial_count} legs at {', '.join(f'{a:g}°' for a in rb.angles_deg)} "
                            f"from +X, {spec.body_outline} top",
                  "mirror_iou": {"front": rb.mirror_iou}, "gates": rb.gates,
                  "masks": {"front": "masks/radial_front.png"}}
        if not rb.gates["G9_reprojection"]["pass"]:
            best_effort.append(f"the solid matches only {rb.gates['G9_reprojection']['front']:.0%} of the "
                               f"front view: the legs may not be {spec.radial_count} evenly spaced")
        solid = rb.solid
    else:  # mirror and free: visual hull of the views
        rim_views = {v for v, c in sils.items() if any(RIM_PART.search(n or "") for n in c.dropped)}
        hb = hull.build({v: c.mask for v, c in sils.items()}, spec, rim_views)
        spec.bbox_mm.W, spec.bbox_mm.D = hb.W, hb.D
        for v, m in hb.masks.items():
            Image.fromarray(m).save(rd / "masks" / f"hull_{v}.png")
        volume = {"method": "visual hull", "mirror_axis": hb.axis, "flipped_views": hb.flipped,
                  "mirror_iou": hb.mirror_iou, "gates": hb.gates,
                  "masks": {v: f"masks/hull_{v}.png" for v in hb.masks}}
        g = hb.gates
        if not g.get("G7_cross_view", {"pass": True})["pass"]:
            best_effort.append(f"the views disagree on the size: top {g['G7_cross_view']['top_aspect']} against "
                               f"front and side {g['G7_cross_view']['front_side_aspect']} (more than 15 %); "
                               f"W and D fitted to all three")
        if not g["G9_reprojection"]["pass"]:
            worst = min((v for v in hull.VIEWS if v in g["G9_reprojection"]),
                        key=lambda v: g["G9_reprojection"][v])
            best_effort.append(f"views disagree: only {g['G9_reprojection'][worst]:.0%} of the {worst} "
                               f"view survives the other two")
        solid = hb.solid
    return solid, notes + solid.notes, volume, best_effort


async def run(description: str, *, spec: ShapeSpec | None = None, height_mm: float | None = None,
              layer_mm: float | None = None, run_dir: Path | None = None,
              emit: Callable[[str, str], None] | None = None,
              image: ReferenceImage | None = None, images: list[ReferenceImage] | None = None,
              image_views: list[str | None] | None = None, reference: bool = True,
              gemini_inputs: list[str] | None = None, choose: bool = False, route: str = "auto") -> dict:
    """`images` are reference photos of the user's own object (`image`: one photo): the
    planner sees them, each view a photo shows straight on is drawn from it first, and the
    viewer gets a labelled drawing of the first. `image_views`: the view the user says each
    photo shows (None: the planner decides). The description may then be empty.
    `reference`: also draw a picture for the viewer (the command line has no use for it).

    `route`: with a photo, "auto" first builds mirror, free and prismatic objects from parts fitted to
    Espresso's labelled drawing of the photo (parts_route.py) and draws the views only if
    that fails; "parts" tries that for any object and fails rather than fall back; "views"
    never tries it.

    `gemini_inputs` (a list, possibly empty) also builds the object the Gemini way once the
    F13 solid is done, from those pictures (see gemini_route.py), for comparison.
    `choose` pauses the run after the drawings (stage "choose") until the user picks one
    drawing per view through submit_choice(); otherwise the usable drawings are used."""
    if route not in ("auto", "parts", "views"):
        raise ValueError(f"route {route!r}: choose auto, parts or views")
    images = list(images or ([image] if image is not None else []))
    image_views = list(image_views or [])[:len(images)]
    image_views += [None] * (len(images) - len(image_views))
    if gemini_inputs is not None:
        gemini_inputs = gemini_route.ordered(gemini_inputs)  # a typo fails before any call
        reference = reference or "labelled" in gemini_inputs  # the route reads that picture
    settings = get_settings()
    rd = run_dir or new_run_dir(settings, description or "from photo")
    for sub in ("views", "masks"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    r = Run(rd, description, emit)
    t0 = time.time()
    result: dict = {"id": rd.name, "description": description, "status": "running"}
    photo_names = []
    for k, im in enumerate(images):
        name = (f"reference_image{'' if k == 0 else f'_{k + 1}'}."
                + {"image/png": "png", "image/webp": "webp"}.get(im.mime, "jpg"))
        (rd / name).write_bytes(im.data)
        photo_names.append(name)
    if photo_names:
        result["reference_image"] = photo_names[0]
        result["reference_images"] = photo_names

    try:
        llm = get_llm(settings)
        llm.trace_dir = rd  # every Gemini call logged to llm.jsonl with its time
        esp = EspressoClient.shared(settings)

        # 1-2. plan
        if spec is None:
            r.status("plan", "planning the shape")
            constraints = []
            if height_mm:
                constraints.append(f"height {height_mm} mm")
            if layer_mm:
                constraints.append(f"layer height {layer_mm} mm")
            planned = await (llm.plan(description, "; ".join(constraints) or "none", images=images,
                                      labels=image_views)
                             if images else llm.plan(description, "; ".join(constraints) or "none"))
            if isinstance(planned, Question):
                r.status("needs_input", planned.question, done=True)
                raise NeedsInput(planned.question)
            spec = planned
        if height_mm:
            spec.bbox_mm.H = float(height_mm)
        if layer_mm:
            spec.layer_height_mm = float(layer_mm)
        spec.layer_height_mm = spec.layer_height_mm or default_layer_height(spec.bbox_mm.H)
        # one view per photo: the planner's, overridden by what the user said
        pv = (list(spec.photo_views) + [None] * len(images))[:len(images)]
        pv = [spec.drawn_view(u) if u else spec.drawn_view(p) for u, p in zip(image_views, pv)]
        for k, v in enumerate(pv):  # two photos of one side: the first is used
            if v and v in pv[:k]:
                pv[k] = None
        spec.photo_views, spec.reference_view = pv, (pv[0] if pv else None)
        # spec.json is the plan and stays the plan; the built size goes in result.json
        (rd / "spec.json").write_text(spec.model_dump_json(indent=1))
        plan = spec.model_copy(deep=True)
        # the same plan under the name the Gemini route reads it from
        (rd / "plan.json").write_text(spec.model_dump_json(indent=1))
        result["spec"] = spec.model_dump()
        if not description:  # photo only: name the run after what the planner saw
            description = r.description = result["description"] = spec.object_phrase
        r.status("plan", f"{spec.symmetry}: {spec.object_phrase}")
        try_parts = bool(images) and (route == "parts" or (route == "auto" and spec.symmetry in ("mirror", "free", "prismatic")))
        for k, v in enumerate(pv if not try_parts else []):  # the parts route says what it does itself
            which = "your photo" if len(pv) == 1 else f"photo {k + 1}"
            r.status("plan", f"{which} shows the {v} view: that view is drawn from it first" if v else
                     f"{which} is not a straight-on view of a needed side: it shapes the plan, "
                     f"and the views are generated from it")

        if spec.symmetry not in SUPPORTED:
            raise NotImplementedError(
                f"'{spec.symmetry}' objects (no symmetry to lean on) are not built yet; "
                f"this version handles {sorted(SUPPORTED)}")

        # 3-5. draw + gates, all views in parallel; an isometric picture for the viewer alongside
        async def reference_picture():
            try:
                if images:  # the documented use: a labelled drawing of your own thing
                    d = await esp.draw(spec.object_phrase, image=images[0], labels=True, run_dir=rd,
                                       tag="reference picture · from your photo")
                else:
                    d = await esp.draw(esp_prompts.reference_prompt(spec), run_dir=rd, tag="reference picture")
                (rd / "views" / "reference.svg").write_text(d.svg)
                return "views/reference.svg"
            except EspressoError:
                return None

        # 2b. parts from Espresso's labelled drawing of the photo; the views only if that fails
        built_from_parts = None
        parts_notes: list[str] = []
        if try_parts:
            try:
                pr = await parts_route.build(esp, spec, images[0], rd, r.status)
            except KeyExpired:
                raise
            except Exception as e:  # noqa: BLE001 - the views route still works
                pr = parts_route.PartsResult(None, failed=f"{type(e).__name__}: {e}")
            if pr.solid is not None:
                built_from_parts = pr
                result["reference"] = "views/reference.svg"
            else:
                if route == "parts":
                    raise RuntimeError(f"parts from the labelled drawing failed: {pr.failed}")
                r.status("parts", f"not built from parts: {pr.failed}; drawing the views instead")
                parts_notes.append(f"parts from Espresso's labelled drawing tried and dropped: {pr.failed}")
                if pr.volume:
                    result["parts_attempt"] = pr.volume
        views = [] if built_from_parts else spec.views

        # 3a. with a photo: Gemini draws the object straight on from each side the views need
        generated: dict[str, ReferenceImage] = {}
        if images and views:
            r.status("generate", f"generating the {', '.join(views)} views from your photo")
            gen = ViewGenerator(settings)
            got = await asyncio.gather(*(gen.generate(images[0], spec, v, out_dir=rd / "generated")
                                         for v in views), return_exceptions=True)
            for v, g in zip(views, got):
                if isinstance(g, Exception):
                    r.status("generate", f"{v} view: generation failed ({str(g)[:160]})")
                else:
                    generated[v] = g
            result["generated_views"] = {v: f"generated/{v}.jpg" for v in generated}

        sources = {v: _sources(spec, v, [(k, images[k]) for k, p in enumerate(pv) if p == v], generated.get(v))
                   for v in views}
        outcomes = await asyncio.gather(*(_draw_view(r, esp, llm, spec, v, sources[v]) for v in views))
        # started only now so it never takes a request slot from a view; never blocks the solid
        ref_task = asyncio.create_task(reference_picture()) if reference else None
        tried = {v: t for v, (_, t, _) in zip(views, outcomes)}
        accepted = {v: c for v, (c, _, _) in zip(views, outcomes) if c is not None}
        next_src = {v: n for v, (_, _, n) in zip(views, outcomes)}
        best_effort: list[str] = []

        # which views the solid can do without: one of a hull object's three
        hull_object = spec.symmetry in ("mirror", "free") and not built_from_parts
        can_stand_in = hull_object and set(views) == set(hull.VIEWS)

        # 5b. the web app pauses: the user picks, view by view, the drawing the solid is built from
        by_user = False
        if choose and views:
            blank = [v for v in views if next_src[v] >= len(sources[v])
                     and not any(c.sil is not None and c.sil.mask.size > 4 for c in tried[v])]
            if blank and not (can_stand_in and len(blank) == 1):
                raise ViewsUnavailable(_missing_message(spec, blank, tried), blank)
            accepted = await _choose(r, esp, llm, spec, sources, tried, accepted, next_src, can_stand_in)
            by_user = True
        for v, c in accepted.items():
            _record(r, {"event": "accepted", "call_id": c.call_id, "view": v,
                        "chosen_by": "user" if by_user else "auto"})
            if by_user and not c.usable:
                best_effort.append(f"{v} view: you built from {c.label}, which fails {', '.join(c.hard_failures)}")
        result["candidates"] = {
            v: [{"index": c.index, "label": c.label, "from_image": c.from_image, "prompt": c.prompt,
                 "svg": c.svg_file, "png": c.png_file, "gates": c.gates, "usable": c.usable,
                 "accepted": c is accepted.get(v)} for c in t] for v, t in tried.items()}

        missing = [v for v in views if v not in accepted]
        if missing and not (can_stand_in and len(missing) == 1):
            raise ViewsUnavailable(_missing_message(spec, missing, tried), missing)
        for v in missing:
            _record(r, {"event": "left_out", "view": v})
            r.status("draw", f"{v} view: {'left out by you' if by_user else 'no usable drawing'}; "
                             f"the other two views make the shape")
            best_effort.append(f"{v} view: left out by you; stood in for from the other two views" if by_user else
                               f"{v} view: no usable drawing (the drawings show: "
                               f"{', '.join(c.shows() for c in tried[v]) or 'nothing'}); "
                               f"stood in for from the other two views")

        # cross-view check: the views must agree on the size and not be one picture twice
        cross = None
        if hull_object and len(accepted) >= 2:
            cross = hull.check_views({v: c.sil.mask for v, c in accepted.items()}, plan)
            if not cross["pass"]:
                s = cross["suspect"]
                dup = [k for k, iou in cross["overlap"].items() if s in k and iou > hull.SAME_DRAWING]
                why = (f"it is the same picture as the {dup[0].replace(s, '').strip('-')} view" if dup else
                       f"the views disagree on the size {max(cross['size_ratio'], 1 / cross['size_ratio']):.1f}x, "
                       f"and it is furthest from the planned proportions")
                if can_stand_in and not missing:
                    _record(r, {"event": "left_out", "view": s, "cross_view": cross})
                    r.status("draw", f"{s} view left out: {why}")
                    del accepted[s]
                    for c in result["candidates"][s]:
                        c["accepted"] = False
                    missing.append(s)
                    best_effort.append(f"{s} view left out: {why}; stood in for from the other two views")
                else:
                    raise ViewsUnavailable(_missing_message(spec, missing + [s], tried, {s: why}), missing + [s])
        for v, c in accepted.items():
            if c.gates["G5_visual"].get("unchecked"):
                best_effort.append(f"{v} view: the visual check could not run; {c.label} used unchecked")
            if not c.gates.get("G13_complete", {"pass": True})["pass"]:
                best_effort.append(f"{v} view: {c.label} has {c.gates['G13_complete']['parts']} parts, "
                                   f"Espresso's limit, so parts may be missing")

        # 6. volume, 7. mesh, 8. slices: CPU work, in a thread so the server keeps answering
        r.status("volume", "building the solid")
        if built_from_parts:
            solid, notes, volume, more = (built_from_parts.solid, list(built_from_parts.solid.notes),
                                          built_from_parts.volume, [])
            spec.bbox_mm.W, spec.bbox_mm.D, spec.bbox_mm.H = built_from_parts.bbox_mm
        else:
            solid, notes, volume, more = await asyncio.to_thread(
                _volume, spec, {v: c.sil for v, c in accepted.items()}, rd)
        notes = parts_notes + notes
        best_effort += more
        for v, c in accepted.items():
            if c.soft_failures:
                notes.append(f"{v} view: {c.label} used; outside the soft limits of {', '.join(c.soft_failures)}")
        if volume and cross:
            volume["cross_view"] = cross
        r.status("mesh", "meshing")
        mesh = await asyncio.to_thread(export.export, solid.manifold, rd)
        mesh["gates"] = {"G8_mesh": {"pass": mesh["watertight"] and mesh["bodies"] == 1,
                                     "watertight": mesh["watertight"], "bodies": mesh["bodies"]}}
        if not mesh["gates"]["G8_mesh"]["pass"]:
            best_effort.append(f"the mesh is not one closed body (watertight: {mesh['watertight']}, "
                               f"bodies: {mesh['bodies']}): a slicer may need to repair it")

        r.status("slice", f"cutting layers of {spec.layer_height_mm} mm")
        manifest = await asyncio.to_thread(slicing.slice_solid, solid.manifold, spec.layer_height_mm,
                                           rd / "slices", spec.digest())

        status = "best_effort" if best_effort else "ok"
        result.update({
            "status": status,
            "spec": spec.model_dump(),
            "planned_bbox_mm": plan.bbox_mm.model_dump(),
            "views": {v: {"svg": c.svg_file, "png": c.png_file, "prompt": c.prompt, "gates": c.gates,
                          "from_image": c.from_image} for v, c in accepted.items()},
            "stood_in": missing,
            "reference": result.get("reference"),  # set already when the parts route drew it
            "mesh": mesh,
            "volume": volume or None,
            "slices": {"dir": "slices", "manifest": "slices/manifest.json",
                       "layer_count": manifest["layer_count"], "gates": manifest["gates"]},
            "notes": notes,
            "best_effort": best_effort,
            "seconds": round(time.time() - t0, 1),
        })
        (rd / "result.json").write_text(json.dumps(result, indent=1))
        _write_report(rd, result)
        r.status("done", f"{manifest['layer_count']} layers, {status}", done=True, result="result.json")

        gem_task = None
        if gemini_inputs is not None:
            async def gemini_variant():
                if "labelled" in gemini_inputs:  # needs the labelled drawing: wait for it, never cancel it
                    await asyncio.wait({ref_task}, timeout=150)
                return await gemini_route.run_variant(rd, gemini_inputs, llm=llm)
            gem_task = asyncio.create_task(gemini_variant())

        # the isometric picture is a bonus for the viewer: attach it when it arrives
        if ref_task is not None:
            try:
                result["reference"] = await asyncio.wait_for(ref_task, timeout=150)
            except asyncio.TimeoutError:
                result["reference"] = None
            if result["reference"]:
                (rd / "result.json").write_text(json.dumps(result, indent=1))
                r.status("done", f"{manifest['layer_count']} layers, {status}", done=True,
                         result="result.json", reference=result["reference"])
        if gem_task is not None:
            result["gemini_variant"] = await gem_task  # kept in variants/, not in result.json
        return result

    except NeedsInput:
        raise
    except KeyExpired as e:
        r.status("error", "Espresso key expired: get a new one and update ESPRESSO_API_KEY in .env",
                 done=True, error=str(e))
        raise
    except ViewsUnavailable as e:
        result.update({"status": "failed", "error": str(e), "missing_views": e.missing})
        (rd / "result.json").write_text(json.dumps(result, indent=1, default=str))
        r.status("error", str(e), done=True, error="ViewsUnavailable", missing_views=e.missing)
        raise
    except Exception as e:  # noqa: BLE001 - record any failure in the run, then re-raise
        result.update({"status": "failed", "error": f"{type(e).__name__}: {e}"})
        (rd / "result.json").write_text(json.dumps(result, indent=1, default=str))
        r.status("error", str(e)[:300], done=True, error=type(e).__name__)
        raise


def _mesh_and_slices(r: Run, spec: ShapeSpec, solid: solids.Solid, best_effort: list[str]) -> tuple[dict, dict]:
    """Steps 7-8: mesh files and one SVG per layer, both from the same solid."""
    r.status("mesh", "meshing")
    mesh = export.export(solid.manifold, r.dir)
    ok = mesh["watertight"] and mesh["bodies"] == 1
    mesh["gates"] = {"G8_mesh": {"pass": ok, "watertight": mesh["watertight"], "bodies": mesh["bodies"]}}
    if not ok:
        best_effort.append(f"mesh is not one watertight body (watertight {mesh['watertight']}, "
                           f"{mesh['bodies']} bodies): check it before printing")
    r.status("slice", f"cutting layers of {spec.layer_height_mm} mm")
    manifest = slicing.slice_solid(solid.manifold, spec.layer_height_mm, r.dir / "slices", spec.digest())
    return mesh, manifest


# ---------------------------------------------------------------------------- rebuild

# A face of the view cube -> the view it gives, and how its drawing is mirrored onto that
# view: seen from the back, the front is mirrored left-right; seen from below, the top is
# mirrored top-bottom.
FACES = {"front": ("front", None), "back": ("front", "lr"), "right": ("side", None),
         "left": ("side", "lr"), "top": ("top", None), "bottom": ("top", "ud")}
FACE_OF_VIEW = {"front": "front", "side": "right", "top": "top"}
OPPOSITE = {"front": "back", "right": "left", "top": "bottom"}


@dataclass
class FaceEdit:
    """One drawing put on one face of the view cube, with the parts the user removed."""
    face: str
    svg: str
    drop: list[str] = field(default_factory=list)
    source: str = ""  # where the drawing came from, for the record
    rotate: int = 0   # clockwise degrees, a quarter turn at a time, as the drawing is seen on the face


def _flip(sil: silhouette.Silhouette, how: str | None) -> silhouette.Silhouette:
    if not how:
        return sil
    f = (lambda a: a[:, ::-1]) if how == "lr" else (lambda a: a[::-1])
    return silhouette.Silhouette(np.ascontiguousarray(f(sil.mask)), np.ascontiguousarray(f(sil.full_mask)),
                                 sil.bbox_px, sil.aspect, sil.parts, sil.dropped, sil.gates)


def faces_by_view(spec: ShapeSpec, faces: list[FaceEdit]) -> dict[str, list[FaceEdit]]:
    """The cube's faces grouped by the view they give. A face and its opposite (front and
    back) both give one view, and the same drawing may sit on any number of faces.
    ValueError, in words for the user, when a view the object needs has no face."""
    by_view: dict[str, list[FaceEdit]] = {}
    seen: set[str] = set()
    for fe in faces:
        if fe.face not in FACES:
            raise ValueError(f"unknown face {fe.face!r}")
        if fe.face in seen:
            raise ValueError(f"the {fe.face} face is listed twice")
        seen.add(fe.face)
        by_view.setdefault(FACES[fe.face][0], []).append(fe)
    need = {"axisymmetric": [("front", "side")], "prismatic": [("top",)],
            "mirror": [("front",), ("top",)] + ([] if spec.appendage else [("side",)]),
            "free": [("front",), ("side",), ("top",)]}[spec.symmetry]
    for alts in need:
        if not any(v in by_view for v in alts):
            pairs = [f"{FACE_OF_VIEW[v]} (or {OPPOSITE[FACE_OF_VIEW[v]]})" for v in alts]
            raise ValueError(f"a {spec.symmetry} object needs a drawing on the {' or '.join(pairs)} face")
    return by_view


def _combine(view: str, sils: list[silhouette.Silhouette]) -> silhouette.Silhouette:
    """Two faces along one line of sight (front and back, already mirrored onto the front):
    the solid can only fill what both outlines show, so the view is their intersection, each
    stretched to the first one's frame."""
    if len(sils) == 1:
        return sils[0]
    h, w = sils[0].mask.shape
    m = sils[0].mask.copy()
    for s in sils[1:]:
        m &= np.asarray(Image.fromarray(s.mask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
    if not m.any():
        raise ValueError(f"the drawings for the {view} view do not overlap at all")
    ys, xs = np.nonzero(m)
    m = np.ascontiguousarray(m[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    dropped = sorted({n for s in sils for n in s.dropped})
    return silhouette.Silhouette(m, m, (0, 0, m.shape[1], m.shape[0]), m.shape[1] / m.shape[0],
                                 sils[0].parts, dropped, sils[0].gates)


def rebuild(parent_id: str, faces: list[FaceEdit], *, run_dir: Path | None = None,
            emit: Callable[[str, str], None] | None = None) -> dict:
    """Build again from drawings the user arranged on the view cube and edited: no Espresso,
    no planner. The parent's spec is kept; the user's choice of parts replaces the name rule
    (a white oval on a mug's top is the empty opening, not a lid, and the user can say so).
    Gates are recorded but do not reject anything: the user has looked at the drawings."""
    settings = get_settings()
    parent = settings.runs_dir / parent_id
    spec = ShapeSpec(**json.loads((parent / "spec.json").read_text()))
    pres = json.loads((parent / "result.json").read_text()) if (parent / "result.json").exists() else {}
    description = pres.get("description") or spec.object_phrase
    rd = run_dir or new_run_dir(settings, f"{description} edited")
    for sub in ("views", "masks"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    r = Run(rd, description, emit)
    t0 = time.time()
    result: dict = {"id": rd.name, "description": description, "status": "running",
                    "edited_from": parent_id, "edited_from_root": pres.get("edited_from_root") or parent_id}
    for key in ("reference_image", "generated_views"):
        if pres.get(key):  # pictures stay in the parent run; point at them
            result[key] = pres[key]
            result.setdefault("assets_from", pres.get("assets_from") or parent_id)
    (rd / "spec.json").write_text(spec.model_dump_json(indent=1))  # the plan, so this run can be edited again
    try:
        by_view = faces_by_view(spec, faces)
        r.status("plan", f"rebuilding from your edits: {', '.join(f'{fe.face} face' for fe in faces)}")
        sils: dict[str, silhouette.Silhouette] = {}
        result["views"], result["faces"] = {}, {}
        for view, group in by_view.items():
            per_face = []
            for fe in group:
                svg, removed = silhouette.remove_parts(fe.svg, set(fe.drop))
                svg = silhouette.rotate_svg(svg, fe.rotate)  # turned as on the face, before its mirror
                stem = f"{fe.face}_edited"
                (rd / "views" / f"{stem}.svg").write_text(svg)
                (rd / "views" / f"{stem}_source.svg").write_text(fe.svg)
                (rd / "views" / f"{stem}.png").write_bytes(silhouette.render_png(svg, long_side=768))
                sil = silhouette.extract(svg, view, name_rule=False)
                if sil.mask.size <= 4 or not sil.mask.any():
                    raise ValueError(f"the {fe.face} face's drawing has nothing left to build from")
                sil.dropped = removed  # the user's removals: a removed rim oval squares the rim
                per_face.append(_flip(sil, FACES[fe.face][1]))
                result["faces"][fe.face] = {"view": view, "source": fe.source, "drop": fe.drop, "rotate": fe.rotate,
                                            "source_svg": f"views/{stem}_source.svg", "removed": removed}
                r.status("draw", f"{view} view from the {fe.face} face"
                         + (f", without {', '.join(removed)}" if removed else ""))
            sil = _combine(view, per_face)
            Image.fromarray(sil.mask).save(rd / "masks" / f"{view}_edited.png")
            gates = dict(sil.gates)
            gates["G6_aspect"] = _aspect_gate(spec, view, sil)
            sils[view] = sil
            first = group[0].face
            names = " and ".join(fe.face for fe in group)
            result["views"][view] = {"svg": f"views/{first}_edited.svg", "png": f"views/{first}_edited.png",
                                     "prompt": f"your edit on the {names} face{'s' if len(group) > 1 else ''}",
                                     "gates": gates, "from_image": False, "face": names}
            if len(group) > 1:
                r.status("draw", f"{view} view: the {names} faces combined (what both show)")

        best_effort: list[str] = []
        r.status("volume", "building the solid")
        solid, notes, volume, more = _volume(spec, sils, rd)
        best_effort += more
        mesh, manifest = _mesh_and_slices(r, spec, solid, best_effort)
        status = "best_effort" if best_effort else "ok"
        result.update({
            "status": status, "spec": spec.model_dump(), "mesh": mesh, "volume": volume or None,
            "slices": {"dir": "slices", "manifest": "slices/manifest.json",
                       "layer_count": manifest["layer_count"], "gates": manifest["gates"]},
            "notes": [f"rebuilt from your edits of {parent_id}"] + notes, "best_effort": best_effort,
            "seconds": round(time.time() - t0, 1),
        })
        (rd / "result.json").write_text(json.dumps(result, indent=1))
        _write_report(rd, result)
        r.status("done", f"{manifest['layer_count']} layers, {status}", done=True, result="result.json")
        return result
    except Exception as e:  # noqa: BLE001 - record any failure in the run, then re-raise
        result.update({"status": "failed", "error": f"{type(e).__name__}: {e}"})
        (rd / "result.json").write_text(json.dumps(result, indent=1, default=str))
        r.status("error", str(e)[:300], done=True, error=type(e).__name__)
        raise


def _write_report(rd: Path, res: dict) -> None:
    s = res["spec"]
    b, p = s["bbox_mm"], res.get("planned_bbox_mm") or s["bbox_mm"]
    lines = [
        f"# {res['description']}", "",
        f"Status: **{res['status']}** in {res['seconds']} s", "",
        f"- Object phrase: {s['object_phrase']}",
        f"- Symmetry: {s['symmetry']}, views: {', '.join(s['views'])}"
        + (f" (stood in for: {', '.join(res['stood_in'])})" if res.get("stood_in") else ""),
        f"- Size: {b['W']} x {b['D']} x {b['H']} mm as built; planned {p['W']} x {p['D']} x {p['H']} mm "
        f"({s['size_source']})",
        f"- Interior: {s['interior']['type']}" + (f", wall {s['interior']['wall_mm']} mm" if s['interior']['type'] == 'hollow' else ""),
        f"- Layers: {res['slices']['layer_count']} x {s['layer_height_mm']} mm",
    ]
    pvs = s.get("photo_views") or []
    for k, name in enumerate(res.get("reference_images") or []):
        v = pvs[k] if k < len(pvs) else None
        traced = v and res["views"].get(v, {}).get("from_image")
        lines.append(f"- Reference photo: [{name}]({name}), "
                     + (f"traced for the {v} view" if traced else "used for the plan only"))
    gen = res.get("generated_views") or {}
    if gen:
        lines.append("- Generated views (Gemini, from the photo): " + ", ".join(f"[{v}]({p})" for v, p in gen.items()))
    lines += ["", "## Accepted views", ""]
    for v, info in res["views"].items():
        src = " (drawn from the reference photo)" if info.get("from_image") else ""
        lines += [f"### {v}", f"Prompt{src}: `{info['prompt']}`", "", f"![{v}]({info['png']})", "", "| Gate | Pass | Detail |", "| --- | --- | --- |"]
        for g, d in info["gates"].items():
            detail = ", ".join(f"{k}={val}" for k, val in d.items() if k != "pass")
            lines.append(f"| {g} | {'yes' if d.get('pass') else 'NO'} | {detail} |")
        lines.append("")
    vol = res.get("volume")
    if vol:
        how = (f"mirror plane {vol['mirror_axis'].upper()} = 0" if vol.get("mirror_axis")
               else vol.get("detail") or "no mirror plane")
        flipped = " and ".join(vol.get("flipped_views") or [])
        lines += ["## Volume", "", f"- Method: {vol['method']}, {how}"
                  + (f"; mirrored to agree with the top view: {flipped}" if flipped else ""), "",
                  "| Gate | Pass | Detail |", "| --- | --- | --- |"]
        for g, d in vol["gates"].items():
            detail = ", ".join(f"{k}={val}" for k, val in d.items() if k != "pass")
            lines.append(f"| {g} | {'yes' if d.get('pass') else 'NO'} | {detail} |")
        cv = vol.get("cross_view")
        if cv:
            detail = ", ".join(f"{k}={val}" for k, val in cv.items() if k != "pass")
            lines.append(f"| cross-view | {'yes' if cv['pass'] else 'NO'} | {detail} |")
        lines.append("")
        files = vol.get("files") or {}
        for key, title in (("fit", "The fitted parts with Espresso's face outlines"),
                           ("round_trip", "Espresso's drawing of the 3D model")):
            if key in files:
                lines += [f"### {title}", "", f"![{key}]({files[key]})", ""]
    m = res["mesh"]
    lines += ["## Mesh", "", f"- Watertight: {m['watertight']}, bodies: {m['bodies']}, triangles: {m['triangles']}",
              f"- Volume: {m['volume_mm3']} mm3", ""]
    g11 = res["slices"]["gates"]["G11_continuity"]["flagged_layers"]
    if g11:
        lines += [f"Layers with an area jump over 25 %: {g11}", ""]
    if res["notes"] or res["best_effort"]:
        lines += ["## Notes", ""] + [f"- {n}" for n in res["notes"] + res["best_effort"]]
    (rd / "report.md").write_text("\n".join(lines) + "\n")
    try:
        report_pdf.write_pdf(rd, res)
    except Exception as e:  # noqa: BLE001 - the PDF is a view of the run; never fail the run over it
        log.warning("report.pdf not written for %s: %s", rd.name, e)
