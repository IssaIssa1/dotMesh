"""One run: description -> spec -> views -> solid -> mesh + slices + report.

Every artefact lands in runs/<id>/; status.json is rewritten at each stage so a UI can poll.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .config import Settings, get_settings
from .espresso import prompts as esp_prompts
from .espresso.client import EspressoClient, EspressoError, ImageRejected, KeyExpired, UnsupportedRequest
from .espresso.reference_image import ReferenceImage
from .geometry import export, hull, parts_hull, profile, slicing, solids
from .llm.gemini import get_llm
from .llm.views import ViewGenerator
from .spec import Question, ShapeSpec, default_layer_height
from .vision import silhouette

SUPPORTED = {"axisymmetric", "prismatic", "mirror"}
RIM_PART = re.compile(r"\b(opening|interior|inside|rim|mouth)\b", re.I)


class NeedsInput(Exception):
    def __init__(self, question: str):
        super().__init__(question)
        self.question = question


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
    width/depth for top."""
    b = spec.bbox_mm
    expected = {"front": b.W / b.H, "side": b.D / b.H, "top": b.W / b.D}[view]
    ratio = sil.aspect / expected
    return {"pass": 1 / 1.3 <= ratio <= 1.3, "drawn": round(sil.aspect, 3), "expected": round(expected, 3)}


async def _try_view(run: Run, esp: EspressoClient, llm, spec: ShapeSpec, view: str,
                    window: int = 2, image: ReferenceImage | None = None,
                    image_label: str = "the photo") -> tuple[Candidate | None, list[Candidate]]:
    """Draw candidates `window` at a time and accept the first that passes every gate.
    Drawings take 10 s to minutes, so waiting on one at a time is the slow path.

    `image` is a picture that shows this view straight on (a view generated from the user's
    photo, or the photo itself); it goes first, since Espresso draws a picture from its own
    viewpoint whatever the words ask. The wordings stay behind it, so a traced drawing that
    fails a gate falls back to words."""
    tried: list[Candidate] = []
    words = esp_prompts.wordings(spec, view)
    # (prompt, image, label for messages, tag for the call log)
    sources: list[tuple[str, ReferenceImage | None, str, str]] = [
        (w, None, f"wording {n + 1}", f"{view} · wording {n + 1}") for n, w in enumerate(words)]
    if image is not None:
        sources.insert(0, (esp_prompts.image_prompt(spec), image, image_label, f"{view} · from {image_label}"))
    pending: dict[asyncio.Task, int] = {}
    nxt = 0

    def launch():
        nonlocal nxt
        while nxt < len(sources) and len(pending) < window:
            prompt, img, label, tag = sources[nxt]
            run.status("draw", f"{view} view: tracing {label}" if img else
                       f"{view} view: drawing {label} of {len(words)}", view=view)
            pending[asyncio.create_task(esp.draw(prompt, image=img, run_dir=run.dir, tag=tag))] = nxt
            nxt += 1

    launch()
    try:
        while pending:
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                i = pending.pop(task)
                prompt, img, label, _ = sources[i]
                try:
                    d = task.result()
                except (UnsupportedRequest, ImageRejected) as e:
                    run.status("draw", f"{view} view: Espresso could not draw {label}"
                               + (f" ({e.message[:120]})" if img else ""))
                    continue
                cand = await _evaluate(run, llm, spec, view, i, prompt, d.svg, d.call_id,
                                       label=label, from_image=img is not None)
                tried.append(cand)
                if cand.passed:
                    _record(run, {"event": "accepted", "call_id": cand.call_id, "view": view})
                    return cand, tried
            launch()
    finally:
        for task in pending:
            task.cancel()
    return None, tried


def _record(run: Run, rec: dict) -> None:
    """Dev-mode trace of what the pipeline did with each Espresso output, keyed by call id."""
    with open(run.dir / "candidates.jsonl", "a") as f:
        f.write(json.dumps({"ts": round(time.time(), 3), **rec}, default=str) + "\n")


async def _evaluate(run: Run, llm, spec: ShapeSpec, view: str, i: int, prompt: str, svg: str,
                    call_id: str = "", label: str = "", from_image: bool = False) -> Candidate:
    label = label or f"wording {i + 1}"
    cand = await _evaluate_inner(run, llm, spec, view, i, prompt, svg, label, from_image)
    cand.call_id = call_id
    _record(run, {"event": "evaluated", "call_id": call_id, "view": view, "wording": i + 1,
                  "label": label, "from_image": from_image,
                  "gates": cand.gates, "verdict": cand.verdict, "passed": cand.passed,
                  "mask": f"masks/{view}_{i}.png" if (run.dir / "masks" / f"{view}_{i}.png").exists() else None,
                  "render": cand.png_file, "parts": cand.sil.parts if cand.sil else [],
                  "dropped": cand.sil.dropped if cand.sil else []})
    return cand


async def _evaluate_inner(run: Run, llm, spec: ShapeSpec, view: str, i: int, prompt: str, svg: str,
                          label: str, from_image: bool) -> Candidate:
    """Cheap deterministic gates first; the LLM visual check only if those pass."""
    stem = f"{view}_{i}"
    (run.dir / "views" / f"{stem}.svg").write_text(svg)
    sil = silhouette.extract(svg, view)
    gates = dict(sil.gates)
    png_name = f"{stem}.png"
    try:
        png = silhouette.render_png(svg, long_side=768)
        (run.dir / "views" / png_name).write_bytes(png)
    except Exception:  # noqa: BLE001
        png = b""
    if sil.mask.size > 4:
        Image.fromarray(sil.mask).save(run.dir / "masks" / f"{stem}.png")
        gates["G6_aspect"] = _aspect_gate(spec, view, sil)
        if spec.symmetry == "axisymmetric" and view == "front":
            iou, _ = silhouette.mirror_iou(sil.mask)
            gates["G5_mirror"] = {"pass": iou >= 0.92, "iou": round(iou, 3)}
        elif (ia := hull.symmetric_image_axis(spec, view)) is not None:
            # looser than axisymmetric: these views are symmetrised before the hull anyway
            iou = hull.view_mirror_iou(sil.mask, ia)
            gates["G5_mirror"] = {"pass": iou >= 0.85, "iou": round(iou, 3),
                                  "about": "left-right" if ia == 1 else "top-bottom"}
    cand = Candidate(view, i, prompt, f"views/{stem}.svg", f"views/{png_name}", gates, sil,
                     label=label, from_image=from_image)
    if not cand.passed:
        failed = [k for k, g in gates.items() if not g.get("pass")]
        run.status("gate", f"{view} view: {label} failed {', '.join(failed)}")
        return cand
    if png:
        run.status("judge", f"{view} view: checking {label}")
        v = await llm.judge(png, spec, view, from_image=from_image)
        cand.verdict = v.model_dump()
        cand.gates["G5_visual"] = {"pass": v.passed, "view_shown": v.view_shown, "reason": v.reason}
        if not v.passed:
            run.status("judge", f"{view} view: {label} rejected ({v.reason[:120]})")
    return cand


async def run(description: str, *, spec: ShapeSpec | None = None, height_mm: float | None = None,
              layer_mm: float | None = None, run_dir: Path | None = None,
              emit: Callable[[str, str], None] | None = None,
              image: ReferenceImage | None = None) -> dict:
    """`image` is a reference photo of the user's own object: the planner sees it, the view
    it shows straight on is drawn from it, and the viewer gets a labelled drawing of it.
    The description may then be empty."""
    settings = get_settings()
    rd = run_dir or new_run_dir(settings, description or "from photo")
    for sub in ("views", "masks"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    r = Run(rd, description, emit)
    t0 = time.time()
    result: dict = {"id": rd.name, "description": description, "status": "running"}
    if image is not None:
        name = "reference_image." + {"image/png": "png", "image/webp": "webp"}.get(image.mime, "jpg")
        (rd / name).write_bytes(image.data)
        result["reference_image"] = name

    try:
        llm = get_llm(settings)
        esp = EspressoClient.shared(settings)

        # 1-2. plan
        if spec is None:
            r.status("plan", "planning the shape")
            constraints = []
            if height_mm:
                constraints.append(f"height {height_mm} mm")
            if layer_mm:
                constraints.append(f"layer height {layer_mm} mm")
            planned = await llm.plan(description, "; ".join(constraints) or "none", image=image)
            if isinstance(planned, Question):
                r.status("needs_input", planned.question, done=True)
                raise NeedsInput(planned.question)
            spec = planned
        if height_mm:
            spec.bbox_mm.H = float(height_mm)
        if layer_mm:
            spec.layer_height_mm = float(layer_mm)
        spec.layer_height_mm = spec.layer_height_mm or default_layer_height(spec.bbox_mm.H)
        (rd / "spec.json").write_text(spec.model_dump_json(indent=1))
        result["spec"] = spec.model_dump()
        if not description:  # photo only: name the run after what the planner saw
            description = r.description = result["description"] = spec.object_phrase
        r.status("plan", f"{spec.symmetry}: {spec.object_phrase}")

        if spec.symmetry not in SUPPORTED:
            raise NotImplementedError(
                f"'{spec.symmetry}' objects (no symmetry to lean on) are not built yet; "
                f"this version handles {sorted(SUPPORTED)}")

        # 3-5. draw + gates, all views in parallel; an isometric picture for the viewer alongside
        async def reference():
            try:
                if image is not None:  # the documented use: a labelled drawing of your own thing
                    d = await esp.draw(spec.object_phrase, image=image, labels=True, run_dir=rd,
                                       tag="reference picture · from your photo")
                else:
                    d = await esp.draw(esp_prompts.reference_prompt(spec), run_dir=rd, tag="reference picture")
                (rd / "views" / "reference.svg").write_text(d.svg)
                return "views/reference.svg"
            except EspressoError:
                return None

        # 3a. with a photo: generate a straight-on picture of the object for every needed view
        generated: dict[str, ReferenceImage] = {}
        if image is not None:
            r.status("generate", f"generating the {', '.join(spec.views)} views from your photo")
            gen = ViewGenerator(settings)
            got = await asyncio.gather(*(gen.generate(image, spec, v, out_dir=rd / "generated")
                                         for v in spec.views), return_exceptions=True)
            for v, g in zip(spec.views, got):
                if isinstance(g, Exception):
                    r.status("generate", f"{v} view: generation failed ({str(g)[:160]})")
                else:
                    generated[v] = g
            result["generated_views"] = {v: f"generated/{v}.jpg" for v in generated}

        def traced(v: str) -> tuple[ReferenceImage | None, str]:
            if v in generated:
                return generated[v], "the generated view"
            if image is not None and spec.reference_view == v:
                return image, "the photo"
            return None, ""

        outcomes = await asyncio.gather(*(
            _try_view(r, esp, llm, spec, v, image=traced(v)[0], image_label=traced(v)[1] or "the photo")
            for v in spec.views))
        # started only now so it never takes a request slot from a view; never blocks the solid
        ref_task = asyncio.create_task(reference())
        accepted: dict[str, Candidate] = {}
        best_effort = []
        result["candidates"] = {}
        for view, (cand, tried) in zip(spec.views, outcomes):
            result["candidates"][view] = [
                {"index": c.index, "label": c.label, "from_image": c.from_image, "prompt": c.prompt,
                 "svg": c.svg_file, "png": c.png_file, "gates": c.gates, "accepted": c is cand} for c in tried]
            if cand is None:
                usable = [c for c in tried if c.sil is not None and c.sil.mask.size > 4]
                if not usable:
                    raise RuntimeError(f"no usable drawing for the {view} view")
                cand = max(usable, key=lambda c: c.score)
                _record(r, {"event": "accepted", "call_id": cand.call_id, "view": view, "best_effort": True})
                best_effort.append(f"{view} view: no candidate passed every gate; used {cand.label}")
            accepted[view] = cand

        solid, notes, volume = _volume(r, spec, {v: c.sil for v, c in accepted.items()}, best_effort)
        mesh, manifest = _mesh_and_slices(r, spec, solid, best_effort)

        status = "best_effort" if best_effort else "ok"
        result.update({
            "status": status,
            "spec": spec.model_dump(),
            "views": {v: {"svg": c.svg_file, "png": c.png_file, "prompt": c.prompt, "gates": c.gates,
                          "from_image": c.from_image} for v, c in accepted.items()},
            "reference": None,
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

        # the isometric picture is a bonus for the viewer: attach it when it arrives
        try:
            result["reference"] = await asyncio.wait_for(ref_task, timeout=150)
        except asyncio.TimeoutError:
            result["reference"] = None
        if result["reference"]:
            (rd / "result.json").write_text(json.dumps(result, indent=1))
            r.status("done", f"{manifest['layer_count']} layers, {status}", done=True,
                     result="result.json", reference=result["reference"])
        return result

    except NeedsInput:
        raise
    except KeyExpired as e:
        r.status("error", "Espresso key expired: get a new one and update ESPRESSO_API_KEY in .env",
                 done=True, error=str(e))
        raise
    except Exception as e:  # noqa: BLE001 - record any failure in the run, then re-raise
        result.update({"status": "failed", "error": f"{type(e).__name__}: {e}"})
        (rd / "result.json").write_text(json.dumps(result, indent=1, default=str))
        r.status("error", str(e)[:300], done=True, error=type(e).__name__)
        raise


def _volume(r: Run, spec: ShapeSpec, sils: dict[str, silhouette.Silhouette],
            best_effort: list[str]) -> tuple[solids.Solid, list[str], dict]:
    """Step 6: the accepted silhouettes -> a solid, by the spec's symmetry class. Writes the
    final spec (W and D come from the drawings)."""
    rd = r.dir
    r.status("volume", "building the solid")
    notes: list[str] = []
    volume: dict = {}
    if spec.symmetry == "axisymmetric":
        sil = sils.get("front") or sils["side"]  # a round object looks the same from the side
        prof = profile.radius_profile(sil.mask, spec.bbox_mm.H)
        rim = any(RIM_PART.search(n or "") for n in sil.dropped)
        prof, sq = profile.square_ends(prof, bottom_frac=0.08, top_frac=0.04 if rim else 0.0)
        W = round(prof.drawn_aspect * spec.bbox_mm.H, 2)
        spec.bbox_mm.W = spec.bbox_mm.D = W
        notes.append(f"width {W} mm taken from the drawing; height {spec.bbox_mm.H} mm from the spec")
        if sq.get("base_squared_mm"):
            notes.append(f"base arc flattened over {sq['base_squared_mm']} mm so the object stands flat")
        solid = solids.revolve(prof.z, prof.r, spec.interior)
    elif spec.symmetry == "prismatic":
        sil = sils["top"]
        h, w = sil.mask.shape
        long_mm = max(spec.bbox_mm.W, spec.bbox_mm.D)
        W, D = (long_mm, long_mm * h / w) if w >= h else (long_mm * w / h, long_mm)
        spec.bbox_mm.W, spec.bbox_mm.D = round(W, 2), round(D, 2)
        notes.append(f"footprint {W:.1f} x {D:.1f} mm from the drawing's proportions")
        contours = profile.mask_contours_mm(sil.mask, W, D)
        solid = solids.extrude(contours, spec.bbox_mm.H, spec.interior)
    else:  # mirror: visual hull of the three views
        rim_views = {v for v, sil in sils.items() if any(RIM_PART.search(n or "") for n in sil.dropped)}
        hb = hull.build({v: sil.mask for v, sil in sils.items()}, spec, rim_views)
        spec.bbox_mm.W, spec.bbox_mm.D = hb.W, hb.D
        for v, m in hb.masks.items():
            Image.fromarray(m).save(rd / "masks" / f"hull_{v}.png")
        volume = {"method": "visual hull", "mirror_axis": hb.axis, "flipped_view": hb.flipped,
                  "mirror_iou": hb.mirror_iou, "gates": hb.gates,
                  "masks": {v: f"masks/hull_{v}.png" for v in hb.masks}}
        g = hb.gates
        if not g.get("G7_cross_view", {"pass": True})["pass"]:
            best_effort.append(f"top view proportions ({g['G7_cross_view']['top_aspect']}) disagree with "
                               f"front and side ({g['G7_cross_view']['front_side_aspect']}) by more than 15 %")
        if not g["G9_reprojection"]["pass"]:
            worst = min(hull.VIEWS, key=lambda v: g["G9_reprojection"][v])
            best_effort.append(f"views disagree: only {g['G9_reprojection'][worst]:.0%} of the {worst} "
                               f"view survives the other two")
        solid = hb.solid
    notes += solid.notes
    (rd / "spec.json").write_text(spec.model_dump_json(indent=1))
    return solid, notes, volume


def _volume_by_parts(r: Run, spec: ShapeSpec, views: dict[str, "parts_hull.PartView"],
                     best_effort: list[str]) -> tuple[solids.Solid, list[str], dict]:
    """Step 6 for painted drawings: one hull per painted object, views registered by them."""
    r.status("volume", "building one solid per painted object")
    ph = parts_hull.build(views, spec.bbox_mm.H)
    spec.bbox_mm.W, spec.bbox_mm.D = ph.W, ph.D
    notes = list(ph.solid.notes)
    if spec.interior.type == "hollow":
        notes.append("hollow interior not cut: painted objects are built solid")
    if not ph.gates["G9_reprojection"]["pass"]:
        g = ph.gates["G9_reprojection"]
        worst = min((v for v in g if v != "pass"), key=lambda v: g[v])
        best_effort.append(f"the painted objects fill only {g[worst]:.0%} of the {worst} view's outline")
    (r.dir / "spec.json").write_text(spec.model_dump_json(indent=1))
    return ph.solid, notes, {"method": "painted objects", "gates": ph.gates, "objects": ph.objects}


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
    # component id -> colour: parts painted one colour are one object, in every view
    colors: dict[str, str] = field(default_factory=dict)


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


def _combine(view: str, items: list[tuple[silhouette.Silhouette, dict[str, np.ndarray]]]
             ) -> tuple[silhouette.Silhouette, dict[str, np.ndarray], list[str]]:
    """The faces that give one view (front and back, already mirrored onto the front), each
    with its painted parts. The solid can only fill what every face's outline shows, so the
    view is their intersection, each stretched to the first one's frame. A painted object
    takes its own outline where it is painted and the face's whole outline where it is not."""
    h, w = items[0][0].mask.shape
    conflicts: list[str] = []

    def fit(m: np.ndarray) -> np.ndarray:
        if m.shape == (h, w):
            return m
        return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127

    whole = np.ones((h, w), bool)
    for sil, _ in items:
        whole &= fit(sil.mask)
    if not whole.any():
        raise ValueError(f"the drawings for the {view} view do not overlap at all")
    parts = {}
    for c in sorted({c for _, p in items for c in p}):
        m = whole.copy()
        painted = [fit(p[c]) for _, p in items if c in p]
        agree = np.logical_and.reduce(painted)
        if len(painted) > 1 and agree.sum() < 0.3 * min(x.sum() for x in painted):
            # painted on different parts in the two faces (or the faces are not mirror
            # images): the primary face (front, right, top come first) wins
            conflicts.append(c)
            parts[c] = whole & painted[0]
            continue
        for sil, p in items:
            m &= fit(p[c]) if c in p else fit(sil.mask)
        parts[c] = m
    ys, xs = np.nonzero(whole)
    box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    whole = np.ascontiguousarray(whole[box])
    parts = {c: np.ascontiguousarray(m[box]) for c, m in parts.items()}
    first = items[0][0]
    dropped = sorted({n for sil, _ in items for n in sil.dropped})
    return (silhouette.Silhouette(whole, whole, (0, 0, whole.shape[1], whole.shape[0]),
                                  whole.shape[1] / whole.shape[0], first.parts, dropped, first.gates), parts, conflicts)


def _painted(svg: str, sil: silhouette.Silhouette, colors: dict[str, str]) -> dict[str, np.ndarray]:
    """Masks of the painted objects (and of the unpainted rest), in the frame of sil.mask."""
    ids = {p["id"] for p in silhouette.list_parts(svg)}
    colors = {i: c for i, c in colors.items() if i in ids}
    if not colors:
        return {}
    groups: dict[str, set[str]] = {}
    for i, c in colors.items():
        groups.setdefault(c, set()).add(i)
    rest = ids - set(colors)
    if rest:
        groups[parts_hull.REST] = rest
    full = silhouette.group_masks(svg, groups, sil.full_mask.shape)
    x0, y0, x1, y1 = sil.bbox_px
    return {c: np.ascontiguousarray(m[y0:y1, x0:x1]) for c, m in full.items()}


def _flip_mask(m: np.ndarray, how: str | None) -> np.ndarray:
    return m if not how else np.ascontiguousarray(m[:, ::-1] if how == "lr" else m[::-1])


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
    try:
        by_view = faces_by_view(spec, faces)
        r.status("plan", f"rebuilding from your edits: {', '.join(f'{fe.face} face' for fe in faces)}")
        sils: dict[str, silhouette.Silhouette] = {}
        painted_views: dict[str, parts_hull.PartView] = {}
        edit_notes: list[str] = []
        result["views"], result["faces"] = {}, {}
        for view, group in by_view.items():
            per_face = []
            for fe in group:
                svg, removed = silhouette.remove_parts(fe.svg, set(fe.drop))
                stem = f"{fe.face}_edited"
                (rd / "views" / f"{stem}.svg").write_text(svg)
                (rd / "views" / f"{stem}_source.svg").write_text(fe.svg)
                (rd / "views" / f"{stem}.png").write_bytes(silhouette.render_png(svg, long_side=768))
                sil = silhouette.extract(svg, view, name_rule=False)
                if sil.mask.size <= 4 or not sil.mask.any():
                    raise ValueError(f"the {fe.face} face's drawing has nothing left to build from")
                sil.dropped = removed  # the user's removals: a removed rim oval squares the rim
                how = FACES[fe.face][1]
                painted = {c: _flip_mask(m, how) for c, m in _painted(svg, sil, fe.colors).items()}
                per_face.append((_flip(sil, how), painted))
                result["faces"][fe.face] = {"view": view, "source": fe.source, "drop": fe.drop,
                                            "colors": fe.colors,
                                            "source_svg": f"views/{stem}_source.svg", "removed": removed}
                r.status("draw", f"{view} view from the {fe.face} face"
                         + (f", without {', '.join(removed)}" if removed else ""))
            sil, parts, conflicts = _combine(view, per_face)
            for c in conflicts:
                if c != parts_hull.REST:
                    faces_txt = " and ".join(fe.face for fe in group)
                    edit_notes.append(f"{c} sits on different parts on the {faces_txt} faces: used the {group[0].face} face's")
            Image.fromarray(sil.mask).save(rd / "masks" / f"{view}_edited.png")
            gates = dict(sil.gates)
            gates["G6_aspect"] = _aspect_gate(spec, view, sil)
            sils[view] = sil
            painted_views[view] = parts_hull.PartView(sil.mask, parts)
            first = group[0].face
            names = " and ".join(fe.face for fe in group)
            result["views"][view] = {"svg": f"views/{first}_edited.svg", "png": f"views/{first}_edited.png",
                                     "prompt": f"your edit on the {names} face{'s' if len(group) > 1 else ''}",
                                     "gates": gates, "from_image": False, "face": names}
            if len(group) > 1:
                r.status("draw", f"{view} view: the {names} faces combined (what both show)")

        best_effort: list[str] = []
        colours = {c for pv in painted_views.values() for c in pv.parts if c != parts_hull.REST}
        if colours and spec.symmetry in ("mirror", "free") and "front" in painted_views and len(painted_views) >= 2:
            solid, notes, volume = _volume_by_parts(r, spec, painted_views, best_effort)
        else:
            if colours:
                r.status("volume", "painted objects need the front view and one more, on a mirror or free "
                         "object: building from the whole outlines")
            solid, notes, volume = _volume(r, spec, sils, best_effort)
        mesh, manifest = _mesh_and_slices(r, spec, solid, best_effort)
        status = "best_effort" if best_effort else "ok"
        result.update({
            "status": status, "spec": spec.model_dump(), "mesh": mesh, "volume": volume or None,
            "slices": {"dir": "slices", "manifest": "slices/manifest.json",
                       "layer_count": manifest["layer_count"], "gates": manifest["gates"]},
            "notes": [f"rebuilt from your edits of {parent_id}"] + edit_notes + notes, "best_effort": best_effort,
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
    lines = [
        f"# {res['description']}", "",
        f"Status: **{res['status']}** in {res['seconds']} s", "",
        f"- Object phrase: {s['object_phrase']}",
        f"- Symmetry: {s['symmetry']}, views: {', '.join(s['views'])}",
        f"- Size: {s['bbox_mm']['W']} x {s['bbox_mm']['D']} x {s['bbox_mm']['H']} mm ({s['size_source']})",
        f"- Interior: {s['interior']['type']}" + (f", wall {s['interior']['wall_mm']} mm" if s['interior']['type'] == 'hollow' else ""),
        f"- Layers: {res['slices']['layer_count']} x {s['layer_height_mm']} mm",
    ]
    if res.get("reference_image"):
        traced = [v for v, info in res["views"].items() if info.get("from_image")]
        gen = res.get("generated_views") or {}
        lines.append(f"- Reference photo: [{res['reference_image']}]({res['reference_image']}), "
                     + (f"generated views: {', '.join(f'[{v}]({p})' for v, p in gen.items())}; " if gen else "")
                     + (f"traced for the {', '.join(traced)} view(s)" if traced else "used for the plan only"))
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
        lines += ["## Volume", "", f"- Method: {vol['method']}"
                  + (f", mirror plane {vol['mirror_axis'].upper()} = 0" if vol.get("mirror_axis") else "")
                  + (f", {vol['flipped_view']} view mirrored" if vol.get("flipped_view") else ""), "",
                  "| Gate | Pass | Detail |", "| --- | --- | --- |"]
        for g, d in vol["gates"].items():
            detail = ", ".join(f"{k}={val}" for k, val in d.items() if k != "pass")
            lines.append(f"| {g} | {'yes' if d.get('pass') else 'NO'} | {detail} |")
        lines.append("")
    m = res["mesh"]
    lines += ["## Mesh", "", f"- Watertight: {m['watertight']}, bodies: {m['bodies']}, triangles: {m['triangles']}",
              f"- Volume: {m['volume_mm3']} mm3", ""]
    g11 = res["slices"]["gates"]["G11_continuity"]["flagged_layers"]
    if g11:
        lines += [f"Layers with an area jump over 25 %: {g11}", ""]
    if res["notes"] or res["best_effort"]:
        lines += ["## Notes", ""] + [f"- {n}" for n in res["notes"] + res["best_effort"]]
    (rd / "report.md").write_text("\n".join(lines) + "\n")
