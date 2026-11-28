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

from PIL import Image

from .config import Settings, get_settings
from .espresso import prompts as esp_prompts
from .espresso.client import EspressoClient, EspressoError, ImageRejected, KeyExpired, UnsupportedRequest
from .espresso.reference_image import ReferenceImage
from .geometry import export, hull, profile, slicing, solids
from .llm.gemini import get_llm
from .spec import Question, ShapeSpec, default_layer_height
from .vision import silhouette

SUPPORTED = {"axisymmetric", "prismatic", "mirror"}
RIM_PART = re.compile(r"\b(opening|interior|inside|rim|mouth)\b", re.I)

# Runs paused for the user to pick the drawing of each view: run id -> (future, {view: allowed indices}).
_pending_choices: dict[str, tuple[asyncio.Future, dict[str, set[int]]]] = {}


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
    d = settings.runs_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _aspect_gate(spec: ShapeSpec, view: str, sil: silhouette.Silhouette) -> dict:
    """G6: drawn proportions vs the planner's estimate. Width/height for front and side,
    width/depth for top."""
    b = spec.bbox_mm
    expected = {"front": b.W / b.H, "side": b.D / b.H, "top": b.W / b.D}[view]
    ratio = sil.aspect / expected
    return {"pass": 1 / 1.3 <= ratio <= 1.3, "drawn": round(sil.aspect, 3), "expected": round(expected, 3)}


async def _try_view(run: Run, esp: EspressoClient, llm, spec: ShapeSpec, view: str,
                    window: int = 2, image: ReferenceImage | None = None,
                    collect_all: bool = False) -> tuple[Candidate | None, list[Candidate]]:
    """Draw candidates `window` at a time and accept the first that passes every gate.
    Drawings take 10 s to minutes, so waiting on one at a time is the slow path.
    With `collect_all` every source is drawn, so the user has more than one to pick from;
    the first that passes is still the default.

    The user's reference image goes first, but only for the view it shows straight on:
    Espresso draws a picture from its own viewpoint whatever the words ask. The wordings
    stay behind it, so a photo drawing that fails a gate falls back to words."""
    tried: list[Candidate] = []
    first: Candidate | None = None
    words = esp_prompts.wordings(spec, view)
    # (prompt, image, label for messages, tag for the call log)
    sources: list[tuple[str, ReferenceImage | None, str, str]] = [
        (w, None, f"wording {n + 1}", f"{view} · wording {n + 1}") for n, w in enumerate(words)]
    if image is not None and spec.reference_view == view:
        sources.insert(0, (esp_prompts.image_prompt(spec), image, "the photo", f"{view} · from your photo"))
    pending: dict[asyncio.Task, int] = {}
    nxt = 0

    def launch():
        nonlocal nxt
        while nxt < len(sources) and len(pending) < window:
            prompt, img, label, tag = sources[nxt]
            run.status("draw", f"{view} view: drawing from your photo" if img else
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
                if cand.passed and first is None:
                    first = cand
                    if not collect_all:
                        return cand, tried
            launch()
    finally:
        for task in pending:
            task.cancel()
    return first, tried


def _offer(run: Run, c: Candidate) -> dict:
    """What the viewer needs to show one drawing as a choice."""
    return {"index": c.index, "label": c.label, "from_image": c.from_image,
            "png": c.png_file if (run.dir / c.png_file).exists() else None,
            "passed": c.passed, "failed": [k for k, g in c.gates.items() if not g.get("pass")]}


def submit_choice(run_id: str, picks: dict[str, int]) -> None:
    """The web app's answer for a run waiting at the choose stage: one drawing index per view.
    Raises KeyError when the run is not waiting, ValueError when a pick is not on offer."""
    if run_id not in _pending_choices or _pending_choices[run_id][0].done():
        raise KeyError(run_id)
    fut, allowed = _pending_choices[run_id]
    missing = set(allowed) - set(picks)
    if missing:
        raise ValueError(f"pick a drawing for: {', '.join(sorted(missing))}")
    for view, idx in picks.items():
        if view not in allowed or idx not in allowed[view]:
            raise ValueError(f"{view} view: drawing {idx} is not one of the choices")
    fut.set_result({v: int(picks[v]) for v in allowed})


async def _await_choice(run_id: str, allowed: dict[str, set[int]]) -> dict[str, int]:
    fut = asyncio.get_running_loop().create_future()
    _pending_choices[run_id] = (fut, allowed)
    try:
        return await fut
    finally:
        _pending_choices.pop(run_id, None)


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
              image: ReferenceImage | None = None, choose: bool = False) -> dict:
    """`image` is a reference photo of the user's own object: the planner sees it, the view
    it shows straight on is drawn from it, and the viewer gets a labelled drawing of it.
    The description may then be empty.
    `choose` pauses the run after the drawings (stage "choose") until the user picks one
    drawing per view through submit_choice(); otherwise the first drawing that passes is used."""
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
        if image is not None:
            r.status("plan", f"your photo shows the {spec.reference_view} view: that view is drawn from it first"
                     if spec.reference_view else
                     "your photo is not a straight-on view of a needed side: it shapes the plan, the views are drawn from words")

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

        outcomes = await asyncio.gather(*(_try_view(r, esp, llm, spec, v, image=image, collect_all=choose)
                                          for v in spec.views))
        # started only now so it never takes a request slot from a view; never blocks the solid
        ref_task = asyncio.create_task(reference())

        # the drawings that can be built from (a mask big enough to trace), and the default for each view
        usable: dict[str, list[Candidate]] = {}
        auto: dict[str, Candidate] = {}
        for view, (cand, tried) in zip(spec.views, outcomes):
            usable[view] = [c for c in tried if c.sil is not None and c.sil.mask.size > 4]
            if not usable[view]:
                raise RuntimeError(f"no usable drawing for the {view} view")
            auto[view] = cand or max(usable[view], key=lambda c: c.score)

        # 5b. the user picks, view by view, which drawing the solid is built from
        if choose:
            r.status("choose", "pick the drawing each view is built from", done=False,
                     offers={v: [_offer(r, c) for c in usable[v]] for v in spec.views},
                     auto={v: auto[v].index for v in spec.views})
            picks = await _await_choice(rd.name, {v: {c.index for c in usable[v]} for v in spec.views})
            accepted = {v: next(c for c in usable[v] if c.index == picks[v]) for v in spec.views}
        else:
            accepted = dict(auto)
        by_user = choose

        best_effort = []
        result["candidates"] = {}
        for view, (_, tried) in zip(spec.views, outcomes):
            cand = accepted[view]
            result["candidates"][view] = [
                {"index": c.index, "label": c.label, "from_image": c.from_image, "prompt": c.prompt,
                 "svg": c.svg_file, "png": c.png_file, "gates": c.gates, "accepted": c is cand} for c in tried]
            _record(r, {"event": "accepted", "call_id": cand.call_id, "view": view,
                        "chosen_by": "user" if by_user else "auto"})
            if not cand.passed:
                failed = ", ".join(k for k, g in cand.gates.items() if not g.get("pass"))
                if by_user:
                    best_effort.append(f"{view} view: you built from {cand.label}, which fails {failed}")
                else:
                    best_effort.append(f"{view} view: no candidate passed every gate; used {cand.label}")

        # 6. volume
        r.status("volume", "building the solid")
        notes: list[str] = []
        volume: dict = {}
        if spec.symmetry == "axisymmetric":
            c = accepted["front"]
            prof = profile.radius_profile(c.sil.mask, spec.bbox_mm.H)
            rim = any(RIM_PART.search(n or "") for n in c.sil.dropped)
            prof, sq = profile.square_ends(prof, bottom_frac=0.08, top_frac=0.04 if rim else 0.0)
            W = round(prof.drawn_aspect * spec.bbox_mm.H, 2)
            spec.bbox_mm.W = spec.bbox_mm.D = W
            notes.append(f"width {W} mm taken from the drawing; height {spec.bbox_mm.H} mm from the spec")
            if sq.get("base_squared_mm"):
                notes.append(f"base arc flattened over {sq['base_squared_mm']} mm so the object stands flat")
            solid = solids.revolve(prof.z, prof.r, spec.interior)
        elif spec.symmetry == "prismatic":
            c = accepted["top"]
            h, w = c.sil.mask.shape
            long_mm = max(spec.bbox_mm.W, spec.bbox_mm.D)
            W, D = (long_mm, long_mm * h / w) if w >= h else (long_mm * w / h, long_mm)
            spec.bbox_mm.W, spec.bbox_mm.D = round(W, 2), round(D, 2)
            notes.append(f"footprint {W:.1f} x {D:.1f} mm from the drawing's proportions")
            contours = profile.mask_contours_mm(c.sil.mask, W, D)
            solid = solids.extrude(contours, spec.bbox_mm.H, spec.interior)
        else:  # mirror: visual hull of the three views
            rim_views = {v for v, c in accepted.items() if any(RIM_PART.search(n or "") for n in c.sil.dropped)}
            hb = hull.build({v: c.sil.mask for v, c in accepted.items()}, spec, rim_views)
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

        # 7. mesh
        r.status("mesh", "meshing")
        mesh = export.export(solid.manifold, rd)
        mesh["gates"] = {"G8_mesh": {"pass": mesh["watertight"] and mesh["bodies"] == 1,
                                     "watertight": mesh["watertight"], "bodies": mesh["bodies"]}}

        # 8. slices
        r.status("slice", f"cutting layers of {spec.layer_height_mm} mm")
        manifest = slicing.slice_solid(solid.manifold, spec.layer_height_mm, rd / "slices", spec.digest())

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
        lines.append(f"- Reference photo: [{res['reference_image']}]({res['reference_image']}), "
                     + (f"traced for the {traced[0]} view" if traced else "used for the plan only"))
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
        lines += ["## Volume", "", f"- Method: {vol['method']}, mirror plane {vol['mirror_axis'].upper()} = 0"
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
