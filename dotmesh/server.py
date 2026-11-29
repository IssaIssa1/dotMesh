"""Web app: uvicorn dotmesh.server:app --reload  ->  http://localhost:8000

All Espresso and Gemini calls stay on the server (Espresso refuses browser calls, and the
keys stay out of the page)."""
from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from . import bambu, gemini_route, report_pdf
from .config import ROOT, get_settings
from .espresso import reference_image
from .espresso import prompts as esp_prompts
from .espresso.client import EspressoClient, EspressoError, KeyExpired
from .llm.gemini import get_llm
from .llm.views import ViewGenerator
from .pipeline import (FACE_OF_VIEW, FACES, FaceEdit, NeedsInput, faces_by_view, new_run_dir, rebuild,
                       request_more, run, submit_choice)
from .pipeline import _pending_choices as pending_choices
from .spec import ShapeSpec
from .speech import SpeechError, transcribe
from .vision import silhouette

settings = get_settings()
settings.runs_dir.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="dotMesh")
_tasks: dict[str, asyncio.Task] = {}


class PhotoIn(BaseModel):
    image: str = Field(max_length=36_000_000)  # data URL (data:image/...;base64,...)
    view: Literal["front", "side", "top"] | None = None  # the side it shows, if the user said


class GenerateRequest(BaseModel):
    description: str = Field(default="", max_length=300)
    height_mm: float | None = Field(default=None, gt=0, le=2000)
    layer_mm: float | None = Field(default=None, gt=0, le=50)
    # a reference photo of the user's own object, as a data URL (data:image/...;base64,...)
    image: str | None = Field(default=None, max_length=36_000_000)
    # set when a spoken change made this run from an earlier one
    parent: str | None = Field(default=None, max_length=200)
    change: str | None = Field(default=None, max_length=120)
    # or several: one per side Espresso cannot draw well (front, side, top)
    images: list[PhotoIn] = Field(default=[], max_length=3)
    # also build it the Gemini way from these pictures (see gemini_route.py); None: don't
    gemini_inputs: list[str] | None = None

    @model_validator(mode="after")
    def _something_to_draw(self) -> "GenerateRequest":
        self.description = self.description.strip()
        if len(self.description) < 2 and not self.image and not self.images:
            raise ValueError("describe the object or attach a photo of it")
        if self.gemini_inputs is not None:
            self.gemini_inputs = gemini_route.ordered(self.gemini_inputs)
        return self


class GeminiRequest(BaseModel):
    inputs: list[str] = []

    @model_validator(mode="after")
    def _known(self) -> "GeminiRequest":
        self.inputs = gemini_route.ordered(self.inputs)
        return self


class PhotoRequest(BaseModel):
    image: str = Field(max_length=36_000_000)  # data URL, as for /api/generate


@app.post("/api/photo")
def photo(req: PhotoRequest):
    """A picture the browser cannot decode itself (HEIC in Chrome and Firefox), returned as
    the JPEG the run would use, for the preview and the upload."""
    try:
        image = reference_image.from_data_url(req.image)
    except reference_image.BadImage as e:
        raise HTTPException(400, f"reference photo: {e}") from e
    return {"image": image.data_url(), "width": image.width, "height": image.height}


def _run_dir(run_id: str) -> Path:
    d = (settings.runs_dir / run_id).resolve()
    if d.parent != settings.runs_dir.resolve() or not d.is_dir():
        raise HTTPException(404, "no such run")
    return d


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    photos = ([PhotoIn(image=req.image)] if req.image else []) + req.images
    images, views = [], []
    for k, p in enumerate(photos):
        try:  # checked before the run starts, so a bad picture is a 400 with the reason
            images.append(reference_image.from_data_url(p.image))
        except reference_image.BadImage as e:
            raise HTTPException(400, f"reference photo{f' {k + 1}' if len(photos) > 1 else ''}: {e}") from e
        views.append(p.view)
    rd = new_run_dir(settings, req.description or "from photo")
    (rd / "status.json").write_text(json.dumps({"stage": "queued", "message": "starting", "events": []}))
    if req.parent:
        _run_dir(req.parent)  # 404 for an unknown parent
        (rd / "lineage.json").write_text(json.dumps({"parent": req.parent, "change": req.change or ""}))

    async def job():
        try:
            await run(req.description, height_mm=req.height_mm, layer_mm=req.layer_mm, run_dir=rd,
                      images=images, image_views=views, gemini_inputs=req.gemini_inputs, choose=True)
        except NeedsInput:
            pass  # status.json already holds the question
        except Exception:  # noqa: BLE001 - status.json already holds the error
            pass

    _tasks[rd.name] = asyncio.create_task(job())
    return {"id": rd.name}


MAX_AUDIO = 16_000_000  # about 5 minutes of 24 kHz 16-bit mono WAV


@app.post("/api/speech")
async def speech(request: Request, base: str | None = None):
    """Raw WAV body -> what was said, read as a new object or, with base=<run id>, as a change
    to that run's object. The browser fills the form with the answer; it does not start a run."""
    if not settings.gradium_api_key:
        raise HTTPException(503, "Voice input needs GRADIUM_API_KEY in .env.")
    wav = await request.body()
    if len(wav) > MAX_AUDIO:
        raise HTTPException(413, "That recording is too long. Keep it under five minutes.")
    if len(wav) < 2_000:
        raise HTTPException(400, "No sound was recorded. Check the microphone and try again.")
    current = None
    if base:
        d = _run_dir(base)
        res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
        spec = res.get("spec") or {}
        current = {"description": res.get("description") or spec.get("object_phrase", ""),
                   "object": spec.get("object_phrase", ""), "size_mm": spec.get("bbox_mm")}
    try:
        transcript = await transcribe(wav, settings)
    except SpeechError as e:
        raise HTTPException(502, str(e)) from e
    if not transcript:
        return {"transcript": "", "understood": False,
                "reply": "No words came through. Speak closer to the microphone and try again."}
    v = await get_llm(settings).voice(transcript, current)
    return {"transcript": transcript, **v.model_dump()}


class ChoiceRequest(BaseModel):
    views: dict[str, int]  # view -> the index of the drawing to build it from; -1 leaves it out


@app.post("/api/runs/{run_id}/choose")
async def choose_drawings(run_id: str, req: ChoiceRequest):
    _run_dir(run_id)
    try:
        submit_choice(run_id, req.views)
    except KeyError:
        raise HTTPException(409, "this run is not waiting for a choice") from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True}


class MoreRequest(BaseModel):
    view: str


@app.post("/api/runs/{run_id}/more")
async def draw_more(run_id: str, req: MoreRequest):
    """The picker's "draw another": one more drawing of a view, from its next wording."""
    _run_dir(run_id)
    try:
        request_more(run_id, req.view)
    except KeyError:
        raise HTTPException(409, "this run is not waiting for a choice") from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True}


@app.get("/api/runs")
async def list_runs():
    out = []
    for d in sorted(settings.runs_dir.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        res = d / "result.json"
        st = d / "status.json"
        item = {"id": d.name}
        if res.exists():
            r = json.loads(res.read_text())
            item.update(status=r.get("status"), photo=bool(r.get("reference_image")),
                        description=(r.get("spec") or {}).get("object_phrase") or r.get("description"),
                        thumb=(r.get("reference") or next(iter((r.get("views") or {}).values()), {}).get("png")))
        elif st.exists():
            s = json.loads(st.read_text())
            task = _tasks.get(d.name)
            if s.get("done"):
                status = s.get("stage")
            elif d.name in pending_choices:
                status = "waiting"  # paused for the user to pick drawings: the viewer can resume it
            elif task is not None and not task.done():
                status = "running"
            else:
                status = "interrupted"  # its server stopped mid-run; nothing will finish it
            phrase = None
            if (d / "spec.json").exists():
                try:
                    phrase = json.loads((d / "spec.json").read_text()).get("object_phrase")
                except (ValueError, AttributeError):
                    pass
            item.update(status=status, description=phrase or d.name)
        out.append(item)
    return out[:60]


@app.get("/api/runs/{run_id}/lineage")
async def run_lineage(run_id: str):
    """What a voice change was made from, or null: most runs have none, so no 404 for the viewer."""
    f = _run_dir(run_id) / "lineage.json"
    return JSONResponse(json.loads(f.read_text()) if f.exists() else None)


@app.get("/api/runs/{run_id}/status")
async def run_status(run_id: str):
    st = _run_dir(run_id) / "status.json"
    return JSONResponse(json.loads(st.read_text()) if st.exists() else {"stage": "queued", "events": []})


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # a line being written right now
    return out


@app.get("/api/runs/{run_id}/calls")
async def run_calls(run_id: str):
    """Dev mode: every F13 call of a run (request, retries, response, output files) joined with
    what the pipeline did with the output (gates, Gemini verdict, mask, accepted)."""
    d = _run_dir(run_id)
    calls: dict[str, dict] = {}
    for n, rec in enumerate(_jsonl(d / "calls.jsonl")):
        if "event" not in rec:  # runs from before dev mode: one line per finished call
            cid = f"legacy-{n}"
            calls[cid] = {"id": cid, "legacy": True, "prompt": rec.get("prompt"), "status": rec.get("status"),
                          "secs": rec.get("secs"), "key": rec.get("key"), "state": "done" if rec.get("status") == 200 else "error",
                          "source": "local-cache" if rec.get("cached") else "espresso",
                          "started": rec["ts"] - (rec.get("secs") or 0), "ended": rec["ts"], "files": {}, "retries": [],
                          "error": {"code": rec.get("code")} if rec.get("code") else None}
            continue
        c = calls.setdefault(rec["id"], {"id": rec["id"], "retries": [], "state": "queued", "files": {}})
        ev = rec["event"]
        if ev == "start":
            c.update(prompt=rec.get("prompt"), tag=rec.get("tag"), request=rec.get("request"),
                     key=rec.get("key"), started=rec["ts"])
        elif ev == "sent":
            c.update(state="in flight", sent=rec["ts"], queued_secs=rec.get("queued_secs"))
        elif ev == "retry":
            c["retries"].append({k: rec.get(k) for k in ("ts", "status", "code", "wait_secs", "body")})
        elif ev == "end":
            c.update({k: rec.get(k) for k in ("status", "secs", "source", "files", "svg_bytes",
                                              "response_id", "finish_reason", "error")})
            st = rec.get("status")
            c.update(ended=rec["ts"], state="done" if st == 200 else "cancelled" if st == "cancelled" else "error")

    evals, accepted = {}, {}
    for rec in _jsonl(d / "candidates.jsonl"):
        if rec.get("event") == "evaluated":
            evals[rec.get("call_id")] = rec
        elif rec.get("event") == "accepted":
            accepted[rec.get("call_id")] = rec
    for c in calls.values():
        c["evaluation"] = evals.get(c["id"])
        c["accepted"] = accepted.get(c["id"])

    result = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    legacy = [c for c in calls.values() if c.get("legacy")]
    if legacy:  # link old calls to their saved drawings by prompt
        by_prompt = {}
        for view, cands in (result.get("candidates") or {}).items():
            for cand in cands:
                by_prompt[cand["prompt"]] = (view, cand)
        for c in legacy:
            if c["prompt"] in by_prompt:
                view, cand = by_prompt[c["prompt"]]
                stem = Path(cand["svg"]).stem
                c["tag"] = f"{view} · wording {cand['index'] + 1}"
                c["files"] = {"svg": cand["svg"]}
                c["evaluation"] = {"gates": cand["gates"], "render": cand.get("png"),
                                   "passed": all(g.get("pass") for g in cand["gates"].values()),
                                   "mask": f"masks/{stem}.png" if (d / "masks" / f"{stem}.png").exists() else None}
                c["accepted"] = {"view": view} if cand.get("accepted") else None
            elif "isometric" in (c["prompt"] or "") and result.get("reference"):
                c["tag"] = "reference picture"
                c["files"] = {"svg": result["reference"]}

    status = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
    spec = json.loads((d / "spec.json").read_text()) if (d / "spec.json").exists() else None
    ordered = sorted(calls.values(), key=lambda c: c.get("started") or 0)
    return {
        "run": run_id,
        "stage": status.get("stage"), "message": status.get("message"), "done": bool(status.get("done")),
        "error": result.get("error"), "status": result.get("status"),
        "t0": min((c.get("started") or 0 for c in ordered), default=None),
        "spec": spec,
        "calls": ordered,
    }


def _result(d: Path) -> dict:
    f = d / "result.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _svg_src(src: str) -> str:
    """A drawing named as "<run>/views/<file>.svg", read from inside the runs folder only."""
    p = (settings.runs_dir / src).resolve()
    if settings.runs_dir.resolve() not in p.parents or p.suffix != ".svg" or not p.is_file():
        raise HTTPException(400, f"no such drawing: {src}")
    return p.read_text()


@app.get("/api/runs/{run_id}/drawings")
async def run_drawings(run_id: str):
    """Every drawing of a run (each view's candidates from Espresso, plus the user's own
    edits when this run is an edit), its parts with what the name rule drops, and which
    drawing sits on which face of the view cube."""
    d = _run_dir(run_id)
    res = _result(d)
    root = res.get("edited_from_root") or run_id
    rres = _result(_run_dir(root))
    items: list[dict] = []

    def add(run: str, rel: str, view: str, label: str, drop: list[str] | None = None) -> str:
        src = f"{run}/{rel}"
        if any(i["src"] == src for i in items):
            return src
        try:
            parts = silhouette.list_parts(_svg_src(src))
        except Exception:  # noqa: BLE001 - a drawing that does not parse is still listed
            parts = []
        items.append({"src": src, "url": f"/runs/{src}", "view": view, "label": label, "parts": parts,
                      "drop": drop if drop is not None else [p["id"] for p in parts if p["dropped"]]})
        return src

    for view, cands in (rres.get("candidates") or {}).items():
        for c in cands:
            add(root, c["svg"], view, f"{view} · {c.get('label') or 'wording ' + str(c['index'] + 1)}")
    for g in _jsonl(d / "faces_generated.jsonl"):  # faces generated in the editor
        add(run_id, g["svg"], g["view"], g["label"])
    faces: dict[str, str] = {}
    rotations: dict[str, int] = {}  # a face whose drawing the user turned
    if res.get("faces"):
        for face, info in res["faces"].items():
            faces[face] = add(run_id, info["source_svg"], info["view"], f"your edit ({face} face)", info.get("drop"))
            if info.get("rotate"):
                rotations[face] = info["rotate"]
    else:
        for view, info in (res.get("views") or {}).items():
            faces[FACE_OF_VIEW[view]] = add(run_id, info["svg"], view, f"{view} · used")
    assets = res.get("assets_from") or run_id
    pictures = []
    if res.get("reference_image"):
        pictures.append({"label": "your photo", "url": f"/runs/{assets}/{res['reference_image']}"})
    for v, rel in (res.get("generated_views") or {}).items():
        pictures.append({"label": f"generated {v} view", "url": f"/runs/{assets}/{rel}"})
    for g in _jsonl(d / "faces_generated.jsonl"):
        pictures.append({"label": g["label"], "url": f"/runs/{run_id}/{g['picture']}"})
    spec = res.get("spec") or {}
    return {"run": run_id, "symmetry": spec.get("symmetry"), "appendage": spec.get("appendage"), "rotations": rotations,
            "drawings": items, "faces": faces, "pictures": pictures}


class FaceGenRequest(BaseModel):
    face: str
    note: str = Field(default="", max_length=300)  # extra words for the image model


@app.post("/api/runs/{run_id}/generate-face")
async def generate_face(run_id: str, req: FaceGenRequest):
    """One face of the view cube, drawn new: Gemini's image model draws the object from that
    side (from the run's photo when it has one, else from the spec's words), then Espresso
    traces the picture into an SVG. The drawing is added to the run's drawings."""
    d = _run_dir(run_id)
    if req.face not in FACES:
        raise HTTPException(400, f"unknown face {req.face!r}")
    if not (d / "spec.json").exists():
        raise HTTPException(400, "that run has no spec")
    spec = ShapeSpec(**json.loads((d / "spec.json").read_text()))
    res = _result(d)
    photo = None
    if res.get("reference_image"):
        p = settings.runs_dir / (res.get("assets_from") or run_id) / res["reference_image"]
        if p.exists():
            photo = reference_image.load(p.read_bytes())
    n = 1 + len(_jsonl(d / "faces_generated.jsonl"))
    name = f"{req.face}_{n}"
    try:
        img = await ViewGenerator(settings).generate(photo, spec, req.face, out_dir=d / "generated",
                                                     name=name, note=req.note)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Gemini could not draw the {req.face} face: {str(e)[:300]}") from e
    try:
        drawing = await EspressoClient.shared(settings).draw(
            esp_prompts.image_prompt(spec), image=img, run_dir=d, tag=f"{req.face} face · generated")
    except KeyExpired as e:
        raise HTTPException(401, "Espresso key expired: update ESPRESSO_API_KEY in .env") from e
    except EspressoError as e:
        raise HTTPException(502, f"Espresso could not trace the {req.face} face: {e.message[:300]}") from e
    rel = f"views/gen_{name}.svg"
    (d / "views").mkdir(exist_ok=True)
    (d / rel).write_text(drawing.svg)
    rec = {"face": req.face, "view": FACES[req.face][0], "svg": rel, "picture": f"generated/{name}.jpg",
           "label": f"generated {req.face} face" + (f" ({req.note.strip()[:40]})" if req.note.strip() else ""),
           "note": req.note}
    with open(d / "faces_generated.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    parts = silhouette.list_parts(drawing.svg)
    return {"src": f"{run_id}/{rel}", "url": f"/runs/{run_id}/{rel}", "view": rec["view"], "label": rec["label"],
            "parts": parts, "drop": [p["id"] for p in parts if p["dropped"]],
            "picture": {"label": rec["label"], "url": f"/runs/{run_id}/{rec['picture']}"}}


class FaceIn(BaseModel):
    face: str
    src: str | None = None             # a drawing of the run, as listed by /drawings
    svg: str | None = Field(default=None, max_length=4_000_000)  # or the SVG text, edited
    drop: list[str] = Field(default_factory=list, max_length=500)  # component ids to remove
    rotate: Literal[0, 90, 180, 270] = 0  # clockwise, as the drawing is seen on the face


class RebuildRequest(BaseModel):
    faces: list[FaceIn] = Field(min_length=1, max_length=6)


@app.post("/api/runs/{run_id}/rebuild")
async def rebuild_run(run_id: str, req: RebuildRequest):
    d = _run_dir(run_id)
    if not (d / "spec.json").exists():
        raise HTTPException(400, "that run has no spec to rebuild from")
    faces = []
    for f in req.faces:
        if not f.svg and not f.src:
            raise HTTPException(400, f"the {f.face} face has no drawing")
        faces.append(FaceEdit(f.face, f.svg or _svg_src(f.src), f.drop, f.src or "edited SVG", f.rotate))
    spec = ShapeSpec(**json.loads((d / "spec.json").read_text()))
    try:
        faces_by_view(spec, faces)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    res = _result(d)
    rd = new_run_dir(settings, f"{res.get('description') or spec.object_phrase} edited")
    (rd / "status.json").write_text(json.dumps({"stage": "queued", "message": "starting", "events": []}))

    async def job():
        try:
            await asyncio.to_thread(rebuild, run_id, faces, run_dir=rd)
        except Exception:  # noqa: BLE001 - status.json already holds the error
            pass

    _tasks[rd.name] = asyncio.create_task(job())
    return {"id": rd.name}


@app.get("/api/runs/{run_id}/gemini")
async def gemini_variants(run_id: str):
    """The run's Gemini variants (variants/*/variant.json), oldest first."""
    return gemini_route.list_variants(_run_dir(run_id))


@app.post("/api/runs/{run_id}/gemini")
async def gemini_variant(run_id: str, req: GeminiRequest):
    """Build the run's object the Gemini way from the chosen pictures, next to its F13 solid."""
    d = _run_dir(run_id)
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    if res.get("status") not in ("ok", "best_effort"):
        raise HTTPException(409, "this run has no finished F13 solid to compare with")
    vid = gemini_route.new_variant_id(req.inputs)
    if (d / "variants" / vid).exists():
        raise HTTPException(409, "the same variant was started this second; try again")
    _tasks[f"{run_id}/{vid}"] = asyncio.create_task(gemini_route.run_variant(d, req.inputs, variant_id=vid))
    return {"id": vid}


def _variant_dir(d: Path, variant: str) -> Path:
    v = (d / "variants" / variant).resolve()
    if v.parent != (d / "variants").resolve() or not (v / "variant.json").exists():
        raise HTTPException(404, "no such variant")
    return v


@app.get("/api/bambu/status")
async def bambu_status():
    return bambu.slicer_info()


def _model_context(run_id: str, variant: str | None) -> tuple[Path, Path, dict, dict, float, str, str]:
    d = _run_dir(run_id)
    res = _result(d)
    spec = res.get("spec") or (json.loads((d / "spec.json").read_text()) if (d / "spec.json").exists() else {})
    phrase = spec.get("object_phrase") or res.get("description") or run_id
    if variant:
        vd = _variant_dir(d, variant)
        vmeta = json.loads((vd / "variant.json").read_text())
        stl = vd / "mesh.stl"
        bbox = vmeta.get("bbox_mm") or (vmeta.get("mesh") or {}).get("bbox_mm") or {"W": 0, "D": 0, "H": 0}
        vol = float((vmeta.get("mesh") or {}).get("volume_mm3") or 0.0)
        title = f"{phrase} (Gemini {variant})"
        slug = f"{bambu.slugify(phrase)}-gemini-{bambu.slugify(variant)}"
    else:
        vd = d
        stl = d / "mesh.stl"
        bbox = spec.get("bbox_mm") or (res.get("mesh") or {}).get("bbox_mm") or {"W": 0, "D": 0, "H": 0}
        vol = float((res.get("mesh") or {}).get("volume_mm3") or 0.0)
        title = phrase
        slug = bambu.slugify(phrase)
    if not stl.exists():
        raise HTTPException(404, "this run has no STL mesh yet")
    return vd, stl, spec, bbox, vol, title, slug


@app.get("/api/runs/{run_id}/model.3mf")
async def model_3mf(run_id: str, variant: str | None = None, scale: float = 1.0):
    if not (0.01 <= scale <= 20.0):
        raise HTTPException(400, "scale must be between 0.01 and 20")
    vd, stl, _, _, _, title, slug = _model_context(run_id, variant)
    suffix = f"-{round(scale * 100)}pct" if abs(scale - 1.0) > 1e-4 else ""
    out_3mf = vd / "bambu" / f"{slug}{suffix}.3mf"
    await asyncio.to_thread(bambu.write_3mf, stl, out_3mf, title=title, scale=scale)
    return FileResponse(
        out_3mf,
        media_type="application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
        filename=out_3mf.name,
    )


class BambuRequest(BaseModel):
    variant: str | None = None
    printer: str = "p1s"
    fit_to_bed: bool = False
    mock: bool = False


@app.post("/api/runs/{run_id}/bambu")
async def send_to_bambu(run_id: str, req: BambuRequest):
    """Package the active mesh as a .3mf and open it in Bambu Studio (or simulate in mock mode)."""
    vd, stl, spec, bbox, vol, title, slug = _model_context(run_id, req.variant)
    summary = bambu.print_summary(
        bbox_mm=bbox,
        volume_mm3=vol,
        spec=spec,
        printer_id=req.printer,
        fit_to_bed=req.fit_to_bed,
    )
    scale = summary["applied_scale"]
    suffix = f"-{round(scale * 100)}pct" if abs(scale - 1.0) > 1e-4 else ""
    out_3mf = vd / "bambu" / f"{slug}{suffix}.3mf"
    pkg = await asyncio.to_thread(bambu.write_3mf, stl, out_3mf, title=title, scale=scale)
    try:
        launch = await asyncio.to_thread(bambu.open_in_bambu, out_3mf, mock=req.mock)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Could not launch Bambu Studio: {e}") from e
    q = [f"scale={scale}"] + ([f"variant={req.variant}"] if req.variant else [])
    return {
        **launch,
        "file": out_3mf.name,
        "download_url": f"/api/runs/{run_id}/model.3mf?{'&'.join(q)}",
        "summary": summary,
        "mesh_3mf": pkg,
    }


@app.get("/api/runs/{run_id}/slices.zip")
async def slices_zip(run_id: str, variant: str | None = None):
    """The run's slices, mesh and spec; with ?variant=<id>, a Gemini variant's instead."""
    d = _run_dir(run_id)
    if variant:
        run_id = f"{run_id}-gemini-{variant}"
        d = _variant_dir(d, variant)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((d / "slices").glob("*")):
            z.write(f, f"slices/{f.name}")
        for name in ("mesh.stl", "spec.json", "report.pdf", "report.md", "sections.json", "variant.json"):
            if (d / name).exists():
                z.write(d / name, name)
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{run_id}.zip"'})


@app.get("/api/runs/{run_id}/report.pdf")
async def report(run_id: str):
    """The run's PDF report; written on first ask for runs made before there was one."""
    d = _run_dir(run_id)
    pdf = d / "report.pdf"
    if not pdf.exists():
        res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
        if res.get("status") not in ("ok", "best_effort"):
            raise HTTPException(404, "this run has no report")
        await asyncio.to_thread(report_pdf.write_pdf, d, res)
    return FileResponse(pdf, media_type="application/pdf", filename=f"{run_id}-report.pdf")


app.mount("/runs", StaticFiles(directory=settings.runs_dir), name="runs")
app.mount("/static", StaticFiles(directory=ROOT / "viewer"), name="static")


@app.get("/")
async def index():
    return FileResponse(ROOT / "viewer" / "index.html")
