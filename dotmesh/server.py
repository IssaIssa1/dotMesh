"""Web app: uvicorn dotmesh.server:app --reload  ->  http://localhost:8000

All Espresso and Gemini calls stay on the server (Espresso refuses browser calls, and the
keys stay out of the page)."""
from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .config import ROOT, get_settings
from .espresso import reference_image
from .espresso import prompts as esp_prompts
from .espresso.client import EspressoClient, EspressoError, KeyExpired
from .llm.views import ViewGenerator
from .pipeline import FACE_OF_VIEW, FACES, FaceEdit, NeedsInput, faces_by_view, new_run_dir, rebuild, run
from .spec import ShapeSpec
from .vision import silhouette

settings = get_settings()
settings.runs_dir.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="dotMesh")
_tasks: dict[str, asyncio.Task] = {}


class GenerateRequest(BaseModel):
    description: str = Field(default="", max_length=300)
    height_mm: float | None = Field(default=None, gt=0, le=2000)
    layer_mm: float | None = Field(default=None, gt=0, le=50)
    # a reference photo of the user's own object, as a data URL (data:image/...;base64,...)
    image: str | None = Field(default=None, max_length=36_000_000)

    @model_validator(mode="after")
    def _something_to_draw(self) -> "GenerateRequest":
        self.description = self.description.strip()
        if len(self.description) < 2 and not self.image:
            raise ValueError("describe the object or attach a photo of it")
        return self


def _run_dir(run_id: str) -> Path:
    d = (settings.runs_dir / run_id).resolve()
    if d.parent != settings.runs_dir.resolve() or not d.is_dir():
        raise HTTPException(404, "no such run")
    return d


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    image = None
    if req.image:
        try:  # checked before the run starts, so a bad picture is a 400 with the reason
            image = reference_image.from_data_url(req.image)
        except reference_image.BadImage as e:
            raise HTTPException(400, f"reference photo: {e}") from e
    rd = new_run_dir(settings, req.description or "from photo")
    (rd / "status.json").write_text(json.dumps({"stage": "queued", "message": "starting", "events": []}))

    async def job():
        try:
            await run(req.description, height_mm=req.height_mm, layer_mm=req.layer_mm, run_dir=rd,
                      image=image)
        except NeedsInput:
            pass  # status.json already holds the question
        except Exception:  # noqa: BLE001 - status.json already holds the error
            pass

    _tasks[rd.name] = asyncio.create_task(job())
    return {"id": rd.name}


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
            item.update(status=r.get("status"), description=r.get("description"), photo=bool(r.get("reference_image")),
                        thumb=(r.get("reference") or next(iter((r.get("views") or {}).values()), {}).get("png")))
        elif st.exists():
            s = json.loads(st.read_text())
            item.update(status="running" if not s.get("done") else s.get("stage"), description=d.name)
        out.append(item)
    return out[:60]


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

    def add(run: str, rel: str, view: str, label: str, drop: list[str] | None = None,
            colors: dict[str, str] | None = None) -> str:
        src = f"{run}/{rel}"
        if any(i["src"] == src for i in items):
            return src
        try:
            parts = silhouette.list_parts(_svg_src(src))
        except Exception:  # noqa: BLE001 - a drawing that does not parse is still listed
            parts = []
        items.append({"src": src, "url": f"/runs/{src}", "view": view, "label": label, "parts": parts,
                      "drop": drop if drop is not None else [p["id"] for p in parts if p["dropped"]],
                      "colors": colors or {}})
        return src

    for view, cands in (rres.get("candidates") or {}).items():
        for c in cands:
            add(root, c["svg"], view, f"{view} · {c.get('label') or 'wording ' + str(c['index'] + 1)}")
    for g in _jsonl(d / "faces_generated.jsonl"):  # faces generated in the editor
        add(run_id, g["svg"], g["view"], g["label"])
    faces: dict[str, str] = {}
    if res.get("faces"):
        for face, info in res["faces"].items():
            faces[face] = add(run_id, info["source_svg"], info["view"], f"your edit ({face} face)",
                              info.get("drop"), info.get("colors"))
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
    return {"run": run_id, "symmetry": spec.get("symmetry"), "appendage": spec.get("appendage"),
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
    # component id -> colour (#rrggbb): parts painted one colour are one object in every view
    colors: dict[str, Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]] = Field(default_factory=dict)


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
        faces.append(FaceEdit(f.face, f.svg or _svg_src(f.src), f.drop, f.src or "edited SVG",
                              {k: v.lower() for k, v in f.colors.items()}))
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


@app.get("/api/runs/{run_id}/slices.zip")
async def slices_zip(run_id: str):
    d = _run_dir(run_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((d / "slices").glob("*")):
            z.write(f, f"slices/{f.name}")
        for name in ("mesh.stl", "spec.json", "report.md"):
            if (d / name).exists():
                z.write(d / name, name)
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{run_id}.zip"'})


app.mount("/runs", StaticFiles(directory=settings.runs_dir), name="runs")
app.mount("/static", StaticFiles(directory=ROOT / "viewer"), name="static")


@app.get("/")
async def index():
    return FileResponse(ROOT / "viewer" / "index.html")
