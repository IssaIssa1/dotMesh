"""Web app: uvicorn dotmesh.server:app --reload  ->  http://localhost:8000

All Espresso and Gemini calls stay on the server (Espresso refuses browser calls, and the
keys stay out of the page)."""
from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ROOT, get_settings
from .pipeline import NeedsInput, new_run_dir, run

settings = get_settings()
settings.runs_dir.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="dotMesh")
_tasks: dict[str, asyncio.Task] = {}


class GenerateRequest(BaseModel):
    description: str = Field(min_length=2, max_length=300)
    height_mm: float | None = Field(default=None, gt=0, le=2000)
    layer_mm: float | None = Field(default=None, gt=0, le=50)


def _run_dir(run_id: str) -> Path:
    d = (settings.runs_dir / run_id).resolve()
    if d.parent != settings.runs_dir.resolve() or not d.is_dir():
        raise HTTPException(404, "no such run")
    return d


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    rd = new_run_dir(settings, req.description)
    (rd / "status.json").write_text(json.dumps({"stage": "queued", "message": "starting", "events": []}))

    async def job():
        try:
            await run(req.description, height_mm=req.height_mm, layer_mm=req.layer_mm, run_dir=rd)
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
            item.update(status=r.get("status"), description=r.get("description"),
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
