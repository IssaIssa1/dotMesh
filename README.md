# dotMesh

**Describe an object, say it out loud, or photograph your own, and get a printable 3D model.**

F13's Espresso model draws the object as vector graphics. Gemini plans the shape and checks
every drawing. Geometry code turns the drawings into a watertight solid. dotMesh then cuts
the solid into one SVG per layer, ready to 3D print (STL, GLB, Bambu Studio 3MF) or to
laser-cut and stack.

Built at **Big Berlin Hack 2026** (Berlin, 28–29 November 2026) for the **F13 track**: "Build
the most fun experience on top of F13's unreleased model."

---

## Contents

1. [Why dotMesh](#why-dotmesh)
2. [Technology partners](#technology-partners)
3. [Quick start](#quick-start)
4. [Using dotMesh](#using-dotmesh)
5. [Architecture](#architecture)
6. [The pipeline, step by step](#the-pipeline-step-by-step)
7. [Quality gates](#quality-gates)
8. [Build routes](#build-routes)
9. [HTTP API](#http-api)
10. [Run artefacts](#run-artefacts)
11. [Configuration](#configuration)
12. [Project layout](#project-layout)
13. [Security](#security)
14. [Status and known limits](#status-and-known-limits)
15. [Development](#development)

---

## Why dotMesh

Image models produce flat raster pictures that you cannot measure or manufacture. F13's
Espresso is different: it returns **SVG**, made of clean, filled, named paths. dotMesh treats
those vectors as engineering drawings:

- A **front, side and top view** of an object are exactly the inputs a visual hull needs.
- A **named part** in the SVG (`<!--handle-->`, `<!--shadow-->`, `<!--interior-->`) says what
  to keep, what to drop and what is a hole.
- **Vector output** survives the whole pipeline. The views stay SVG, the layers are SVG, and
  1 SVG unit in a slice is 1 mm.

The result: anyone can go from "a ceramic vase with a narrow neck" (typed, spoken, or shown
in a photo) to a file they can print, without CAD skills.

---

## Technology partners

dotMesh uses four of the hackathon's partner technologies, each in the live core path.

| Partner | Product | What we used it for | Where in the code |
| --- | --- | --- | --- |
| **F13** | **Espresso**, an unreleased text- and image-to-SVG model (OpenAI-compatible API) | Every drawing in the product. (1) Orthographic **front, side and top views** from fixed word templates. (2) **Tracing** a user's photo, or a Gemini-generated straight-on picture, into an SVG view. (3) A **labelled drawing** of the user's photo, read as a face segmentation with part names, for the parts route. (4) A **round trip**: F13 redraws the fitted 3D model, and dotMesh compares that drawing with F13's first one (gate G15). (5) An **isometric reference picture** for the viewer. Espresso's named SVG components drive silhouette extraction: shadows and backgrounds are dropped by name, and openings become holes. | `dotmesh/espresso/` (client, prompts, image prep), `dotmesh/vision/`, `dotmesh/parts_route.py`, `dotmesh/roundtrip.py` |
| **Google DeepMind** | **Gemini** (`google-genai` SDK) | Five jobs. (1) **Planner** (`gemini-3.1-pro-preview`): description and photos become a typed `ShapeSpec` (object phrase, symmetry class, size, wall, layer height, which view each photo shows). (2) **Visual judge** (`gemini-3.8-flash`): gate G5 runs on every candidate drawing before geometry uses it. (3) **View generator** (`gemini-nano-banana-2.1`): redraws a photographed object straight-on from each view the solid needs, so Espresso can trace views the photo never showed. It also draws new faces in the view-cube editor. (4) **Gemini route**: an independent second build as horizontal cross-sections, compared with the F13 solid by volume IoU. (5) **Voice intent**: a transcript becomes a new description, a height, or a change to the open object. | `dotmesh/llm/gemini.py`, `dotmesh/llm/prompts.py`, `dotmesh/llm/views.py`, `dotmesh/gemini_route.py`, `dotmesh/geometry/sections.py` |
| **Gradium** | **Speech-to-text** (ASR REST endpoint) | **Voice input** in the web app. You describe an object, or say a change ("make it taller", "narrower neck"), and the form fills itself. The browser records with `MediaRecorder` and resamples to 24 kHz mono WAV. The server forwards the audio to Gradium with a boosted shape vocabulary (`neck`, `rim`, `flange`, `chamfer` and others), so the API key never reaches the page. Gemini then reads the transcript. | `dotmesh/speech.py`, `POST /api/speech`, voice section of `viewer/app.js` |
| **Aikido** | **Aikido Security** (code scanning and AI pentest) | A **security audit** of the repository (SAST, AI pentest, SSRF and XSS checks) on 2026-11-29. Findings and mitigations are in [Security](#security). | Repository-wide |

### Other technology

| Area | Technology |
| --- | --- |
| Solid modelling | [manifold3d](https://github.com/elalish/manifold): exact, always-watertight booleans, extrusions, revolves and lofts |
| 2D geometry | shapely (offsets, polygons), scikit-image and scipy (masks, signed distance, morphology), numpy |
| SVG rendering | resvg (`resvg_py`): renders Espresso's SVG to pixel masks |
| Mesh I/O | trimesh: STL, GLB, watertightness checks |
| Reports | reportlab and svglib: PDF report with vector drawings and slices |
| Photos | Pillow and pillow-heif: EXIF rotation, transparency, iPhone HEIC |
| Server | FastAPI, uvicorn, pydantic, aiolimiter (shared Espresso rate limit) |
| Viewer | Plain ES modules and three.js 0.170 (loaded from unpkg), no build step |
| Printing | Bambu Studio 3MF packaging with a print-bed check and slicer handoff on macOS |

---

## Quick start

Requirements: Python 3.12, an F13 Espresso key, and a Gemini API key. A Gradium key is
optional and enables the voice buttons.

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env              # paste ESPRESSO_API_KEY, GEMINI_API_KEY (and GRADIUM_API_KEY)
.venv/bin/uvicorn dotmesh.server:app --port 8000
```

Open <http://localhost:8000>.

> The Espresso key from the hackathon key page expires after 48 hours. When it expires,
> requests return 401 and the run stops with "Espresso key expired". Get a new key with the
> same email and update `.env`.

---

## Using dotMesh

### Web app

1. **Describe** the object, or press the microphone and say it (Gradium).
2. Optionally **add up to three photos** of your own object (drop, paste or pick; PNG, JPEG,
   WebP or HEIC), and say which side each shows, or let the planner decide.
3. **Generate.** The status line follows the stages: plan → parts / generate → draw →
   choose → volume → mesh → slice → done.
4. **Choose drawings.** When there are several usable drawings for a view, pick the one to
   build from, or ask for another.
5. **Inspect** the solid in 3D, step through the layers, and download STL, GLB, the slices as
   a ZIP, or the PDF report. You can also send the model to **Bambu Studio** as a 3MF,
   scaled to fit the chosen printer's bed.
6. **Fix the views** (optional). The view-cube editor puts any drawing of the run on any
   face, rotates it, removes or restores single parts, edits the SVG source, or has Gemini
   draw a new face. **Rebuild** makes a new run from your edits without calling Espresso
   again.
7. **Compare routes** (optional). Build the same object the Gemini way and compare volumes,
   sizes and IoU side by side.
8. **Change it by voice.** With a run open, say what to change. Gemini rewrites the
   description, and the next run records which run it came from.

### Command line

```sh
.venv/bin/python -m dotmesh "a ceramic vase with a narrow neck" --height 250 --layer 2.5
.venv/bin/python -m dotmesh --image my_vase.jpg --height 180               # from a photo; words optional
.venv/bin/python -m dotmesh "my mouse" --image side=mouse_side.jpg --image front=mouse_front.jpg
.venv/bin/python -m dotmesh --image tote.jpg --route parts                 # parts route only
.venv/bin/python -m dotmesh --image mouse.jpg --gemini photo,front,side,top   # plus a Gemini variant
.venv/bin/python -m dotmesh --reslice runs/<id> --gemini photo             # another variant of a run
.venv/bin/python -m dotmesh --spec spec.json                               # skip the planner
```

Exit codes: `0` done, `1` failed, `2` the planner needs an answer (printed as `Question: …`).

### Taking good photos

Use one object on a plain background, shot level and straight on. Round things photograph
best: a level side-on photo of a vase or bottle is its whole shape. Espresso draws a picture
from the picture's own viewpoint and ignores view words. In a probe on 2026-11-28,
"front", "side" and "top" with a three-quarter photo all came back as the same
three-quarter drawing. So a photo counts as a view only when it shows that view straight
on. Gemini's view generator covers the other views.

---

## Architecture

```mermaid
flowchart TB
  subgraph Client["Browser: viewer/ (three.js)"]
    UI[Describe / photos / voice]
    V3D[3D view · layers · view-cube editor · compare]
  end

  subgraph Server["FastAPI: dotmesh/server.py"]
    API[/REST API/]
    SPEECH[speech.py]
    PIPE[pipeline.run]
  end

  subgraph Partners["Partner APIs (server-side only)"]
    GRAD[(Gradium ASR)]
    GEM[(Gemini: planner · judge · image · slicer · voice)]
    ESP[(F13 Espresso: SVG drawings)]
  end

  subgraph Core["Pipeline modules"]
    PLAN[Plan → ShapeSpec]
    PARTS[Parts route<br/>vision/faces · geometry/fit · roundtrip]
    GENV[Generated views<br/>llm/views]
    DRAW[Draw views<br/>espresso/client + prompts]
    SIL[Silhouettes + gates<br/>vision/silhouette]
    SOLID[Solid<br/>profile · solids · hull · radial]
    OUT[Mesh + slices<br/>export · slicing]
    REP[Report<br/>report.md · report_pdf]
    GR[Gemini route<br/>gemini_route · sections]
  end

  FS[(runs/&lt;id&gt;/ on disk<br/>status.json · artefacts)]
  CACHE[(.cache/espresso<br/>request-hash cache)]
  BAMBU[Bambu Studio 3MF]

  UI -- JSON / WAV --> API
  API --> SPEECH --> GRAD
  SPEECH --> GEM
  API --> PIPE --> PLAN --> GEM
  PLAN --> PARTS --> ESP
  PLAN --> GENV --> GEM
  PARTS -. fails .-> DRAW
  GENV --> DRAW --> ESP
  ESP --- CACHE
  DRAW --> SIL --> GEM
  SIL --> SOLID --> OUT --> REP
  PARTS --> OUT
  OUT -. optional .-> GR --> GEM
  PIPE --> FS
  V3D -- polls status, loads GLB/SVG --> API
  API --> BAMBU
```

### Design principles

- **The spec is the only contract.** `ShapeSpec` (`dotmesh/spec.py`) is the planner's whole
  output and the only input later stages read. The views to draw follow from the symmetry
  class, never from free text.
- **The planner never writes image prompts.** Espresso prompts come from fixed templates
  (`dotmesh/espresso/prompts.py`). Orientation lives in the template per view (the
  appendage is always on +X), never in the object phrase.
- **Exact geometry, no voxels.** Every solid is built with manifold3d booleans, extrusions,
  revolves and lofts, so meshes are watertight by construction.
- **One source of truth for output.** Slices are cut from the final solid, so the mesh and
  the layers always agree.
- **Keys stay on the server.** Espresso refuses browser calls, and the Gemini and Gradium keys
  never reach the page.
- **Everything is inspectable.** Each run writes every drawing, mask, gate result and API call
  to `runs/<id>/`, and `status.json` is rewritten at each stage for the UI to poll.

### Coordinate frames

Millimetres, Z up, base at Z = 0, X across the front, +Y to the back.

| View | Seen from | Image right | Image up |
| --- | --- | --- | --- |
| front | −Y | +X | +Z |
| side | +X | +Y | +Z |
| top | +Z | +X | +Y |

---

## The pipeline, step by step

`dotmesh/pipeline.py: run()` runs one request end to end. Each step writes its stage to
`runs/<id>/status.json`.

### 0. Input

- A **description** (text, or a Gradium transcript that Gemini has turned into a
  description).
- Optional **photos** (`dotmesh/espresso/reference_image.py`). Any image Pillow reads is
  accepted, including HEIC. It is rotated upright from its EXIF tag, put on white if
  transparent, scaled to 1600 px and re-encoded as JPEG, which keeps it within Espresso's
  limit of one image per request, 5 MB, sent as a data URL. Pictures the browser cannot
  decode go through `POST /api/photo`.

### 1. Plan (Gemini, `stage: plan`)

Gemini's planner turns the description and photos into a `ShapeSpec`:

- `object_phrase`: 4–15 words, drawable, with material and colour, and no view words.
- `symmetry`: one of `axisymmetric`, `prismatic`, `radial`, `mirror`, `free`. This fixes
  the views to draw:

  | Symmetry | Examples | Views drawn |
  | --- | --- | --- |
  | axisymmetric | vase, bottle, pawn | front |
  | prismatic | gear, cookie cutter, coaster | top |
  | radial | three-legged stool, round table | front |
  | mirror | mug with handle, chair, car | front, side, top |
  | free | animal, sculpture | front, side, top |

- `bbox_mm`, `layer_height_mm`, `interior` (hollow, wall thickness, open ends),
  `appendage` / `second_appendage`, `radial_count` / `body_outline`, and the view each photo
  shows (`photo_views`).
- If the request is ambiguous, the planner asks a question instead. The run stops with
  `needs_input`, and the CLI exits with code 2.

The planner's spec is saved as `plan.json` before the drawings set the final W and D.

### 2a. Parts route (photo only, `stage: parts`)

This step runs for mirror, free and prismatic objects with a photo (`--route auto`). See
[Build routes](#build-routes). If it builds a solid that passes G14 and G15, the pipeline
skips to step 7. Otherwise it falls back to drawing views.

### 2b. Generated views (photo only, `stage: generate`)

Gemini's image model redraws the photographed object straight on, on white, once per view
the solid needs (`runs/<id>/generated/`). These pictures go to Espresso first, so every view
comes from the user's object.

### 3. Draw (Espresso, `stage: draw`)

Each view is drawn from its sources in order, one at a time, until a drawing passes the
gates:

1. The Gemini-generated picture of that side.
2. The user's photos of that side.
3. At most two **word templates**.

Measured behaviour that shaped these rules:

- Rewording rarely changes what Espresso draws. Drawings of one view had a median outline
  overlap of 0.94, and later wordings rescued 1 failed view in 20.
- Espresso returns identical requests from its cache (a repeat came back in 0.8 s,
  byte-identical), so a retry needs new wording.
- Espresso stops at about 200 parts (gate G13).

The client (`dotmesh/espresso/client.py`):

- Shares one rate limit across every key on the same email (2 request starts per second, 2
  requests in flight).
- Caches drawings on disk by request hash (`.cache/espresso`).
- Applies its own retry policy with a 300 s timeout and no SDK retries.
- Turns 401, 422 and image-400 responses into typed errors.
- Logs each call, with images and SVGs redacted, to `calls.jsonl`.

### 4. Silhouette (`stage: draw`)

Espresso's SVG is a set of flat filled paths grouped per named part
(`<g id="component-N"><!--name-->…`). `dotmesh/vision/silhouette.py` handles it like this:

- Recolours every part black and renders it with resvg. Colour thresholds are not used,
  because they fail on white objects.
- Drops parts that are not the object (shadow, ground, background).
- Drops see-through parts (opening, interior, cavity) only where they stick out of the
  outline, like a rim ellipse. Where the object surrounds one, it becomes a real hole.
- Keeps paint on the object (label, highlight).
- Closes hairline seams between parts with a morphological closing.

### 5. Gates and choice (`stage: choose`)

Cheap deterministic gates run first. Then Gemini visually checks every drawing that passes
(see [Quality gates](#quality-gates)). When several drawings are usable, the web app pauses
so the user can pick one per view, ask for another drawing, or leave a view out.

What happens when a view has no usable drawing:

- One of a mirror or free object's three views is **stood in for** from the other two.
- A long object's end-on front is rebuilt from the top view's proportions with a
  superellipse dome.
- Otherwise the run stops with `ViewsUnavailable` and names the straight-on photos that
  would let it through.

### 6. Solid (`stage: volume`)

| Class | Method | Module |
| --- | --- | --- |
| axisymmetric | Radius profile r(z) from the front mask, revolved about Z. Drawn base and rim arcs are squared off. | `geometry/profile.py`, `geometry/solids.py` |
| prismatic | Footprint contours from the top mask, extruded to H | `geometry/solids.py` |
| radial | Symmetrised front read row by row: body runs, plus the outermost off-axis run that gives every leg's distance and radius. Legs at 90° + 360°·k/n, each part lofted. Rounded tips are squared into flat feet. | `geometry/radial.py` |
| mirror, free | **Visual hull**: each silhouette is extruded along its line of sight, and the three prisms are intersected exactly | `geometry/hull.py` |

Visual hull details:

- **Mirror objects:** the views the mirror plane crosses are symmetrised (signed distance
  averaged with its reflection). A view drawn facing the wrong way is mirrored back.
- **Fitting W and D:** W and D are fitted to all three views. Each axis is seen twice, so a
  small disagreement is spread over the views.
- **Appendages:** Espresso cannot draw an appendage end-on (a mug's handle, a watering can's
  spout and handle), so the side view is derived from the front view's body. The top view
  is then placed on the front by the body. A round body with an appendage is revolved, and
  only the appendage comes from the hull.
- **Fragments:** pieces where the views disagree are dropped.

**Hollowing**: the cavity is an inward offset by the wall, with open ends as the spec says.
In a hull object, cavity parts narrower than two walls stay solid, so a handle stays a
handle.

### 7. Mesh (`stage: mesh`)

`geometry/export.py` writes `mesh.stl` (Z up, mm, for printing) and `mesh.glb` (Y up, for
three.js). Gate G8 requires the mesh to be watertight with exactly one body.

### 8. Slices (`stage: slice`)

`geometry/slicing.py` cuts the final solid at the layer height into `slices/layer_NNN.svg`,
plus `manifest.json` with the area of each layer. 1 SVG unit is 1 mm. Gates G10 and G11 check
the layer count and flag area jumps over 25 %.

### 9. Report and handoff (`stage: done`)

- **Report:** `report.md` and `report.pdf`. The PDF holds the drawings as vectors, a stacked
  3D view of the slices, an area-against-height chart, sample layers, every gate with its
  measured values, and the notes.
- **Gemini route (optional):** runs after the F13 result is done and never changes it.
- **Bambu Studio:** `dotmesh/bambu.py` packages the mesh as a 3MF with units and the part
  name. It checks the mesh against the bed of a Bambu P1S/X1C, A1, A1 mini or H2D (optionally
  scaling it to fit), estimates PLA mass, and opens Bambu Studio on macOS.

---

## Quality gates

Hard gates decide whether a drawing is used. Soft gates are reported in the result and the
report.

| Gate | What it checks | Kind |
| --- | --- | --- |
| G1_renders | The SVG parses and renders | hard |
| G2_clean_background | Background is clean after drops | hard |
| G3_single_object | One connected object | hard |
| G4_framing | Object is not cut off by the frame | soft |
| G5_visual | **Gemini** looks at the drawing: right object, right view, usable | hard |
| G5_mirror | Mirror IoU of a view the mirror plane crosses (≥ 0.85–0.92) | soft |
| G6_aspect | Drawn proportions within 2.5× of the plan (hard), 1.3× (soft) | hard / soft |
| G7_cross_view | Front, side and top agree on the size; no two views are the same picture | cross-view |
| G9_reprojection | How much of each drawing survives the other two in the hull | cross-view |
| G13_complete | Under Espresso's 200-part cap (otherwise possibly cut off) | soft |
| G14_parts_fit | Parts route: fitted part program matches F13's labelled faces and edges | parts |
| G15_round_trip | Parts route: F13's drawing of the model matches its drawing of the photo | parts |
| G8_mesh | Watertight, one body | mesh |
| G10_slice_validity | Expected number of layers, none negative | slices |
| G11_continuity | Layers with an area jump over 25 % are flagged | slices |

---

## Build routes

The same request can be built three ways.

### Views route (default)

Draw the views the symmetry class needs, extract silhouettes, then revolve, extrude, read
radially or build a visual hull (steps 3–6 above). This route covers every object class.

### Parts route (photo, labelled drawing)

`dotmesh/parts_route.py` handles containers and trays: a tote with a divider and a handle,
an open box with compartments.

1. F13 draws the photo **with labels**. The labelled SVG is already a face segmentation with
   part names (`vision/faces.py`).
2. A camera and a tapered box are fitted together to the tray's outline and front face
   (`geometry/camera.py`). Vanishing points are ill-conditioned on square-on photos, so
   they are not used.
3. A **part program** (tray, plates, holes) is proposed from F13's labels, and each outline
   is lifted through the fitted camera (`geometry/fit.py`). It is then fitted by rendering
   the program (`geometry/render.py`, a numpy z-buffer) and scoring it against F13's faces:
   label IoU plus an edge chamfer distance. Gate **G14**.
4. **Round trip** (`roundtrip.py`): the fitted model is rendered as a plain product shot and
   sent back to F13 without words. F13's second drawing is aligned to the first and
   compared on outline, face boundaries and holes. Gate **G15**.
5. If both gates pass, `geometry/parts.py` builds the solid, with every triangle keeping its
   F13 label, scaled to mm. Otherwise the views route runs.

### Gemini route (comparison)

`dotmesh/gemini_route.py` handles this route.

1. You choose the pictures Gemini may see: your photo, F13's accepted front, side and top,
   F13's labelled drawing, or none (words only).
2. Gemini returns 8 to 40 horizontal cross-sections: superellipses, or polygons for outlines
   like gear teeth.
3. `geometry/sections.py` lofts matching superellipses of neighbouring sections as the convex
   hull of their two outlines, extrudes everything else straight up, and unions the pieces.
   The result is always watertight.
4. Each variant lands in `runs/<id>/variants/<variant>/` with its own mesh, slices and
   `variant.json`. That file records size, volume, time, and volume IoU with the F13 solid
   (the best of four turns, because which end is the front is a guess).

A variant takes 2–3 minutes with `gemini-3.1-pro-preview`. It never holds up or changes the
F13 result.

---

## HTTP API

All endpoints are served by `dotmesh/server.py`. The viewer is served at `/`, and run files
are under `/runs/<id>/…`.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/generate` | Start a run (description, photos, size, layer, route, Gemini inputs, choose) → `{id}` |
| POST | `/api/photo` | Normalise a photo the browser cannot decode (e.g. HEIC) → JPEG data URL |
| POST | `/api/speech` | WAV body → Gradium transcript → Gemini intent (`?base=<run id>` for a change) |
| GET | `/api/runs` | List runs |
| GET | `/api/runs/{id}/status` | Current stage, message, result pointer (polled by the UI) |
| GET | `/api/runs/{id}/lineage` | The run a voice change was made from, if any |
| GET | `/api/runs/{id}/calls` | Espresso call trace and per-drawing gate results |
| GET | `/api/runs/{id}/drawings` | All drawings of the run, their parts, and the view-cube faces |
| POST | `/api/runs/{id}/choose` | Pick one drawing per view (`-1` leaves a view out) |
| POST | `/api/runs/{id}/more` | Draw one more candidate for a view |
| POST | `/api/runs/{id}/generate-face` | Gemini draws a cube face, Espresso traces it |
| POST | `/api/runs/{id}/rebuild` | New run from edited cube faces, no Espresso calls |
| GET / POST | `/api/runs/{id}/gemini` | List or start Gemini-route variants |
| GET | `/api/runs/{id}/slices.zip` | All layer SVGs and the manifest |
| GET | `/api/runs/{id}/report.pdf` | PDF report |
| GET | `/api/runs/{id}/model.3mf` | Bambu-ready 3MF |
| POST | `/api/runs/{id}/bambu` | Package and open in Bambu Studio (or mock handoff off macOS) |
| GET | `/api/bambu/status` | Whether Bambu Studio is installed, and the supported printers |

---

## Run artefacts

Every run writes `runs/<id>/`:

| File | Contents |
| --- | --- |
| `status.json` | Current stage, rewritten at every step |
| `plan.json`, `spec.json` | Planner's spec; final spec with fitted W and D |
| `result.json` | Everything the viewer shows: sizes, gates, notes, file paths, timings |
| `reference_image.jpg` (`_2`, `_3`) | The normalised photos |
| `generated/` | Gemini's straight-on views of the photo |
| `views/`, `masks/` | Every Espresso drawing (SVG, PNG) and its silhouette mask |
| `mesh.stl`, `mesh.glb` | The solid |
| `slices/` | `layer_NNN.svg` and `manifest.json` |
| `report.md`, `report.pdf` | The run report |
| `calls.jsonl` | Espresso calls (redacted), with timings |
| `llm.jsonl` | Gemini calls, with timings |
| `variants/<id>/` | Gemini-route variants |
| `bambu/` | 3MF files sent to the slicer |

---

## Configuration

All settings are read from `.env` (see `.env.example`).

| Variable | Default | Purpose |
| --- | --- | --- |
| `ESPRESSO_API_KEY` | (required) | F13 Espresso key (expires after 48 h) |
| `ESPRESSO_BASE_URL` | F13 hackathon endpoint | OpenAI-compatible base URL |
| `ESPRESSO_MODEL` | `espresso` | Model name |
| `ESPRESSO_TIMEOUT_S` | `300` | Per-request timeout |
| `ESPRESSO_MAX_RPS` | `2` | Request starts per second (shared per email) |
| `ESPRESSO_MAX_IN_FLIGHT` | `2` | Concurrent requests |
| `ESPRESSO_CACHE_DIR` | `.cache/espresso` | Drawing cache by request hash |
| `LLM_PROVIDER` | `gemini` | Only `gemini` is implemented |
| `GEMINI_API_KEY` | (required) | Gemini key |
| `GEMINI_PLANNER_MODEL` | `gemini-3.1-pro-preview` | Shape planner |
| `GEMINI_JUDGE_MODEL` | `gemini-3.8-flash` | Visual gate G5, once per drawing |
| `GEMINI_CRITIC_MODEL` | `gemini-3.1-pro-preview` | Reserved, not used yet |
| `GEMINI_SLICER_MODEL` | planner model | Gemini route |
| `GEMINI_IMAGE_MODEL` | `gemini-nano-banana-2.1` | Straight-on views and cube faces |
| `GRADIUM_API_KEY` | (optional) | Enables voice input |
| `GRADIUM_BASE_URL` | `https://api.gradium.ai/api` | Gradium API |
| `GRADIUM_LANGUAGE` | `en` | `en`, `fr`, `de`, `es`, `pt` or `any` |
| `RUNS_DIR` | `runs` | Output directory |
| `LOG_LEVEL` | `INFO` | Logging |
| `PYOPENGL_PLATFORM` | unset | `egl` or `osmesa` on a headless Linux server |

---

## Project layout

```
dotmesh/
  __main__.py          CLI
  server.py            FastAPI app and REST API
  pipeline.py          one run: plan → draw → gates → solid → mesh → slices → report; rebuild
  spec.py              ShapeSpec, the planner's contract
  config.py            settings from .env
  speech.py            Gradium speech-to-text
  parts_route.py       solid from F13's labelled drawing of a photo
  roundtrip.py         F13 redraws the fitted model (G15)
  gemini_route.py      Gemini cross-section variants and IoU comparison
  report_pdf.py        PDF report
  bambu.py             3MF packaging, bed check, Bambu Studio handoff
  espresso/            client (rate limit, cache, retries, trace), prompt templates, photo prep
  llm/                 Gemini planner, judge, voice intent, view generator, prompts
  vision/              SVG → silhouette and gates G1–G4; labelled drawing → faces
  geometry/            profile, solids, hull, radial, sections, camera, fit, parts, render,
                       slicing, export
viewer/                index.html, app.js (three.js), logo
tests/                 geometry, hull, radial, parts, silhouette, pipeline, Gemini route, Bambu
```

The design notes behind the pipeline are in `SVG Slices to 3D Build Plan.md`,
`Parts From Drawing Plan.md` and `F13 Role Analysis.md`. The F13 API reference is in the two
`f13-espresso-api*.pdf` files.

---

## Security

- **Secrets stay on the server.** Espresso, Gemini and Gradium are only called from the
  server, and `.env` is git-ignored.
- **Path safety.** Run and variant ids from requests are resolved and must sit directly
  inside `runs/` (or a run's `variants/`). Anything else returns 404.
- **Input limits.** Photos are capped at about 36 MB as data URLs and re-encoded by Pillow
  before they leave the server. Audio is capped at 16 MB (about 5 minutes), and recordings
  shorter than 2 KB are rejected.
- **Redacted logs.** Call logs replace SVGs and photos with size notes.
- **Aikido scan (2026-11-29).** Aikido's SAST and AI pentest flagged these issues for triage:
  - `innerHTML` writes in `viewer/app.js` (possible XSS)
  - standard-library XML parsing of Espresso SVGs in `vision/` (switch to `defusedxml`)
  - file reads from run paths in `pipeline.py`, `parts_route.py`, `gemini_route.py` and
    `llm/views.py` (covered by the run-id check above)
  - low-severity SSRF hints on fixed outbound URLs (`speech.py`, `app.js`)

  The full report is generated from the Aikido dashboard.
- **Deployment.** The server has no authentication and is meant for one user on
  `localhost`. Put it behind an authenticating reverse proxy before exposing it.

---

## Status and known limits

| Object class | Views | State |
| --- | --- | --- |
| Axisymmetric (vase, pawn, bottle) | front | working |
| Prismatic (gear, cookie cutter, coaster) | top | working |
| Radial (three-legged stool, round table, tripod) | front | working (legs read from the front view) |
| Mirror (mug with handle, chair) | front, side, top; front and top with an appendage | working (visual hull) |
| Free (animal, sculpture) | front, side, top | working (visual hull, as drawn; boxy on curvy shapes) |
| Trays and containers from a photo | labelled drawing | working (parts route, falls back to views) |

Known limits, measured on 2026-11-28:

- **Some views cannot be drawn from words.** A mouse's front came back as its top, and a
  stool's side came back as a three-quarter view. A Gemini-written corrective phrase and a
  guide picture fixed neither. A straight-on photo, or Gemini's generated view of that side,
  is the fix.
- **Visual hulls are boxy on curvy free-form shapes**, because three silhouettes cannot carve
  concavities.
- **The 200-part cap.** Very detailed objects (an engine) may be cut off, and G13 reports it.
- **Run time.** Across 21 local runs the median was 50 s (21 s to 4 min), mostly Espresso and
  Gemini latency. The Gemini judge takes about 9 s per drawing. Repeated requests come from
  the Espresso cache.

---

## Development

```sh
.venv/bin/python -m pytest -q tests
```

The tests cover geometry (revolve, extrude, hull, radial, sections), silhouette extraction,
the parts fit, drawing choice, the Gemini route and Bambu packaging. Partner APIs are faked
where a test needs them.

Several sessions often work in parallel, so each change is made in its own git worktree (see
`CLAUDE.md`).

---

Built in 30 hours at Big Berlin Hack 2026 with F13 Espresso, Google Gemini, Gradium and Aikido.
