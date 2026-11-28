# SVG Slices to 3D: Build Plan

Nov 28, 2026 · @Issa

The system turns a described object into a stack of SVG slice layers and a 3D mesh. Claude acts as orchestrator, the F13 Espresso model draws orthographic views, and deterministic geometry code builds the volume and cuts the slices. Espresso never draws slices directly, because it cannot see earlier outputs and cannot reproduce a drawing.

## Roles and scope

Three components with strictly separated responsibilities. Only the orchestrator makes decisions; the other two are tools.

| Component | Role | Decides | Never does |
| --- | --- | --- | --- |
| Orchestrator (Claude) | Plans, calls tools, inspects results visually, judges quality, retries | Symmetry class, dimensions, views, prompt wording, accept or reject | Hand-edit geometry outside the tool interface |
| Espresso (F13) | Draws one view of the object per call as SVG, optionally with an aligned photo | Nothing: it executes the request text | See earlier outputs, draw slices, guarantee scale |
| Geometry engine (Python) | Rasterises views, extracts silhouettes, builds the volume, slices, meshes, renders | Nothing: deterministic given its inputs | Call Espresso or change the spec |

**In scope:** text description in; SVG slice stack, watertight mesh (STL and GLB), previews and a run report out. Object classes: axisymmetric, prismatic, mirror-symmetric and free-form solids.

**Out of scope for the first release:** image or mesh input (a mesh needs no model: it is sliced directly), multi-material output, articulated or moving parts, guaranteed CAD-grade accuracy.

## Espresso constraints and design decisions

Every constraint below comes from the Espresso API docs and forces one decision in this plan.

| Constraint | Consequence | Decision |
| --- | --- | --- |
| Text in, one SVG out; no image input | A slice cannot be drawn while seeing the previous one | Espresso draws whole views, never slices |
| Stateless, no seed; same text gives a different drawing | Separately drawn slices or views disagree in scale and detail | Normalise every view to the spec dimensions; check views against each other; draw several candidates and pick |
| Draws things "as they look": illustration style with strokes, shading, detail | SVG paths are not usable geometry | Rasterise and extract the silhouette mask; never parse paths as geometry |
| View and perspective are not parameters; only the words choose them | A three-quarter view breaks reconstruction | Prompt templates ask for orthographic views; a gate rejects perspective drawings |
| `photo: true` returns a PNG aligned to the drawing | Extra signal for shape and depth | Used in a later phase for depth refinement and for critique |
| `labels: true` names parts beside the drawing | Label text would pollute the silhouette | Views are drawn with `labels: false`; a separate labelled call is optional, for part names only |
| 2 requests per second per email; up to 300 s per drawing; 429 with Retry-After | Throughput is bounded by generation time, not by the rate limit | Async client, shared rate limiter, client retries off, own retry policy |
| Key valid 48 h; 401 when expired | Long runs can fail mid-way | Key from environment; a 401 stops the run and asks the user for a new key |
| 422 when the words name nothing drawable | Abstract or odd wording fails | The orchestrator rephrases with a concrete noun |
| Called from a server, not a browser | No direct calls from the viewer | All Espresso calls go through the backend |

## Architecture

&#91;embedded content: architecture · orchestrator, Espresso, geometry engine\]

The orchestrator is the only decision-maker: Espresso returns drawings, the geometry engine returns measurements and files, and every accept, retry or stop is the orchestrator's call.

## Coordinate frame, shape spec and view strategy

**Frame.** Right-handed, millimetres. X is width (left to right in the front view), Y is depth (front to back), Z is height, with Z = 0 at the base. Each view is an orthographic projection onto one plane:

| View | Projection plane | Image right | Image up | Gives |
| --- | --- | --- | --- | --- |
| Front | XZ | +X | +Z | Width profile w\_x(z) |
| Side (from the right) | YZ | +Y (toward the back) | +Z | Depth profile w\_y(z) |
| Top (from above) | XY | +X | +Y (back at the top) | Footprint |

**Shape spec.** The orchestrator writes one JSON spec per object; every later stage reads only this spec and the tool outputs. Fields:

- `object`: a concrete noun phrase Espresso can draw, such as "a ceramic vase with a narrow neck"
- `symmetry`: `axisymmetric` | `prismatic` | `mirror` | `free`; for `mirror`, also `mirror_axis`: `x` (left and right halves match in the front view) or `y` (front and back halves match)
- `bbox_mm`: width W, depth D, height H
- `layer_height_mm`: slice spacing (default 1.0)
- `views`: the list of views to draw, derived from `symmetry` (table below)
- `interior`: `solid` | `hollow` with `wall_mm` and `open_top` / `open_bottom` flags
- `features`: expected landmarks along Z (for example "neck at 0.75 H", "handle from 0.3 H to 0.7 H"), used for the cross-view check
- `parts`: optional named parts with their Z range
- `notes`: anything the description implies that silhouettes cannot show

**View strategy by symmetry class.** Fewer views mean fewer chances for drawings to disagree, so each class uses the minimum that defines its shape.

| Symmetry | Examples | Views drawn | Volume method |
| --- | --- | --- | --- |
| Axisymmetric | Vase, bottle, cup body, chess pawn | Front | Revolve the radius profile r(z) about Z |
| Prismatic | Gear, cookie cutter, letter, bracket | Top | Extrude the footprint over H |
| Mirror | Chair, car, mug with handle, toy robot | Front, side, top | Visual hull, mask mirrored about the symmetry plane |
| Free | Sculpture, animal, irregular tool | Front, side, top, plus photo for depth (later phase) | Visual hull, depth refinement later |

A mug is a combined case: the body is axisymmetric and the handle is not. It is handled as `mirror` with `mirror_axis: y`: the handle points to +X, so the handle opening shows in the front view, and the front and back halves match.

## Pipeline stages

Nine stages run in order. Stages 3 to 5 repeat per view; any stage can send the run back to an earlier one through the orchestrator loop.

| # | Stage | Executor | Input | Output | On failure |
| --- | --- | --- | --- | --- | --- |
| 1 | Intake | Orchestrator | User description | Clarified description; questions only if the object or size is undefined | Ask the user one question |
| 2 | Plan | Orchestrator | Description | Shape spec (JSON) | Re-plan after a critique |
| 3 | Draw | Espresso via `draw` tool | Prompt from template + spec | N candidate SVGs per view | 422: rephrase; 429, 502, 504: retry with backoff; 401: stop |
| 4 | Silhouette | Geometry engine | SVG | Binary mask, tight crop, aspect ratio | Unusable mask: reject candidate |
| 5 | View gate | Engine scores, orchestrator decides | Mask + rendered PNG | Accepted view, normalised to mm | Next candidate, else redraw with new wording |
| 6 | Volume | Geometry engine | Accepted masks + spec | Occupancy grid or analytic solid | Fails only on bugs: stop and report |
| 7 | Mesh | Geometry engine | Volume | Watertight mesh (STL, GLB) | Repair; if still open, report |
| 8 | Slice | Geometry engine | Mesh | One SVG per layer + manifest | Fails only on bugs: stop and report |
| 9 | Critique | Critic (separate Claude instance); orchestrator acts on it | Mesh renders, drawings, description | Score 1 to 5 and a list of corrections | Below threshold: back to stage 2 or 3 |

### Key algorithms

**Stage 4, silhouette extraction.**

1. Strip all `<text>` elements and elements with opacity below 0.5 (labels, ground shadows) from the SVG.
2. Render with resvg at 2048 px on the long side.
3. Background colour = the dominant border colour. Foreground = pixels that differ from it by more than a colour-distance threshold, or have alpha above 0.
4. Morphological close (3 px). Fill only holes smaller than 0.5 % of the mask area, so real openings such as a handle loop survive.
5. Keep the largest component and any component above 2 % of its area; crop tightly.

**Stage 5, normalisation.** The front view is the reference: it fixes W:H. The side view fixes D:H and is scaled to the same H. The top view must agree with the W and D found from front and side within 15 %. The spec's W and D are updated from the drawings when they lie within 30 % of the orchestrator's estimate; outside that, the view is rejected as a likely wrong object or view. Prismatic objects have only a top view: it fixes W:D, and H comes from the spec.

**Stage 6, volume.**

- Grid resolution = min(layer height / 2, longest dimension / 400).
- Axisymmetric: find the best mirror axis of the front mask; r(z) = mean of left and right half-widths; revolve analytically.
- Prismatic: footprint polygon extruded from Z = 0 to H.
- Mirror and free: visual hull. A voxel is kept when its projection lies inside every accepted mask. For `mirror`, the two masks that contain the mirrored axis (front and top for `x`, side and top for `y`) are symmetrised first by averaging their signed distance fields with their reflection, which avoids the shrink of intersection and the growth of union.
- Hollow: cavity = the solid eroded by `wall_mm` (distance transform on grids; an inward offset of the profile or footprint for analytic solids). With `open_top`, the cavity extends to Z = H; with `open_bottom`, to Z = 0.

**Stage 7, mesh.** Axisymmetric and prismatic solids are meshed exactly (revolve, extrude). Grids: Gaussian blur (sigma 1 voxel), marching cubes at 0.5, Taubin smoothing (keeps volume), normal fix, watertight check.

**Stage 8, slicing.** Slices are cut from the final mesh, so the SVG layers and the STL always agree. Planes at z\_k = (k + 0.5) x layer height, for k = 0 to ceil(H / layer height) - 1. Polygons are simplified (tolerance 0.05 mm), outer rings counter-clockwise, holes clockwise.

## Orchestration logic

The orchestrator works only through the tools below. Every tool writes its output into the run directory and returns paths and scores, so each step is reproducible and inspectable.

### Tool interface

| Tool | Arguments | Returns |
| --- | --- | --- |
| `draw` | view, prompt, n\_candidates, photo | Candidate SVG paths (and PNG if photo); error code if any |
| `render_svg` | svg path | PNG for the orchestrator to look at |
| `extract_silhouette` | svg path | Mask path, aspect ratio, component count, gate scores |
| `check_views` | accepted masks, spec | Normalised masks, updated W/D/H, cross-view feature alignment score |
| `build_volume` | spec, masks | Volume path, voxel count, bounding box |
| `mesh_volume` | volume path | STL and GLB paths, watertight flag, volume in mm³ |
| `slice_mesh` | mesh path, layer height | Slice directory, manifest path, layer count |
| `render_mesh` | mesh path | Front, side, top and isometric PNGs |
| `write_report` | run directory | Report path |

### Prompt templates

The planner writes `object_phrase`; code inserts it verbatim into fixed F13 templates, so the planner never writes image prompts and all views describe the same object. The full prompts are in the Prompts section below.

### Control loop

1. Write the spec. If the user enabled spec approval, show it and wait.
2. For every view in the spec, in parallel: draw candidates two at a time, up to 3 per round, and extract their silhouettes. Accept the first candidate that passes every automatic gate and the visual check, and stop drawing that view. If none passes, redraw with the next wording variant; at most 3 rounds per view.
3. Run `check_views`. If features do not line up, redraw the view with the lowest gate score; at most 2 rounds.
4. Build the volume, mesh it, slice it, render it.
5. A separate critic instance, which never sees this plan or the orchestrator's reasoning, scores the renders against the description and the accepted drawings. Score 4 or higher: finish. Otherwise classify the fault:
   - Spec fault (wrong size, symmetry class, interior): fix the spec and rebuild from step 4 without new draws.
   - View fault (a feature missing or distorted in a drawing): redraw that view from step 2.
   - At most 2 critique iterations.
6. Write the report and return the outputs.

### Budgets and stop rules

- Espresso calls per object: at most 36 (3 views x 3 candidates x 3 rounds = 27, plus 9 for critique redraws).
- Concurrency: at most 2 requests in flight and 2 starts per second, shared across every key of the same email. The API also limits requests "at once" without stating the number; phase 0 measures it.
- Retries: 429 waits for Retry-After; 502 and 504 retry twice with backoff; 422 switches wording; 401 pauses the run and asks the user for a new key.
- Stop with success when all gates pass and the critique scores 4 or higher.
- Stop with best effort when the budget is spent: return the best result so far, marked as below threshold in the report, with the reasons.

### State and caching

Each run has its own directory: `spec.json`, `views/`, `masks/`, `volume.npz`, `mesh.stl`, `mesh.glb`, `slices/`, `renders/`, `report.md` and `calls.jsonl`, which logs every Espresso request, status, duration and output path, never the API key. Espresso results are cached by a hash of the request body plus a candidate index. The same text gives a different drawing each time, so the index keeps candidates distinct, and the cache lets geometry stages be rerun without new calls.

## Prompts

The planner writes a JSON spec; code fills fixed F13 templates from it. Free-written image prompts are never sent, so every view of an object uses the same `object_phrase`.

### Planner system prompt

```text
You are the shape planner for a pipeline that turns a described object into a 3D solid.
A separate image model (F13 Espresso) will draw orthographic views of the object from
text only. Geometry code then builds the solid from those views and slices it.
You never draw and never write image prompts. You output one JSON spec and nothing else.

RULES

1. object_phrase
   - One concrete, drawable object as a noun phrase, 4 to 15 words.
   - Include material and colour if they matter: "a ceramic vase with a narrow neck".
   - Never include view words (front, side, top, section, elevation), backgrounds,
     labels, text, people, scenes or multiple objects.
   - The same phrase is reused verbatim for every view, so it must fully identify
     the shape.

2. symmetry: choose exactly one
   - "axisymmetric": round about a vertical axis (vase, bottle, pawn, cup without handle).
   - "prismatic": constant cross-section along the height (gear, cookie cutter, letter,
     flat bracket).
   - "mirror": one mirror plane (chair, car, mug with handle, toy robot).
     Also set mirror_axis:
       "x" = left and right halves match in the front view,
       "y" = front and back halves match (for example a handle pointing to +X).
   - "free": no useful symmetry (animal, sculpture).
   If two classes fit, choose the one that needs fewer views.

3. Orientation
   - Z is up, the object stands on Z = 0.
   - X is width as seen from the front, Y is depth.
   - Put any handle, spout or arm on the +X side (the viewer's right in the front view).
   - State the orientation inside object_phrase when it matters, for example
     "a coffee mug with a handle on the right".

4. views: derived from symmetry, never anything else
   - axisymmetric: ["front"]
   - prismatic: ["top"]
   - mirror and free: ["front", "side", "top"]

5. bbox_mm
   - A realistic size in millimetres for a typical real example: W (X), D (Y), H (Z).
   - If the user gave a size, use it exactly and set size_source to "user",
     otherwise "estimate".

6. layer_height_mm
   - Use the user's value if given.
   - Otherwise H / 100, rounded to 0.1 mm, clamped to the range 0.2 to 5.

7. interior
   - "solid", or "hollow" with wall_mm, open_top and open_bottom.
   - Silhouettes cannot show cavities, so declare every cavity that matters here.

8. features
   - Landmarks along Z that a silhouette shows, each with z_frac (0 to 1 of H):
     widest point, narrowest neck, a handle span, a rim.
   - 0 to 6 entries.
   - Used to check that views agree, so only list what is clearly visible from outside.

9. parts
   - Optional named parts with z_frac ranges, for reporting only.

10. notes
   - Anything the views cannot capture (hidden cavities, thin features under 2 mm,
     moving parts), in one or two short sentences.

11. If the request names no physical object, or the size or object is ambiguous in a way
    that changes the shape, return {"question": "<one short question>"} instead.

12. On a revision request you also receive the previous spec and critic notes.
    Change only the fields the notes concern, and list the changes in "revision_note".

OUTPUT
Valid JSON only, matching this schema.
No markdown, no comments, no fields beyond the schema.

{
  "object_phrase": string,
  "symmetry": "axisymmetric" | "prismatic" | "mirror" | "free",
  "mirror_axis": "x" | "y" | null,
  "views": ["front" | "side" | "top"],
  "bbox_mm": {"W": number, "D": number, "H": number},
  "size_source": "user" | "estimate",
  "layer_height_mm": number,
  "interior": {"type": "solid" | "hollow", "wall_mm": number | null,
               "open_top": boolean, "open_bottom": boolean},
  "features": [{"name": string, "z_frac": number}],
  "parts": [{"name": string, "z_from": number, "z_to": number}],
  "notes": string,
  "revision_note": string | null
}
```

**Planner user message.**

```text
Object request: {user_description}
User constraints: {size, layer height, use case, or "none"}
Previous spec: {json or "none"}
Critic notes: {text or "none"}
```

**Example output** for "a coffee mug":

```json
{"object_phrase":"a white ceramic coffee mug with a handle on the right",
 "symmetry":"mirror","mirror_axis":"y","views":["front","side","top"],
 "bbox_mm":{"W":120,"D":85,"H":95},"size_source":"estimate","layer_height_mm":1.0,
 "interior":{"type":"hollow","wall_mm":4,"open_top":true,"open_bottom":false},
 "features":[{"name":"rim","z_frac":1.0},{"name":"handle top","z_frac":0.8},{"name":"handle bottom","z_frac":0.25}],
 "parts":[{"name":"body","z_from":0,"z_to":1},{"name":"handle","z_from":0.25,"z_to":0.8}],
 "notes":"Cavity depth comes from the spec; silhouettes cannot show it.","revision_note":null}
```

### F13 view templates

Code inserts `{object}` = `object_phrase`. Every call sends `labels: false` and no `language`; `photo: true` only for free-form objects once depth refinement exists (phase 4).

```text
FRONT:
{object}, front elevation, orthographic, seen straight on at eye level, no perspective, centred, single object, plain white background, no shadow, no text

SIDE:
{object}, side elevation seen from the right, orthographic, seen straight on at eye level, no perspective, centred, single object, plain white background, no shadow, no text

TOP:
{object}, top view seen from directly above, plan view, orthographic, centred, single object, plain white background, no shadow, no text
```

### Retry wordings

Used in order when a candidate fails a gate; each round of the control loop moves to the next one.

```text
R1 (G5 fail: shown at an angle or in perspective):
technical drawing: {view_name} of {object}, flat orthographic projection, no depth, no shading

R2 (G2 or G3 fail: cluttered background or several objects):
silhouette of {object} seen from {the front | the right | directly above}, one object, plain white background

R3 (G6, G7 or critique fail: wrong object or proportions):
{object}, {view template}, {one sentence from the critic, e.g. "the neck is narrow and tall"}
```

### Critic reference drawing

Used only as a visual reference for the critique, never for geometry.

```text
{object}, isometric view from the front right, plain white background, no shadow, no text
```

### Early probe evidence

Six calls through the local workbench (about 10 s each, no errors) informed these templates:

- Front and top views of a vase and a mug came back clean, centred and on plain backgrounds, with only slight rim ellipses. Mug front and top views agreed on the handle side.
- Two different wordings of the vase front view returned byte-identical SVGs. Retries therefore change the content of the request (R3), not only its style.
- A request for a horizontal cross-section returned a whole side-view vase. No template asks for a section.
- Stating the handle side in `object_phrase` kept the mug's views consistent, which is why the planner fixes orientation through the phrase.

## Validation gates and quality metrics

Every gate is a cheap, deterministic check, except the visual check and the critique, which the orchestrator makes by looking at rendered images. Thresholds are starting values; phase 0 calibrates them on real Espresso output.

| # | Gate | Stage | Metric | Start threshold | On fail |
| --- | --- | --- | --- | --- | --- |
| G1 | Renders | 4 | SVG parses and renders | Yes | Reject candidate |
| G2 | Clean background | 4 | Border pixels classed as foreground | 1 % or less | Reject candidate |
| G3 | Single object | 4 | Largest component share of foreground | 90 % or more (spec parts excepted) | Reject candidate |
| G4 | Framing | 4 | Object height share of image height | 20 % to 95 % | Reject candidate |
| G5 | Orthographic | 5 | Orchestrator visual check: straight-on, no visible top or bottom ellipse; for axisymmetric fronts also mirror IoU | Pass; mirror IoU 0.92 or more | Reject candidate |
| G6 | Aspect | 5 | Drawing aspect vs spec estimate; top view vs front and side | Within 30 %; within 15 % | Reject candidate |
| G7 | Cross-view features | 5 | Mirror and free only: Z of matching landmarks (width maxima and minima) in front and side profiles | Within 5 % of H | Redraw worst view |
| G8 | Mesh integrity | 7 | Watertight, body count, bounding box vs spec | Watertight; bodies = spec parts; within 2 % | Repair, else stop |
| G9 | Reprojection | 7 | IoU of mesh silhouette vs accepted mask per view | 0.95 or more | Stop: pipeline bug |
| G10 | Slice validity | 8 | Layer count = ceil(H / layer height); all polygons valid | Exact; all valid | Stop: pipeline bug |
| G11 | Slice continuity | 8 | Area change between adjacent layers away from spec features | 25 % or less | Flag in report |
| G12 | Critique | 9 | Orchestrator score on the checklist below | 4 of 5 or more | Fix spec or redraw |

G9 is close to 1 by construction for a visual hull, so it detects bugs, not quality. Quality is judged by G12, on this checklist:

- Overall proportions match the description.
- Every feature named in the spec is present at the right height.
- The stated symmetry holds.
- No artefacts: spikes, stair steps, unwanted holes or bridges.
- Interior matches the spec (solid, or hollow with the wall thickness and openings stated).

Phase 0 also measures one metric that is not a gate: repeat stability, the IoU of normalised masks from the same prompt drawn 3 times.

## Build phases

Five phases, each closed by measurable exit criteria. Phase 0 decides, per symmetry class, whether the main path or the fallback path is built. All phases use one fixed benchmark of 20 objects, 5 per symmetry class, so results stay comparable.

1. **Phase 0: Espresso probe.**
   - Draw every benchmark object in each view its class needs, with 4 wordings (the default template, R1, R2, and a diagram-mode variant "orthographic {view} diagram of {object}"), 3 repeats each (about 480 calls).
   - Measure: pass rate of G1 to G6 per wording, repeat stability, latency distribution, the real "at once" concurrency limit, whether a wording comes back as a drawing or a diagram, and whether top views are honoured.
   - Exit: per class, at least one wording with 60 % or more passing G1 to G6 and repeat stability of 0.8 or more. Classes that miss go to the fallback path.
   - Output: default and retry wordings per view, calibrated thresholds, measured concurrency.
2. **Phase 1: geometry core for axisymmetric and prismatic objects.**
   - Build `extract_silhouette`, revolve and extrude, `mesh_volume`, `slice_mesh`, `render_mesh`.
   - Synthetic tests with known answers: a drawn cylinder, cone and gear must reconstruct within 1 % of their analytic volume; slice count and polygon validity exact.
   - Exit: all synthetic tests pass; 8 of the 10 axisymmetric and prismatic benchmark objects reach G12 of 4 or more, with the orchestrator running the steps by hand.
3. **Phase 2: multi-view visual hull.**
   - Build `check_views`, the visual hull, mirror symmetrisation and the hollow cavity.
   - Synthetic tests: render orthographic silhouettes of known meshes, reconstruct, compare with the true visual hull (IoU 0.98 or more).
   - Exit: synthetic tests pass; 7 of the 10 mirror and free benchmark objects reach G12 of 4 or more.
4. **Phase 3: automated orchestration loop.**
   - Candidate ranking, retries, budgets, rate limiter, cache, critique iterations, report.
   - Exit: the full benchmark runs unattended within budget; 15 of 20 objects reach G12 of 4 or more; every failure has a stated cause in its report.
5. **Phase 4: extensions.**
   - Depth refinement from `photo: true` for free-form objects.
   - Part names from a labelled call, attached to the mesh regions.
   - Web viewer with an exploded layer view.
   - Extra exports: DXF per layer for laser cutting, 3MF for printing.

**Fallback path,** for any class phase 0 rejects: the orchestrator writes the geometry itself as parameters (radius profile points for axisymmetric, footprint polygon for prismatic, key cross-sections for a loft), and the geometry engine builds the solid from them. Espresso then draws only a reference picture that the critique compares against. This adds a loft builder to the volume stage; everything after the volume stage is reused unchanged.

## Tech stack, repo layout and outputs

**Stack.**

| Layer | Choice | Why |
| --- | --- | --- |
| Orchestrator | Claude through the Anthropic API with tool use (or the Agent SDK); tools exposed as an MCP server | Tool calls are logged and swappable |
| Espresso client | `openai` AsyncOpenAI, timeout 300 s, `max_retries=0`, `aiolimiter` | Matches the API docs; own retry policy |
| Spec | `pydantic` models with exported JSON schema | Validates every spec the orchestrator writes |
| SVG rendering | `resvg` (Python bindings), CairoSVG as fallback | Fast, faithful rendering |
| Image processing | NumPy, OpenCV, SciPy (`ndimage` distance transform), scikit-image | Masks, morphology, contours, marching cubes |
| Geometry | trimesh, shapely, manifold3d | Meshes, polygons, robust repair and booleans |
| Mesh rendering | pyrender with headless OpenGL (EGL or OSMesa) | Views for the critique |
| Viewer (phase 4) | three.js | Exploded layer view in the browser |
| Tests | pytest, synthetic fixtures, benchmark runner CLI | Known-answer tests and repeatable benchmarks |

**Repo layout.**

```
svg2solid/
  orchestrator/   tool definitions, system prompt, control loop
  espresso/       client, rate limiter, cache, prompt templates
  vision/         SVG cleaning and rendering, silhouettes, gates G1 to G7
  geometry/       normalisation, revolve, extrude, visual hull, cavity, mesh, slices
  render/         mesh renders for the critique
  spec/           pydantic schema
  viewer/         three.js viewer (phase 4)
  tests/          synthetic known-answer fixtures
  benchmark/      20 objects, runner, results
  runs/           one directory per run
```

**Output formats.**

- Slice SVG, one file per layer: the top-view frame (+X right, back of the object at the top), `viewBox="0 0 W D"` with `width` and `height` in mm, so 1 unit is 1 mm. One `<path fill-rule="evenodd">` per connected region, holes included as inner rings. No strokes, styles or transforms. Attributes `data-layer` and `data-z-mm` on the root element.
- `manifest.json`: units, layer height, layer count, Z of each layer, bounding box, file names, spec hash.
- `mesh.stl` (binary, mm) and `mesh.glb`.
- `report.md`: spec, accepted views with images, gate scores, call log summary, critique and any failures with their causes.

## Risks and mitigations

The two highest risks both concern Espresso's drawing behaviour, which is why phase 0 comes before any geometry work.

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Espresso ignores "orthographic" and draws perspective or three-quarter views | High | Main path blocked for that class | Wording variants, gate G5, fallback path |
| Independently drawn views of one object disagree | High | Distorted visual hull | Verbatim object phrase, fewest views per class, candidates, gates G6 and G7 |
| Concavities invisible in silhouettes (bowl interior, saddle) | Certain for some objects | Wrong solid | Interior from the spec; fallback path; stated in the report |
| Illustration details (outlines, shadows, ground lines, reflections) corrupt masks | Medium | Bad silhouettes | Strip text and low-opacity elements, gates G2 to G4, morphology |
| Long runs: up to 300 s per draw, 2 in flight | Medium | Slow feedback | Stop at the first passing candidate, cache, parallel views |
| Key expires mid-run (48 h validity) | Medium | Run interrupted | 401 pauses the run; cache keeps completed draws |
| Espresso is a hackathon service and may change or close | Medium | Main path unavailable | Client isolated behind `draw`; all outputs cached; fallback path needs no Espresso geometry |
| No absolute scale in drawings | Certain | Wrong size | Size from the user or the orchestrator's estimate, stated in the spec and report |
| Thin features (spokes, antennas) lost at grid resolution | Medium | Missing parts | Resolution rule; features under 2 voxels flagged; analytic path where possible |
| Orchestrator judging its own output | Medium | Optimistic scores | Fixed checklist, objective gates beside it, a separate critic instance that never sees the plan, human review of the benchmark |

## Open questions

The first question changes the output design; phase 0 answers the ones marked (P0).

- [ ] What is the output for: 3D printing, physical stacking of cut sheets (laser cutting), visualisation, or CAD? For cut sheets, layer height must equal sheet thickness and each layer needs registration holes for alignment.
- [ ] What size range and accuracy are expected for typical objects?
- [ ] Does Espresso have a quota beyond the rate limit, and do its terms allow phase 0's volume of about 480 calls and reuse of its drawings?
- [ ] Does Espresso honour orthographic and top-view wording? (P0)
- [ ] What is the real "at once" concurrency limit, and the typical drawing latency? (P0)
- [ ] Does the orchestrator run through the Claude API in a backend, or inside Claude Code on a workstation?
- [ ] Should the user approve the spec before any drawing starts? Proposed default: off, with the spec shown in the report.

## Review: completeness and logic checks

The plan was checked section by section against the API docs and against itself. Eight defects were found and fixed in place; the remaining checks passed.

**Defects found and fixed.**

| # | Defect | Fix |
| --- | --- | --- |
| 1 | Side and top view axes had the wrong sign (image right and image up given as -Y) | Corrected to +Y using a right-handed camera convention |
| 2 | Mirror symmetrisation assumed the left-right plane, which breaks for a mug whose handle points sideways | Added `mirror_axis` to the spec; symmetrisation uses the masks that contain that axis |
| 3 | Control loop drew 3 candidates and ranked them, while the risk table said to stop at the first pass | Loop now draws in pairs and stops at the first candidate that passes all gates |
| 4 | Critique ran in the orchestrator, while the risk table promised a separate critic | Stage 9 and the loop now use a separate critic instance that never sees the plan |
| 5 | Normalisation relied on a front view that prismatic objects do not have | Prismatic: the top view fixes W:D, H comes from the spec |
| 6 | Hollow cavity used a distance transform, which does not exist for analytic revolve and extrude solids | Analytic solids use an inward offset of the profile or footprint |
| 7 | Cross-view gate G7 was listed for all classes, but single-view classes have nothing to compare | G7 applies to mirror and free objects only |
| 8 | Fallback path claimed full reuse of phases 1 and 2, but its loft input needs a builder those phases do not have | Fallback adds a loft builder; only stages after the volume are reused |

One further gap was closed: the call log now excludes the API key.

**Checks that passed.**

- Every Espresso call stays within the API: text only, one picture, no image input, no streaming, `labels: false` for geometry views, under 8,000 characters.
- Every stage's input is produced by an earlier stage or the spec; no stage needs data that does not exist.
- Every error code in the API docs (400, 401, 404, 413, 415, 422, 429, 502, 504) has a defined reaction, or cannot occur with a fixed, valid request body.
- Budget arithmetic holds: 3 views x 3 candidates x 3 rounds = 27, plus 9 critique redraws = 36. Phase 0: 40 view tasks x 4 wordings x 3 repeats = 480.
- Units are millimetres throughout, and the slice SVG frame matches the top view frame.
- Slices are cut from the final mesh, so the SVG layers and the STL cannot disagree.
- Every symmetry class has a defined view set, volume method, test set and exit criterion, plus a fallback.
- Every high risk has a mitigation inside the plan, and every assumption that only real Espresso output can confirm is assigned to phase 0.

**Known limits that remain by design.** Concavities invisible from outside come only from the spec. Absolute size comes from the user or an estimate. Gate thresholds are starting values until phase 0 calibrates them.
