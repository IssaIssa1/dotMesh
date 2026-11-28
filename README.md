# dotMesh

Describe an object in words, or photograph your own. F13 Espresso draws it, geometry code
turns the drawing into a watertight solid, and the solid is cut into one SVG per layer, ready
to 3D print (STL) or to laser-cut and stack.

## Run it

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # then paste ESPRESSO_API_KEY and GEMINI_API_KEY
.venv/bin/uvicorn dotmesh.server:app --port 8000   # open http://localhost:8000
```

Command line, without the web app:

```sh
.venv/bin/python -m dotmesh "a ceramic vase with a narrow neck" --height 250 --layer 2.5
.venv/bin/python -m dotmesh --image my_vase.jpg --height 180        # from a photo; words optional
```

In the web app, drop, paste or pick a photo under the description.

Each run writes `runs/<id>/`: `plan.json` (the plan as made), `spec.json`, the drawings in `views/`, `masks/`, `mesh.stl`,
`mesh.glb`, `slices/` (one SVG per layer plus `manifest.json`), `report.md` and `calls.jsonl`,
plus `reference_image.jpg` when a photo was given.

## From a photo

Espresso takes one reference image per request (PNG, JPEG or WebP, up to 5 MB, as a base64
data URL) and returns a drawing of that picture. Any picture Pillow reads is accepted,
including an iPhone's HEIC (through pillow-heif): it is rotated upright from its EXIF tag,
put on white if transparent, scaled to 1600 px and sent as a JPEG. The web app shrinks the
photo in the browser; a picture the browser cannot open (HEIC outside Safari) goes to
`/api/photo`, which returns that JPEG. A photo is used three ways:

- **Plan**: Gemini sees the photo, so the object phrase, symmetry and proportions describe
  your object rather than a typical one. It also says which view, if any, the photo shows
  straight on (`reference_view`).
- **Trace**: that one view is drawn from the photo first and goes through the same gates as
  any drawing. With a picture attached, Espresso draws from the picture's own viewpoint
  and ignores view words (probe, 2026-11-28: "front", "side" and "top" with a three-quarter
  photo all came back as the same three-quarter drawing). So a photo can stand in for one
  view only, and only when it is taken level and straight on. Other views, and a photo that
  fails a gate, are drawn from words.
- **Show**: the viewer's picture is Espresso's labelled drawing of your photo.

Round things photograph best: a level, side-on photo of a vase or bottle is its whole shape.
Use one object on a plain background.

## Gemini route (comparison)

F13's views do not always agree with each other (a long object's front comes back as its
side; the top grows a cable the photo does not have), and the visual hull takes them at
their word. The Gemini route builds the same object a second way, to compare against:

- **Input**: tick the pictures Gemini may see: your photo, F13's accepted front, side and
  top drawings, F13's labelled drawing of the photo. Nothing ticked means words only.
  Every variant starts from the planner's spec (`plan.json`, saved before the drawings set
  W and D), so a variant without F13 pictures gets nothing from F13.
- **Output**: Gemini returns 8 to 40 horizontal cross-sections (superellipses, or polygons
  for outlines like gear teeth). Matching superellipses of neighbouring sections are lofted
  as the convex hull of their two outlines, anything else is extruded straight up, and the
  pieces are unioned (`geometry/sections.py`): always watertight, scaled to the planned H.
- **Compare**: each variant lands in `runs/<id>/variants/<variant>/` with its own mesh,
  slices, `sections.json`, Gemini's raw reply and `variant.json` (size, volume, time, and
  volume IoU with the F13 solid, best of four turns since which end is the front is a guess).
  The viewer's "Compare routes" table lists them; click a row to see its layers, or press
  Compare for all solids side by side.

In the web app, "Also run on Generate" adds a variant to every new run, and "Run on this
object" adds one to the open run with the ticked pictures: same F13 drawings, different
inputs, so the effect of each picture shows. From the command line:

```sh
.venv/bin/python -m dotmesh --image mouse.jpg --gemini photo,front,side,top
.venv/bin/python -m dotmesh --reslice runs/<id> --gemini photo          # one more variant
```

The model is `GEMINI_SLICER_MODEL` (default: the planner's). A variant takes 2 to 3 minutes
with `gemini-3.1-pro-preview` and never holds up or changes the F13 result.

Tests: `.venv/bin/python -m pytest -q tests`

## How it works

1. **Plan**: Gemini writes a shape spec: object phrase, symmetry class, size, wall, layer height
   (and, with a photo, the view it shows).
2. **Draw**: Espresso draws the views the symmetry class needs, from fixed templates. Two
   wordings are drawn at a time; the first that passes every gate is used. A photo's view
   is traced from the photo first.
3. **Silhouette**: every part of the SVG is recoloured black and rendered; parts such as rim
   ellipses and shadows are dropped by name; hairline seams between parts are closed.
4. **Gates**: render, clean background, one object, framing, proportions, mirror symmetry,
   then a Gemini visual check of the view. Mirror objects also get cross-view gates: the top
   view's proportions against front and side (G7), and how much of each drawing survives the
   other two in the hull (G9).
5. **Solid**: round objects are revolved from their radius profile; flat-sided objects are
   extruded from their footprint (manifold3d, always watertight). Mirror objects are the
   visual hull of front, side and top: each silhouette is extruded along its line of sight
   and the three prisms are intersected exactly, so no voxels and no marching cubes. Before
   that, the views the mirror plane crosses are symmetrised (signed distance averaged with
   its reflection), drawn base arcs are squared off, and a view drawn facing the wrong way
   (handle on the left) is mirrored back. Espresso cannot draw an appendage end-on, so for
   an object with one (a mug's handle) the side view is not drawn: it is the front view's
   body (the front intersected with its own reflection), and the top view is placed on the
   front by the body. Hollow objects get an inward offset with open ends
   as specified; for mirror objects, cavity parts narrower than two walls are left solid,
   so a handle stays solid.

   Objects on legs around a vertical axis (a three-legged stool, a round table) are
   **radial**, built from the front view alone. A visual hull cannot make them: front and
   side show the legs in different places, and the prisms cross into a leg at every
   pairing (a three-legged stool came out with six). The symmetrised front view is read
   row by row: a run across the axis is body, scaled from the top's outline (round, or a
   rounded polygon with a leg under each corner); the outermost run off the axis gives
   every leg's distance from the axis and its radius at that height. Legs stand at
   90° + 360° k / n from +X, so an odd count has one at the back. Each body stretch and
   each leg is lofted through its sections. Espresso draws stools from a little above even
   when asked for eye level, so a top that closes to a point over a full-width shoulder is
   cut flat at the shoulder, and rounded leg tips are squared into flat feet.
6. **Slices**: cut from the final solid, so slices and mesh always agree. 1 SVG unit = 1 mm.

## Status

| Object class | Views | State |
| --- | --- | --- |
| Axisymmetric (vase, pawn, bottle) | front | working |
| Prismatic (gear, cookie cutter, coaster) | top | working |
| Radial (three-legged stool, round table, tripod) | front | working (legs read from the front view) |
| Mirror (mug with handle, chair) | front, side, top; front, top with an appendage | working (visual hull) |
| Free (animal, sculpture) | front, side, top | later |

The full plan is in `SVG Slices to 3D Build Plan.md`.
