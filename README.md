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
.venv/bin/python -m dotmesh "my mouse" --image side=mouse_side.jpg --image front=mouse_front.jpg
```

In the web app, drop, paste or pick up to three photos under the description, and say which
side each shows (or leave it to the planner).

Each run writes `runs/<id>/`: `spec.json` (the plan; the built size is in `result.json`),
the drawings in `views/`, `masks/`, `mesh.stl`, `mesh.glb`, `slices/` (one SVG per layer plus
`manifest.json`), `report.md`, `calls.jsonl` (Espresso) and `llm.jsonl` (Gemini, with times),
plus `reference_image.jpg` (`_2`, `_3`) for each photo.

## From a photo

Espresso takes one reference image per request (PNG, JPEG or WebP, up to 5 MB, as a base64
data URL) and returns a drawing of that picture. Any picture Pillow reads is accepted,
including an iPhone's HEIC (through pillow-heif): it is rotated upright from its EXIF tag,
put on white if transparent, scaled to 1600 px and sent as a JPEG. The web app shrinks the
photo in the browser; a picture the browser cannot open (HEIC outside Safari) goes to
`/api/photo`, which returns that JPEG. A photo is used three ways:

- **Plan**: Gemini sees the photos, so the object phrase, symmetry and proportions describe
  your object rather than a typical one. It also says which view, if any, each photo shows
  straight on (`photo_views`); a side you name in the app or with `side=` wins.
- **Trace**: each view a photo shows is drawn from that photo first, alone, and goes through
  the same gates as any drawing. With a picture attached, Espresso draws from the picture's
  own viewpoint and ignores view words (probe, 2026-11-28: "front", "side" and "top" with a
  three-quarter photo all came back as the same three-quarter drawing). So a photo stands in
  for one view, and only when it is taken level and straight on. Other views, and a photo
  that fails a gate, are drawn from words.
- **Show**: the viewer's picture is Espresso's labelled drawing of your first photo.

Some views Espresso cannot draw from words at all, whatever the wording (2026-11-28: the
mouse from the front came back as its top, the stool level from the side as a three-quarter
view; a corrective phrase written by Gemini and a guide picture from the wanted side fixed
none of them). A straight-on photo of that side is the way to get it, and a run that stops
for a missing view says which photos would let it through.

Round things photograph best: a level, side-on photo of a vase or bottle is its whole shape.
Use one object on a plain background.

Tests: `.venv/bin/python -m pytest -q tests`

## How it works

1. **Plan**: Gemini writes a shape spec: object phrase, symmetry class, size, wall, layer height
   (and, with a photo, the view it shows).
2. **Draw**: Espresso draws the views the symmetry class needs, from fixed templates, one
   drawing per view at a time and at most two wordings (rewording rarely changes what it
   draws). A photo of a view is traced first, alone.
3. **Silhouette**: every part of the SVG is recoloured black and rendered. Parts that are
   not the object (shadow, ground, background) are dropped; parts that show the inside
   (opening, interior, cavity) are dropped only where they stick out of the outline, like a
   rim ellipse, since a hole in a view is a tunnel through the solid; paint on the object
   (label, highlight, "top surface") is kept. Hairline seams between parts are closed.
4. **Gates**: hard ones decide: render, clean background, one object, proportions within
   2.5x of the plan, and a Gemini visual check of the view, which every drawing gets before
   it is used. Soft ones are reported: proportions within 1.3x, mirror symmetry, framing,
   and the 200-part cap (Espresso stops there, so such a drawing may be cut off). A view
   with no usable drawing: one of a mirror or free object's three is stood in for from the
   other two; otherwise the run stops and asks for photos. Cross-view checks for hull
   objects: the views must agree on the size and no two may be the same picture, or the
   suspect is left out (G7 reports the size disagreement, G9 how much of each drawing
   survives the other two).
5. **Solid**: round objects are revolved from their radius profile; flat-sided objects are
   extruded from their footprint (manifold3d, always watertight). Mirror and free objects
   are the visual hull of front, side and top: each silhouette is extruded along its line of sight
   and the three prisms are intersected exactly, so no voxels and no marching cubes. W and D
   are fitted to all three views (each axis is seen twice), so a small disagreement is spread
   over the views rather than stretching one. Before
   that, for mirror objects, the views the mirror plane crosses are symmetrised (signed
   distance averaged with its reflection); drawn base arcs are squared off, and a view drawn
   facing the wrong way (handle on the left) is mirrored back, on both horizontal axes for a
   free object. Espresso cannot draw an appendage end-on, so for
   an object with one (a mug's handle; or two on opposite sides, a watering can's spout and
   handle) the side view is not drawn: it is the front view's body (the front intersected
   with its own reflection, keeping only the body's thick core when two appendages overlap
   each other's reflection), and the top view is placed on the front by the body. Nor can
   it draw a long object end-on: a mouse's or a car's front comes back as its side profile
   or its top, which would make it as wide as it is long. A front with no usable drawing is
   stood in for: W comes from the top view's proportions, and a mirror object is rounded
   across (a superellipse dome), since the side and top alone leave square edges. A missing
   side or top is left uncarved, its size taken from the other two views. Hollow objects get an inward offset with open ends
   as specified; for hull objects, cavity parts narrower than two walls are left solid, so a
   handle stays solid, and a cavity piece that would be sealed inside stays solid when the
   spec has an open end.
6. **Slices**: cut from the final solid, so slices and mesh always agree. 1 SVG unit = 1 mm.

## Status

| Object class | Views | State |
| --- | --- | --- |
| Axisymmetric (vase, pawn, bottle) | front | working |
| Prismatic (gear, cookie cutter, coaster) | top | working |
| Mirror (mug with handle, chair) | front, side, top; front, top with an appendage | working (visual hull) |
| Free (animal, sculpture) | front, side, top | working (visual hull, as drawn; boxy on curvy shapes) |

The full plan is in `SVG Slices to 3D Build Plan.md`.
