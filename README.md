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

Each run writes `runs/<id>/`: `spec.json`, the drawings in `views/`, `masks/`, `mesh.stl`,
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
   extruded from their footprint (manifold3d, always watertight). Mirror and free objects
   are the visual hull of front, side and top: each silhouette is extruded along its line of sight
   and the three prisms are intersected exactly, so no voxels and no marching cubes. Before
   that, for mirror objects, the views the mirror plane crosses are symmetrised (signed
   distance averaged with its reflection); drawn base arcs are squared off, and a view drawn
   facing the wrong way (handle on the left) is mirrored back, on both horizontal axes for a
   free object. Espresso cannot draw an appendage end-on, so for
   an object with one (a mug's handle) the side view is not drawn: it is the front view's
   body (the front intersected with its own reflection), and the top view is placed on the
   front by the body. Nor can it draw a long object end-on: a mouse's or a car's front
   comes back as its side profile or its top, which would make it as wide as it is long.
   When no front drawing passes, the ones the visual check never saw are shown to it, and
   if none shows the front, the front is left out: W comes from the top view's proportions,
   and a mirror object is rounded across (a superellipse dome), since the side and top alone
   leave square edges. Hollow objects get an inward offset with open ends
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
