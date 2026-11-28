# dotMesh

Describe an object in words. F13 Espresso draws it, geometry code turns the drawing into a
watertight solid, and the solid is cut into one SVG per layer, ready to 3D print (STL) or to
laser-cut and stack.

## Run it

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # then paste ESPRESSO_API_KEY and GEMINI_API_KEY
.venv/bin/uvicorn dotmesh.server:app --port 8000   # open http://localhost:8000
```

Command line, without the web app:

```sh
.venv/bin/python -m dotmesh "a ceramic vase with a narrow neck" --height 250 --layer 2.5
```

Each run writes `runs/<id>/`: `spec.json`, the drawings in `views/`, `masks/`, `mesh.stl`,
`mesh.glb`, `slices/` (one SVG per layer plus `manifest.json`), `report.md` and `calls.jsonl`.

Tests: `.venv/bin/python -m pytest -q tests`

## How it works

1. **Plan**: Gemini writes a shape spec: object phrase, symmetry class, size, wall, layer height.
2. **Draw**: Espresso draws the views the symmetry class needs, from fixed templates. Two
   wordings are drawn at a time; the first that passes every gate is used.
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
   front by the body. Hollow objects get an inward offset with open ends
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
