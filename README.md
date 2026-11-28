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
   then a Gemini visual check of the view.
5. **Solid**: round objects are revolved from their radius profile; flat-sided objects are
   extruded from their footprint (manifold3d, always watertight). Hollow objects get an inward
   offset with open ends as specified.
6. **Slices**: cut from the final solid, so slices and mesh always agree. 1 SVG unit = 1 mm.

## Status

| Object class | Views | State |
| --- | --- | --- |
| Axisymmetric (vase, pawn, bottle) | front | working |
| Prismatic (gear, cookie cutter, coaster) | top | working |
| Mirror (mug with handle, chair) | front, side, top | next: visual hull |
| Free (animal, sculpture) | front, side, top | later |

The full plan is in `SVG Slices to 3D Build Plan.md`.
