# Parts from the labelled drawing

Build the solid from F13's labelled drawing of the user's photo instead of from three
silhouettes. F13 is the input, the target of the fit and the final check.

## Why

A visual hull cannot show cavities: a tote's compartments, partitions and handle hole are
filled solid. F13 draws the photo well, and its SVG is already a labelled face
segmentation: the tote drawing has 17 components, one face each, named by a comment
(`handle`, `exterior wall`, `inner wall` x5, `compartment floor` x6, `partition` x3,
`handle cutout`). Today that drawing is only shown in the viewer.

## Flow

```
photo --> F13 (labels) --> faces + labels --> camera --> part program --> fit to F13's faces
                                                                              |
         F13's drawing of the rendered model <------ render <-----------------+
                    |
         same labels and faces? -- yes --> mesh
                                    no --> fit again once, or fall back to the hull
```

Calls: one F13 drawing to start, one to check, one per extra photo. Gemini only for labels
the keyword table does not know.

## Steps

1. **Faces** (`dotmesh/vision/faces.py`). One `Face(id, label, mask, polygon, fill)` per
   SVG component. Labels from the component comment. Keeps every object part: do not
   reuse silhouette.NOT_OBJECT, which drops anything named "floor".
2. **Camera** (`dotmesh/geometry/camera.py`). Fitted together with a tapered box to two
   outlines F13 gives directly: the convex outline of all tray faces and the exterior wall
   face. (Vanishing points were the first idea, but a tote seen square-on has nearly
   parallel front and back rims, so the length direction's vanishing point is unusable.)
   Tote: outline IoU 0.98, front face 0.998. Known ambiguity: taper vs perspective
   strength; the tote fit picked perspective (inset ~0). `lift()` maps image points onto
   a plane, which gives plate outlines straight from F13's polygons.
3. **Part program and builder** (`dotmesh/geometry/parts.py`). Pydantic schema:
   `tray` (tapered open box: L, W, H, inset, wall, floor, corner radius), `plate` (plane,
   offset, 2D outline, thickness, clipped to the tray's inside), `hole` (cut from a plate),
   mirror. Built with manifold3d. Each part lists the F13 labels it explains.
4. **Per-label render** (`dotmesh/geometry/render.py`). Numpy z-buffer: each pixel gets
   the label of the nearest part (manifold keeps the part id on every triangle).

   **Checkpoint:** a hand-written tote program, rendered with the step 2 camera, must line
   up with the drawing before anything else is built.

5. **Program from F13's labels.** Keyword table: wall / floor / base / rim -> tray;
   partition / divider / handle / panel / shelf -> plate; cutout / hole / slot / opening ->
   hole. Count and place parts from F13's faces of each label and the camera. Gemini only
   for unknown labels.
6. **Fit** (`dotmesh/geometry/fit.py`). Minimise, per label, 1 - IoU of the rendered
   visible mask and the union of that label's F13 faces; the handle must not cover the
   cutout. Tray first (with a 2D scale and offset), then each plate. Powell on 5-15 numbers
   per stage. Gate `G14_parts_fit`. Saves `masks/parts_fit.png`.
7. **F13 round trip.** Render the model in the photo's view, send it to F13 as the reference
   image with labels. Pass when the same labels come back and each label's faces overlap
   the original drawing's. Replaces the Gemini judge on this route.
8. **Pipeline.** Photo input, mirror or free symmetry: draw the labelled reference first
   (required), build from parts, skip the three views when the gates pass, otherwise fall
   back to the views and `hull.build`. `"parts"` branch in `_volume()`; `--route
   parts|views` on the command line. Extra photos (`images`) give the hidden side.
   The viewer shows F13's drawing and F13's drawing of the model side by side. No colour
   coding of the mesh.
9. **Verify** with real runs: the tote (pass), a crate or shelf (pass), the mouse (falls
   back). Compare hull, Gemini sections and parts. Two tests: camera from a synthetic box;
   build -> render -> fit recovers a known tray.

## Status

Steps 1-6 run offline on the tote's saved drawing (`dotmesh/geometry/fit.py`: `propose`,
`realize`, `fit`). Automatic program, then fit: mean label IoU 0.75 -> 0.82 in about 27 s
(about 530 renders at half resolution); handle 0.86, cutout 0.92, exterior wall 0.97,
inner wall 0.79, floor 0.75, partition 0.64; model edges 1.5 px from F13's.

Learned on the way:
- F13's faces are not always single planar faces (one "inner wall" face also covered a
  low divider plate), so the fit compares label unions plus edges, not faces one to one.
- The divider's shoulders were already inside F13's "handle" face; the separate shoulder
  parameter fits to about 0.
- Front-to-back plates stop at a divider, on the side their face is on. With a mirror
  axis, a face whose mirrored twin already stands within 0.03 L is skipped.
- Only faces F13 labels as plates become plates: thin fins that F13 folded into an
  "inner wall" face are missed.

Step 7 (`dotmesh/roundtrip.py`): the model is rendered from the first drawing's camera as
a plain grey product shot and sent back to F13 with the same words and labels. Three
calls on the tote, about 9 s each:

| F13's drawing of | object IoU | edge distance | lost holes | result |
|---|---|---|---|---|
| fitted model, run 1 | 0.85 | 5.0 px | none | pass |
| fitted model, run 2 | 0.83 | 5.9 px | none | pass |
| a filled block (deliberately wrong) | 0.83 | 15.1 px | handle cutout | fail |

- F13 renames and regroups faces on every call ("partition" came back as "divider", then
  "compartment wall"), so the check is geometric: face-boundary distance and holes. Labels
  are matched by overlap for the report only.
- Object IoU does not separate good from bad (bounding-box alignment makes any tote-sized
  shape score about 0.83); edges and holes do. Thresholds: edges <= 8 px, no lost hole,
  object IoU >= 0.80.
- A hole may come back as its own face (what is seen through it) or as a gap in the face
  around it; both count as kept.

Step 8 (`dotmesh/parts_route.py`, `pipeline.py` `route=`, `--route auto|parts|views`,
viewer card for F13's drawing of the model). Full runs on the tote photo, default route:

| run | result | time | Espresso calls |
|---|---|---|---|
| views route (before) | failed: Gemini rejected all six view drawings | 8 min | 6 |
| parts route, final | ok: tray, divider with handle hole, 5 fins; 325 x 183 x 181 mm, watertight | 115 s | 2 |

What the real runs changed:
- F13 renames the same parts on every call (front: "exterior wall", "body", "outer wall";
  hole: "handle cutout", "handle", "handle recess"; fins: "partition", "divider", "inner
  wall"). So nothing depends on names any more except the first sort:
  - tray roles (outside, inner walls, floor) by where each label lies on the bare tray;
  - holes: a face inside another face's hole;
  - fins: a "wall" face that is narrow, small and away from the outline.
- G14 uses the area-weighted label IoU: a fin a few pixels wide loses most of its IoU to a
  one-pixel shift (three drawings: 0.86, 0.82, 0.80; plain mean 0.68-0.79).
- Round trip: the second drawing is aligned to the first on face edges (scale per axis +
  shift), not bounding boxes; F13 frames each drawing its own way.
- Round trip without words: with the description, F13 drew a handle with a hole onto a
  plain block. Without: "box", "lid", and the check fails it (10.4 px, hole lost) while
  the fitted model passes (3.3 px). Threshold 7 px.

Step 9, default route:

| photo | planner | result |
|---|---|---|
| wooden organizer tray (photo made by F13, `photo: true`) | prismatic | parts: tray + 2 dividers, 320 x 221 x 63 mm, ok in 61 s |
| black wireless mouse | mirror | parts rejected at G14 (labels 0.66 < 0.70), built from the views: best_effort in 77 s |

- `auto` now also tries parts for prismatic objects: the planner called the organizer
  prismatic, so it skipped the parts route and the views failed.
- Open: the mouse fell back by a small margin (0.66 against 0.70; "body" and "shell" count
  as tray words). On the organizer, the end walls' inner faces were taken for fins (thin
  extra plates beside the walls) and the dividers stop short of full depth.
- Found, not fixed: two runs started in the same second get the same run folder
  (`new_run_dir` is time + description), so parallel runs overwrite each other.
- Tests: `tests/test_parts.py` (camera + tray from a synthetic labelled drawing; a
  partition found where it stands). Written, not run.
- Viewer: the server serves the new card, `views/roundtrip.svg` and the result fields; not
  looked at in a browser.

## Risks

- F13 drawings are not exact projections; the 2D alignment in the fit absorbs some error.
- Faces hidden behind the handle come from symmetry and part types.
- The G14 threshold is a guess until real runs.

Out of scope: organic objects (they keep the hull), depth models.
