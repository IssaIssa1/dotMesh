# F13 in dotMesh: its role, what removing it costs, and the "F13 draws the slices" idea

Nov 28, 2026. Based on the code as it stands (uncommitted work included), the F13 Espresso API
guide, `SVG Slices to 3D Build Plan.md`, and the 13 runs in `runs/`.

## Summary

- **F13 is the only source of the shape.** Gemini decides what the object is and roughly how big
  it is. F13's drawing decides what it looks like: the outline, the proportions and the handle.
  Code does everything after that. Remove F13 and nothing else in the pipeline can produce a shape.
- **F13 never draws slices.** It draws 1 to 3 outside views (front, side, top) per object. The
  layer SVGs are cut from the finished solid by `geometry/slicing.py`.
- **Only F13's silhouette is used.** Each SVG is rasterised into a black-and-white mask, and the
  outline is traced back from pixels. The vectors, colours and strokes are thrown away; only the
  part names survive. Technically any image model could take F13's place, but then the project is
  no longer built on F13, which is the point of the track (`f13track.md`).
- **"F13 draws slices, code interpolates" does not work as the main path.** Every drawing is
  stateless, has no scale and no common position or rotation. The model draws things as they look,
  not as they are cut: the build plan's probe asked for a horizontal cross-section and got a whole
  vase seen from the side. And slices alone cannot give the width at each height, which is most of
  the shape. A silhouette is needed anyway.
- **It does work as an add-on** for objects whose cross-section changes shape with height (a
  square-to-round bottle, a twisted vase, a Y-shaped tower). The silhouette gives the size, a few F13
  plan views give the section shapes (read as vectors), and code interpolates between them. This is
  the recommended next step, after a probe of about 20 calls.

---

## 1. What F13 does today

### Who decides what

| Decision | Made by | Where |
| --- | --- | --- |
| What the object is; symmetry class; rough size; wall; layer height | Gemini (planner) | `llm/prompts.py`, plan step in `pipeline.run` |
| **The outline**: radius at each height, footprint, handle, W:H and D:H proportions | **F13** | `pipeline._try_view` → `vision/silhouette.extract` |
| Whether a drawing is usable (gates G1 to G6) and shows the right thing (G5 visual check) | Code, plus Gemini looking at the render | `pipeline._evaluate_inner` |
| Solid, mesh, slices | Code | `geometry/profile.py`, `solids.py`, `hull.py`, `export.py`, `slicing.py` |

Every dimension except height comes from the drawing, not from the planner. For round objects,
`W = drawn aspect × H` overrides the planner's estimate. For flat-sided objects, W:D comes from the
drawn footprint. For mirror objects, W comes from the front view and D from the side view. Only H
comes from the spec or the user.

### F13 calls per object

| Class | Views F13 draws | How the solid is made | Calls seen in `runs/` |
| --- | --- | --- | --- |
| Round (vase, pawn, bottle) | front | radius profile revolved | 2 to 4 |
| Flat-sided (gear, cutter) | top | footprint extruded | 4 |
| Mirror (mug) | front, side, top | three silhouettes intersected (visual hull) | 8 |

Each view is drawn with up to 3 wordings, two at a time, and the first drawing that passes every
gate is kept. One extra isometric picture per run is shown in the viewer and never used for
geometry.

### What of an F13 SVG is actually used

| Part of the SVG | Used? |
| --- | --- |
| Filled area of the parts | **Yes.** Recoloured black, rendered at 2048 px, turned into a mask |
| Part names (each group carries a comment such as `<!--vase-->`) | **Yes.** Rims, openings and shadows are dropped by name; a dropped rim squares off the top of the profile |
| Path geometry (the vectors themselves) | **No.** Rasterised; the outline is re-traced from pixels (`profile.mask_contours_mm`) |
| Colours, strokes, shading | No |
| `labels: true` (part names beside the drawing), `photo: true` (an aligned PNG) | Never requested |

So F13 is used as a **silhouette generator**. Its main feature, native vector output, does not
reach the slices.

---

## 2. If you remove F13

### Which code stops working

| Code | Without F13 |
| --- | --- |
| `espresso/client.py`, `espresso/prompts.py` | Deleted |
| `vision/silhouette.py` | No input. It is written for F13's SVG structure: parts grouped and named by a comment, and hairline seams between parts |
| `pipeline._try_view`, `_evaluate*`, gates G1 to G6, the reference picture | No input |
| Viewer: "Espresso drew" panel, dev mode "F13 calls" panel | Empty |
| `geometry/profile.py`, `solids.py`, `hull.py`, `slicing.py`, `export.py`, the viewer's layer stack | **Unchanged.** They take a mask, a radius profile or a footprint and don't care where it came from |

The back half (geometry → mesh → slices → viewer) survives as it is. The front half (words →
outline) disappears, and something has to replace it.

### What you lose

1. **The open vocabulary.** Anything you can name comes back as a believable outline in about 12 s:
   a sand clock, a wine glass, a chess pawn, a ribbed bottle. This is the hard part of text to
   shape, and nothing else in the repo can do it.
2. **The reason the project exists for the hackathon.** `f13track.md`: "Build the most fun
   experience on top of F13's unreleased model … Make sure the experience benefits from embedding
   the graphics." Without F13 this becomes a general text-to-3D project.
3. **Part names**, which make cleaning the silhouette reliable. Rims, shadows and openings are
   dropped by name. Colour thresholding was tried and failed on the white mug (`#e7e7e7` on white),
   as noted in `vision/silhouette.py`.
4. **The visible story** in the viewer: the drawing becomes the object.

### What you don't lose, because F13 doesn't provide it today

1. **Vector precision.** It is already lost when the drawing is rasterised.
2. **Exact counts and dimensions.** "A gear with exactly twelve teeth" failed Gemini's visual check
   in 3 of 3 wordings: F13 drew more teeth. Sizes come from the spec anyway.
3. **Views that agree with each other.** For the mug's side view, the prompt said "with the handle
   pointing straight toward the viewer". F13 drew the same front-on mug with the handle to the side
   in 3 of 3 wordings: drawn aspect 1.20 against 0.84 expected, mirror IoU 0.77. F13 has a preferred
   pose for each object, and words alone rarely move it.

### What could replace it

| Replacement | How it plugs in | Gains | Losses |
| --- | --- | --- | --- |
| Gemini writes the geometry as numbers (the build plan's own fallback: radius points, footprint polygon, key sections) | Straight into `solids.revolve` / `solids.extrude`; sections need a loft builder | Exact counts and sizes; no drawing gates; fast | Crude for organic or detailed shapes; no picture; not an F13 project |
| Another image model (raster) | At the mask level; silhouette extraction falls back to colour segmentation | About the same results | No part names; same view-consistency problems; not F13 |
| A text-to-3D model | Replaces steps 3 to 6 entirely; its mesh is sliced | Real 3D, no views to reconcile | Most of the pipeline becomes unnecessary; such meshes are often not watertight; not F13 |
| Hand-written parametric templates (vase, gear, …) | Code | Exact | Only covers what you have coded |

**Bottom line:** removing F13 keeps the geometry and slicing code but loses the step that turns words
into a shape. Every replacement either gives cruder shapes (Gemini numbers) or makes the project
about a different model.

---

## 3. The original idea: F13 draws the slices, code interpolates the whole shape

### The idea

F13 draws horizontal cross-sections at K heights (key slices). Code aligns them, fills in the layers
between them by interpolation, and stacks the layers into the solid. F13's output would then be the
slices themselves, as vectors, instead of a silhouette that is later rasterised.

### Why the code went the other way

The build plan decided this before any code was written: *"Espresso never draws slices directly,
because it cannot see earlier outputs and cannot reproduce a drawing."* Its probe found that *"a
request for a horizontal cross-section returned a whole side-view vase."* The API guide gives the
same picture: "cross-section" works in diagram mode as a textbook cut-away (the volcano, the layers
of the Earth). That is a vertical illustration, not a plan section at a given height.

### Each problem in turn

| # | Problem | Why it matters for slices | Evidence |
| --- | --- | --- | --- |
| 1 | F13 draws things as they look, not as they are cut | A plan section at 40 % of the height is not something the model has learned to draw; you get the object or a cut-away diagram | Build plan probe; API guide examples |
| 2 | No scale in a drawing | Each drawing is centred and fills the frame, so the neck section and the belly section come back the same size. Width at each height, the most important information about a vase, is lost | Build plan: "no absolute scale in drawings: certain"; framing gate G4 |
| 3 | No common position or rotation | Centre, rotation and orientation change from call to call. A handle would land at a different angle in every slice | Mug side view: pose ignored in 3 of 3 wordings |
| 4 | No idea of height | You can't ask for the section at 37 %; you can only name parts ("the neck"). Key slices land where names exist, not where the shape changes | No height parameter exists; the request is words only |
| 5 | The number of pieces and holes changes between keys | Wine glass: disc foot → small stem disc → ring bowl. Mug: ring plus a separate handle piece at mid-height, ring only at top and bottom. Interpolating between sections with different numbers of pieces is the hard "branching problem" from rebuilding shapes out of serial sections | Geometry of the objects in `runs/` |
| 6 | Repeated requests come back identical | Identical words return a byte-identical SVG, so every key and every retry needs new wording | Probe note in `espresso/prompts.py` |
| 7 | Cost and time | Fresh calls take a median of 12 s (p90 31 s, max 150 s), with 2 in flight. Drawing all 100 layers is about 100 calls and 10+ minutes, with no consistency between them. Six keys × 2 candidates is about 12 calls, 1 to 3 minutes | `runs/*/calls.jsonl` (37 calls) |

**The main point:** a vase's shape is how its width changes with height. One front silhouette gives
that exactly, at every layer, in one call. A horizontal slice of a vase is just a circle. For round
objects, drawing slices costs more and loses information.

### Where slices from F13 do add information

The current methods can only make three kinds of section:
- a circle (revolve),
- one constant footprint (extrude),
- the boxy intersection of three views (visual hull).

None of them can make **a section whose shape changes with height**:

- a twisted or star-shaped vase,
- a bottle with a square base and a round neck,
- a tiered cake whose tiers differ,
- a tower whose plan changes. The Burj Khalifa has a Y-shaped plan that steps in as it rises. Its
  run failed because mirror objects weren't supported yet, and three views would only give a boxy
  tower, not a Y.

For flat-sided objects the slice idea is already in place: one F13 top view is every slice.

### A hybrid that works: silhouette for size, F13 sections for shape, code interpolates

1. **Size: F13 front (and side) view**, as today. From the mask, get the width w(z) and depth d(z)
   at every layer. This fixes scale, position and the height of every feature.
2. **Shape: 2 to 4 F13 plan views of named sections**, for example "plan view of the base of
   {object}" and "plan view of the top of {object}". Take the contours **straight from the SVG
   paths** without rasterising, still dropping non-solid parts by name. This is where F13's vectors
   reach the output.
3. **Normalise each key section**: centre it on its centroid, rotate it to match the top view, and
   scale it to w(z_k) × d(z_k) from step 1.
4. **Interpolate each layer between two keys in 2D**: blend the two sections' signed distance fields
   (`sdf(z) = (1 − t)·sdf_a + t·sdf_b`), take the zero contour, and scale it to w(z) × d(z). Blending
   distance fields lets a disc turn into a ring smoothly, which point-to-point morphing cannot do.
5. **The interpolated layers are the slices.** Build the solid by lofting through them (or by
   extruding and stacking them, which is exact for laser-cut sheets). Then intersect it with the
   silhouette prisms (`hull.prism`) so it never goes outside what F13 drew.
6. Mesh, manifest and viewer as today.

**New code needed:**
- a new symmetry class (for example `lofted`) in `spec.py`, plus planner rules for when to choose it;
- plan-section prompt templates in `espresso/prompts.py`;
- a reader that turns SVG paths into contours, with no rasterising;
- an interpolation and loft builder in `geometry/`. The build plan's fallback path already called
  for a loft builder.

Slicing, export and the viewer stay as they are.

**Limits:**
- The key sections must show the same object in the same pose. Step 3 fixes position and size, but
  not a different design.
- Hollowness still comes from the spec.
- Organic shapes (animals, sculptures) don't benefit.

### Probe before building

The probe is about 20 calls and a few minutes:

- **Objects** (sections that change shape): a bottle with a square base and a round neck, a twisted
  star-shaped vase, the Burj Khalifa.
- **Keys:** base, middle, top.
- **Two wordings each:**
  - `plan view of the {key} of {object}, seen from directly above, flat, single shape, plain white background, no shadow, no text`
  - `horizontal cross-section of {object} at its {key}, plan view, single shape, plain white background`
- **Measure:**
  - Is it a plan view (not a side view or a cut-away diagram)?
  - Do the sections differ between keys the way they should?
  - Do centre and rotation match the object's top view?
  - Are the paths clean filled shapes, named by part?
- **Go** if at least 2 of the 3 objects give usable, distinct key sections within 2 wordings each.
  **Otherwise**, Gemini supplies the section shapes as numbers (the build plan's fallback), and F13
  keeps the silhouette role.

---

## 4. Options side by side

| Option | Shape quality | How F13 is used | Effort | Risk |
| --- | --- | --- | --- | --- |
| Keep as is | Good for round and flat-sided objects; fair for mirror objects | Silhouettes only, vectors discarded | None | Low |
| Remove F13 | Depends on the replacement; Gemini numbers are crude | Not at all | Replace the whole front half | Loses the track fit |
| F13 draws every slice | Poor: no scale, no common position or rotation, the wrong kind of picture | Every slice | Large | High: the plan's probe already failed |
| **Hybrid: silhouette + F13 key sections + interpolation** | Adds a class of shapes nothing else here can make | Silhouettes plus vector sections | Medium: loft builder, prompts, SVG path reader | Medium: depends on the probe |

## 5. Recommendation

Keep F13. It is the only part of the pipeline that turns words into a shape, and the rest of the
code doesn't depend on it. Do not have it draw every slice. Use it where its vectors pay off:

1. **Cheapest step:** for flat-sided objects, take the footprint straight from the F13 top view's
   SVG paths instead of the traced mask. The slices then carry F13's own curves.
2. Run the probe in section 3.
3. If the probe passes, add the hybrid lofted class: silhouette for size, F13 key sections for
   shape, signed-distance interpolation for the layers in between.

---

## Appendix: evidence from `runs/`

13 runs. 3 failed before any F13 call: 1 used a Gemini model name that no longer exists (404), and
2 were mirror objects from before mirror support. The other 10 made **37 fresh F13 calls**, with 1
cancelled by the pipeline and **0 errors**. Latency was a median of 12.0 s, p90 30.7 s and maximum
150.2 s.

| Run | Class | View: drawings judged → result | What failed |
| --- | --- | --- | --- |
| ceramic vase | round | front: 1 → accepted | — |
| gear, 12 teeth (1st) | flat-sided | top: 3 → best effort | G3: 3 pieces (seams between parts, since fixed by seam closing) |
| gear, 12 teeth (2nd) | flat-sided | top: 3 → best effort | G5 visual: wrong number of teeth, all 3 wordings |
| chess pawn | round | front: 1 → accepted (wording 2) | — |
| wine glass (×2) | round | front: 1 → accepted | — |
| table lamp shade | round | front: 3 → best effort | G6: drawn aspect 1.6 against the planner's 1.2 (the planner's estimate; the drawing sets W anyway) |
| sand clock | round | front: 2 → accepted (wording 2) | Wording 1: one base missing, slight perspective |
| plastic bottle | round | front: 1 → accepted | — |
| coffee mug with handle | mirror | front 1 ✓, side 3 ✗, top 1 ✓ | Side: handle drawn to the side instead of toward the viewer, all 3 wordings |

Of the 12 views drawn, 8 passed every gate and 4 were used as best effort. Round objects work best:
6 of 7 runs were accepted within two wordings. The failures are the ones the section 3 table
predicts for slices: counts (gear teeth) and pose or orientation (mug side view).
