"""Visual hull for mirror objects: frames, known volumes, symmetrising, base arcs, orientation."""
import math

import numpy as np
import pytest
from manifold3d import CrossSection

from dotmesh.geometry import export, hull, slicing
from dotmesh.spec import ShapeSpec
from dotmesh.vision import silhouette
from test_geometry import espresso_svg

PX = 10  # px per mm in the synthetic masks


def grid(x0, x1, v0, v1, s=PX):
    """Pixel-centre coordinates for a mask covering x0..x1 across and v0..v1 up (row 0 = top)."""
    x = x0 + (np.arange(int(round((x1 - x0) * s))) + 0.5) / s
    v = v1 - (np.arange(int(round((v1 - v0) * s))) + 0.5) / s
    return np.meshgrid(x, v)


def mug_masks(handle_right=True, s=PX):
    """Body radius 40, height 100; a C handle out to x = 70 between z = 25 and 85."""
    R, H = 40.0, 100.0
    X, Z = grid(-40, 70, 0, H, s) if handle_right else grid(-70, 40, 0, H, s)
    Xh = X if handle_right else -X
    handle = (Xh > R) & (Xh <= 70) & (Z >= 25) & (Z <= 85) & ~((Xh <= 62) & (Z > 33) & (Z < 77))
    front = (np.abs(X) <= R) | handle
    side = np.ones((int(H * s), int(80 * s)), bool)
    Xt, Yt = grid(-40, 70, -40, 40, s)
    top = (Xt ** 2 + Yt ** 2 <= R * R) | ((Xt >= 36) & (Xt <= 70) & (np.abs(Yt) <= 6))
    return {"front": front, "side": side, "top": top}


def mug_spec(**interior):
    return ShapeSpec(object_phrase="a white ceramic mug", symmetry="mirror", mirror_axis="y",
                     appendage="handle", bbox_mm={"W": 110, "D": 80, "H": 100}, layer_height_mm=1.0,
                     interior=interior or {"type": "solid"})


def printable(m) -> bool:
    """Watertight, one body, as a slicer sees it: vertices merged by position. A manifold
    can be valid by its own topology yet fall apart this way (zero-area slivers)."""
    tm = export.to_trimesh(m)
    return tm.is_watertight and len(tm.split(only_watertight=False)) == 1


def view_of(prompt: str) -> str:
    """Which view an Espresso prompt asks for, whichever wording (see espresso/prompts.py)."""
    p = prompt.lower()
    if "isometric" in p:
        return "reference"
    if "top view" in p or "directly above" in p:
        return "top"
    if "side" in p or "from the right" in p:
        return "side"
    return "front"


def fake_services(monkeypatch, svgs: dict[str, str]):
    """Espresso answers each view with its SVG (any wording); the judge passes everything."""
    from dotmesh import pipeline
    from dotmesh.espresso.client import Drawing
    from dotmesh.llm.gemini import Verdict

    class FakeEspresso:
        async def draw(self, prompt, **kw):
            return Drawing(prompt, svgs[view_of(prompt)], None, True, 0.0, "k", "call")

    class FakeJudge:
        async def judge(self, png, spec, view, **kw):
            return Verdict(passed=True, view_shown=view, reason="ok")

    monkeypatch.setattr(pipeline.EspressoClient, "shared", classmethod(lambda cls, s: FakeEspresso()))
    monkeypatch.setattr(pipeline, "get_llm", lambda s: FakeJudge())
    return pipeline


def contains(m, x, y, z, r=0.3) -> bool:
    return (m.slice(z) ^ CrossSection.square((2 * r, 2 * r)).translate((x - r, y - r))).area() > 0


def test_frames_follow_the_views():
    """Front: image right = +X. Side: image right = +Y. Top: image up = +Y."""
    W, D, H = 60.0, 40.0, 100.0
    X, Z = grid(-30, 30, 0, H)
    front = (Z < 50) | (X > 0)          # upper half only on the right
    Y, Z = grid(-20, 20, 0, H)
    side = (Z < 50) | (Y > 0)           # upper half only on the right (the back)
    X, Y = grid(-30, 30, -20, 20)
    top = ~((X < -15) & (Y > 10))       # notch at the top left: back left corner missing
    secs = {"front": hull.section(front, "front", W, D, H),
            "side": hull.section(side, "side", W, D, H),
            "top": hull.section(top, "top", W, D, H)}
    m = hull.intersect(secs, W, D, H)
    exact = (W * D - 15 * 10) * 50 + 30 * 20 * 50
    assert abs(m.volume() - exact) / exact < 0.01
    x0, y0, x1, y1 = m.slice(75).bounds()
    assert x0 > -0.1 and y0 > -0.1 and abs(x1 - 30) < 0.1 and abs(y1 - 20) < 0.1
    assert not contains(m, -25, 15, 25) and contains(m, 25, 15, 25) and contains(m, -25, -15, 25)
    for v in hull.VIEWS:
        assert hull.reprojection_iou(m, v, secs[v]) > 0.99


def test_mug_hollow_volume_and_topology(tmp_path):
    spec = mug_spec(type="hollow", wall_mm=4, open_top=True)
    hb = hull.build(mug_masks(), spec)
    m = hb.solid.manifold
    assert hb.W == pytest.approx(110, abs=0.2) and hb.D == pytest.approx(80, abs=0.2) and not hb.flipped
    R, H, w = 40.0, 100.0, 4.0
    handle = (30 * 60 - 22 * 44) * 12
    outer = math.pi * R ** 2 * H + handle
    exact = outer - math.pi * (R - w) ** 2 * (H - w)
    # a shell is a small difference of two large volumes: judge the error against the outside
    assert abs(m.volume() - exact) / outer < 0.01
    assert len(m.decompose()) == 1
    assert m.genus() == 1                      # the handle loop, nothing else
    assert all(g["pass"] for g in hb.gates.values()), hb.gates
    # handle loop open, handle solid, cup open at the top with a floor
    x_c = -15  # body centre: the hull is centred on its bounding box
    assert not contains(m, x_c + 51, 0, 55)
    assert contains(m, x_c + 66, 0, 55)
    assert not contains(m, x_c, 0, H - 0.5) and contains(m, x_c, 0, 2)
    assert contains(m, x_c + 38, 0, H - 0.5)   # wall reaches the rim
    man = slicing.slice_solid(m, 1.0, tmp_path / "slices")
    assert man["layer_count"] == 100 and man["gates"]["G10_slice_validity"]["pass"]


def test_wrongly_facing_view_is_mirrored_back():
    masks = mug_masks()
    ref = hull.build(masks, mug_spec())
    masks["front"] = mug_masks(handle_right=False)["front"]  # handle drawn on the left
    hb = hull.build(masks, mug_spec())
    assert hb.flipped == ["front"]
    assert hb.gates["G9_reprojection"]["pass"]
    assert abs(hb.solid.manifold.volume() - ref.solid.manifold.volume()) / ref.solid.manifold.volume() < 0.005


def test_symmetrise_is_exact_and_close():
    X, Z = grid(-30, 34, 0, 80)
    m = (np.abs(X - 2) <= 20 + 0.08 * Z) & (Z < 75) | ((X > 15) & (X < 32) & (Z > 30) & (Z < 34))
    sym, iou = hull.symmetrise(m, 1)
    assert np.array_equal(sym, sym[:, ::-1])
    assert iou < 0.99
    # the body is kept at its size; the one-sided bump is removed, not doubled
    assert abs(sym.shape[0] - 750) <= 2 and abs(sym.shape[1] - 2 * (20 + 0.08 * 75) * PX) <= 4
    sym_rows, _ = hull.symmetrise(m.T, 0)
    assert np.array_equal(sym_rows, sym_rows[::-1])


def test_flatten_end_fills_one_arc_but_not_gaps():
    # a body whose base is drawn as an arc
    X, Z = grid(-40, 40, 0, 100)
    arc = Z >= 4 * (X / 40) ** 2  # lowest at the centre: the near half of the base ellipse
    flat, px = hull.flatten_end(arc)
    assert px > 0 and flat[-1].all()
    # chair legs: the gap between them ends far above the window
    legs = (Z > 45) | (np.abs(X) > 34)
    assert np.array_equal(hull.flatten_end(legs)[0], legs)
    # two round wheels under a low body: two dips, so nothing is bridged
    wheels = ((X + 25) ** 2 + (Z - 8) ** 2 <= 64) | ((X - 25) ** 2 + (Z - 8) ** 2 <= 64) | (Z > 5)
    out, _ = hull.flatten_end(wheels)
    assert not out[-1, wheels.shape[1] // 2]


def test_rim_notch_is_filled_only_as_a_notch():
    """Live mug (2026-11-28): with the rim ellipse dropped, the front view's top edge is the
    rim's near arc, a notch between two corners deeper than 4 % of H. Each corner on its own
    is a slope, not an arc: filling it alone left two horns and sealed the cup."""
    X, Z = grid(-40, 40, 0, 100)
    notched = Z <= 100 - 7.5 * (1 - (X / 40) ** 2)
    top = notched[::-1]
    assert np.array_equal(hull.flatten_end(top, frac=0.12)[0], top)  # no horns
    filled, px = hull.flatten_end(top, frac=0.12, notch=True)
    assert filled[-1].all() and px >= 70


def test_body_without_appendage_matches_the_side():
    masks = mug_masks()
    body, _ = hull.body_without_appendage(masks["front"])
    assert abs(body.shape[1] - 80 * PX) <= 2 and body.shape[0] == 100 * PX
    assert body.mean() > 0.99  # the body rectangle, handle gone


@pytest.mark.parametrize("with_side", [True, False])
def test_side_drawn_or_derived_give_the_same_mug(with_side):
    masks = mug_masks()
    if not with_side:
        del masks["side"]
    hb = hull.build(masks, mug_spec(type="hollow", wall_mm=4, open_top=True))
    assert hb.W == pytest.approx(110, abs=0.2) and hb.D == pytest.approx(80, abs=0.2)
    assert ("G7_cross_view" in hb.gates) == with_side
    m = hb.solid.manifold
    assert len(m.decompose()) == 1 and m.genus() == 1 and printable(m)
    R, H, w = 40.0, 100.0, 4.0
    outer = math.pi * R ** 2 * H + (30 * 60 - 22 * 44) * 12
    assert abs(m.volume() - (outer - math.pi * (R - w) ** 2 * (H - w))) / outer < 0.01


def test_top_view_is_registered_on_the_body():
    """Live mug: the top drawing gave the handle a shorter length than the front drawing.
    Stretching both to the same overall width widened the top view's body, and the hull cut
    a flat face into the cup. Registered on the body, the cup stays round."""
    masks = mug_masks()
    del masks["side"]
    Xt, Yt = grid(-40, 66, -40, 40, s=6)  # shorter handle, other pixel scale
    masks["top"] = (Xt ** 2 + Yt ** 2 <= 1600) | ((Xt >= 36) & (Xt <= 66) & (np.abs(Yt) <= 6))
    hb = hull.build(masks, mug_spec())
    m = hb.solid.manifold
    assert m.slice(95).area() == pytest.approx(math.pi * 40 ** 2, rel=0.02)  # round, no flat face
    assert hb.D == pytest.approx(80, abs=0.5)
    assert hb.W == pytest.approx(110, abs=0.5)  # the handle as long as the front view draws it
    assert len(m.decompose()) == 1 and m.genus() == 1
    assert printable(m)


@pytest.mark.parametrize("rim", ["flat", "notch"])
def test_svg_mug_stands_flat_and_keeps_handle(rim):
    """Espresso-style drawings: base drawn as an arc; the rim ellipse is its own part, and the
    body's top edge is either straight or the rim's near arc (a notch, as in the live run)."""
    top_edge = "H600" if rim == "flat" else "A150 30 0 0 0 600 150"
    body = ("body", f"M300 150 {top_edge} V520 A150 30 0 0 1 300 520 Z")
    opening = ("interior", "M300 150 A150 30 0 1 1 600 150 A150 30 0 1 1 300 150 Z")
    handle = ("handle", "M600 250 H760 V450 H600 V420 H730 V280 H600 Z")
    front = silhouette.extract(espresso_svg(body, opening, handle))
    top = silhouette.extract(espresso_svg(
        ("body", "M300 344 A150 150 0 1 1 600 344 A150 150 0 1 1 300 344 Z"),
        ("handle", "M590 329 H760 V359 H590 Z")))
    assert "interior" in front.dropped
    spec = mug_spec(type="hollow", wall_mm=4, open_top=True)
    spec.bbox_mm.H = 95.0
    hb = hull.build({"front": front.mask, "top": top.mask}, spec, rim_views={"front"})
    m = hb.solid.manifold
    assert any("base arc flattened" in n for n in hb.solid.notes)
    assert not any("sealed" in n for n in hb.solid.notes)
    assert len(m.decompose()) == 1 and m.genus() == 1  # open cup with a handle loop
    assert printable(m)
    R = hb.D / 2
    x_c = -hb.W / 2 + R
    assert m.slice(0.5).area() > 0.9 * math.pi * R ** 2       # stands on a full disc
    assert m.slice(95 - 0.5).area() < 0.3 * math.pi * R ** 2  # open at the top: a ring
    assert contains(m, x_c + R - 2, 0, 95 - 0.5)              # the wall reaches the rim
    assert hb.gates["G9_reprojection"]["pass"], hb.gates


def post_and_block(flip: tuple[str, ...] = ()):
    """A free object: a tall post at the back left (x -30..-10, y 5..20, z 0..100) fused with
    a low block at the front right (x -15..30, y -20..8, z 0..40). No symmetry anywhere."""
    X, Z = grid(-30, 30, 0, 100)
    front = ((X >= -30) & (X <= -10)) | ((X >= -15) & (Z <= 40))
    Y, Z = grid(-20, 20, 0, 100)
    side = ((Y >= 5) & (Y <= 20)) | ((Y <= 8) & (Z <= 40))
    X, Y = grid(-30, 30, -20, 20)
    top = ((X <= -10) & (Y >= 5)) | ((X >= -15) & (Y <= 8))
    masks = {"front": front, "side": side, "top": top}
    return {v: (m[:, ::-1] if v in flip else m) for v, m in masks.items()}


FREE_EXACT = (20 * 15 + 45 * 28 - 5 * 3) * 40 + 20 * 15 * 60  # footprint x 40 + post above


def free_spec(**interior):
    return ShapeSpec(object_phrase="a sculpture", symmetry="free",
                     bbox_mm={"W": 60, "D": 40, "H": 100}, layer_height_mm=1.0,
                     interior=interior or {"type": "solid"})


def test_free_object_is_taken_as_drawn():
    hb = hull.build(post_and_block(), free_spec())
    m = hb.solid.manifold
    assert hb.axis is None and not hb.mirror_iou and not hb.flipped  # nothing symmetrised
    assert m.volume() == pytest.approx(FREE_EXACT, rel=0.01)
    assert contains(m, -20, 12, 90) and not contains(m, 20, -10, 90)  # post back left only
    assert len(m.decompose()) == 1 and printable(m)
    assert all(g["pass"] for g in hb.gates.values()), hb.gates


def cross_with_post(flip: tuple[str, ...] = ()):
    """A low cross (bars 10 mm wide, 40 high) with a column joining it to a tall post in the
    back left corner (x -30..-20, y 10..20, up to 100). The other three corners are empty in
    the top view, so a front or side view drawn the wrong way round cannot be explained by
    another object: silhouettes alone settle it. (In the post-and-block object they cannot:
    mirrored front and mirrored side describe two different objects of equal volume.)"""
    X, Z = grid(-30, 30, 0, 100)
    front = (Z <= 40) | (X <= -20)
    Y, Z = grid(-20, 20, 0, 100)
    side = (Z <= 40) | (Y >= 10)
    X, Y = grid(-30, 30, -20, 20)
    top = (np.abs(Y) <= 5) | (np.abs(X) <= 5) | ((X <= -20) & (Y >= -5))
    masks = {"front": front, "side": side, "top": top}
    return {v: (m[:, ::-1] if v in flip else m) for v, m in masks.items()}


def blob(seed: int, size: float = 60.0) -> np.ndarray:
    """An irregular outline (a random radius in angle) with a flat foot, like a drawn view."""
    rng = np.random.default_rng(seed)
    X, Z = grid(-size / 2, size / 2, 0, size)
    a, r = np.arctan2(Z - size / 2, X), np.hypot(X, Z - size / 2)
    R = 0.42 * size + sum(rng.uniform(-3, 3) * np.cos(k * a + rng.uniform(0, 6.3)) for k in range(2, 9))
    foot = Z <= 0.05 * size
    return (r <= R) | (foot & (np.abs(X) <= size / 3))


# Seed 8 still touches itself along an edge, whatever the shift: a zero-area needle where
# its two parts meet. The pipeline says so in the notes (and G8 flags the mesh).
STILL_TOUCHING = {8}


@pytest.mark.parametrize("seed", range(12))
def test_identical_views_still_make_a_printable_solid(seed):
    """Live engine (2026-11-28): Espresso drew the front again for the side, so two masks
    were identical, and views shared a pixel grid. Creases at exactly the same places in two
    prisms made the solid pinch along lines: valid to manifold3d, but not watertight (2
    bodies) once a slicer merges vertices by position. 8 of these 12 failed that way before
    the sub-pixel shift; one still does, and must say so."""
    spec = ShapeSpec(object_phrase="a rock", symmetry="free", bbox_mm={"W": 60, "D": 60, "H": 60},
                     layer_height_mm=1.0)
    front = blob(seed)
    hb = hull.build({"front": front, "side": front.copy(), "top": blob(seed + 100)}, spec)
    m = hb.solid.manifold
    # random views may carve the solid into separate parts, which is right; what must hold
    # is that a slicer sees exactly the parts manifold3d built, each closed
    tm = export.to_trimesh(m)
    clean = tm.is_watertight and len(tm.split(only_watertight=False)) == len(m.decompose())
    noted = any("slicer may need to repair" in n for n in hb.solid.notes)
    assert (clean, noted) == ((False, True) if seed in STILL_TOUCHING else (True, False))
    assert m.bounding_box()[2] == pytest.approx(0, abs=0.05)  # still standing on Z = 0


@pytest.mark.parametrize("flip", [("side",), ("front",), ("front", "side")])
def test_free_object_view_facing_the_wrong_way_is_mirrored_back(flip):
    exact = (600 + 400 - 100 + 150) * 40 + 10 * 10 * 60
    hb = hull.build(cross_with_post(flip), free_spec())
    assert sorted(hb.flipped) == sorted(flip)
    assert hb.solid.manifold.volume() == pytest.approx(exact, rel=0.01)


def test_free_object_can_be_hollow():
    """Open at the top. The cavity comes apart: a column up the post, open at its top, and a
    pocket in the block that would be sealed. The open one is kept; the block stays solid
    instead of hiding a void (a second shell)."""
    hb = hull.build(post_and_block(), free_spec(type="hollow", wall_mm=3, open_top=True))
    m = hb.solid.manifold
    assert any("open to the outside" in n for n in hb.solid.notes), hb.solid.notes
    assert len(m.decompose()) == 1 and printable(m)
    assert not contains(m, -20, 12, 99.5) and contains(m, -20, 12, 1)  # post open at the top
    assert contains(m, 5, -5, 20)                                        # block solid
    assert m.volume() == pytest.approx(FREE_EXACT - 14 * 9 * 97, rel=0.02)


@pytest.mark.parametrize("axis, appendage, expected", [
    (None, None, "x"), (None, "handle", "y"), ("x", "handle", "y"), ("y", None, "y")])
def test_mirror_axis_defaults(axis, appendage, expected):
    spec = ShapeSpec(object_phrase="a thing", symmetry="mirror", mirror_axis=axis, appendage=appendage,
                     bbox_mm={"W": 10, "D": 10, "H": 10}, layer_height_mm=1.0)
    assert spec.mirror_axis == expected
    assert spec.views == (["front", "top"] if appendage else ["front", "side", "top"])


def test_pipeline_builds_a_mirror_object_offline(tmp_path, monkeypatch):
    """The whole run for a mug, with Espresso and the judge faked: gates, hull, mesh, slices."""
    import asyncio
    import json

    body = ("body", "M300 150 H600 V520 A150 30 0 0 1 300 520 Z")
    rim = ("opening", "M300 150 A150 30 0 1 1 600 150 A150 30 0 1 1 300 150 Z")
    handle = ("handle", "M600 250 H760 V450 H600 V420 H730 V280 H600 Z")
    pipeline = fake_services(monkeypatch, {
        "front": espresso_svg(body, rim, handle),
        "side": espresso_svg(body, rim),
        "top": espresso_svg(("body", "M300 344 A150 150 0 1 1 600 344 A150 150 0 1 1 300 344 Z"),
                            ("handle", "M590 329 H760 V359 H590 Z")),
        "reference": espresso_svg(body),
    })
    spec = mug_spec(type="hollow", wall_mm=4, open_top=True)
    spec.bbox_mm.W, spec.bbox_mm.D, spec.bbox_mm.H = 120, 80, 95
    res = asyncio.run(pipeline.run("a mug", spec=spec, run_dir=tmp_path))

    assert res["status"] == "ok", res["best_effort"]
    assert set(res["views"]) == {"front", "top"}  # the side is derived, not drawn
    assert any("side view derived" in n for n in res["notes"])
    assert res["views"]["top"]["gates"]["G5_mirror"]["about"] == "top-bottom"
    assert res["volume"]["method"] == "visual hull" and res["volume"]["mirror_axis"] == "y"
    assert res["mesh"]["watertight"] and res["mesh"]["bodies"] == 1
    assert res["slices"]["layer_count"] == 95
    assert (tmp_path / "masks" / "hull_top.png").exists()
    assert "## Volume" in (tmp_path / "report.md").read_text()
    assert json.loads((tmp_path / "result.json").read_text())["reference"] == "views/reference.svg"


def test_pipeline_builds_a_free_object_offline(tmp_path, monkeypatch):
    """The post-and-block object drawn as Espresso-style SVGs (5 px per mm)."""
    import asyncio

    pipeline = fake_services(monkeypatch, {  # x_px = 512 + 5x; front/side y_px = 600 - 5z; top y_px = 344 - 5y
        "front": espresso_svg(("post", "M362 100 H462 V600 H362 Z"), ("block", "M437 400 H662 V600 H437 Z")),
        "side": espresso_svg(("post", "M537 100 H612 V600 H537 Z"), ("block", "M412 400 H552 V600 H412 Z")),
        "top": espresso_svg(("post", "M362 244 H462 V319 H362 Z"), ("block", "M437 304 H662 V444 H437 Z")),
        "reference": espresso_svg(("post", "M362 100 H462 V600 H362 Z")),
    })
    res = asyncio.run(pipeline.run("a sculpture", spec=free_spec(), run_dir=tmp_path))

    assert res["status"] == "ok", res["best_effort"]
    assert set(res["views"]) == {"front", "side", "top"}
    assert not any("G5_mirror" in v["gates"] for v in res["views"].values())
    assert res["volume"]["mirror_axis"] is None and res["volume"]["flipped_views"] == []
    assert res["mesh"]["watertight"] and res["mesh"]["bodies"] == 1
    assert res["mesh"]["volume_mm3"] == pytest.approx(FREE_EXACT, rel=0.02)
    assert "no mirror plane" in (tmp_path / "report.md").read_text()


def mouse_masks():
    """A long low dome: side a half ellipse (D 100, H 30), top an ellipse (W 50, D 100)."""
    Y, Z = grid(-50, 50, 0, 30)
    X, Yt = grid(-25, 25, -50, 50)
    return {"side": (Y / 50) ** 2 + (Z / 30) ** 2 <= 1, "top": (X / 25) ** 2 + (Yt / 50) ** 2 <= 1}


@pytest.mark.parametrize("symmetry", ["mirror", "free"])
def test_hull_without_a_front_view(symmetry):
    """Live mouse (2026-11-28): every front Espresso drew was the side profile or the top,
    and the side profile used as the front made the mouse as wide as it is long. Without a
    front, W comes from the top view; a mirror object is rounded across, a free one is not
    carved from the front at all."""
    spec = ShapeSpec(object_phrase="a computer mouse", symmetry=symmetry, mirror_axis="x" if symmetry == "mirror" else None,
                     bbox_mm={"W": 70, "D": 70, "H": 30}, layer_height_mm=1.0)
    hb = hull.build(mouse_masks(), spec)
    m = hb.solid.manifold
    assert hb.W == pytest.approx(50, abs=0.3) and hb.D == pytest.approx(100, abs=0.3)
    assert set(hb.gates) == {"G9_reprojection"} and hb.gates["G9_reprojection"]["pass"]
    assert "front" not in hb.gates["G9_reprojection"]
    assert any("front view not drawn" in n for n in hb.solid.notes)
    assert len(m.decompose()) == 1 and printable(m)
    assert contains(m, 0, 0, 29) and contains(m, 23, 0, 3)
    assert contains(m, 23, 0, 25) == (symmetry == "free")  # the shoulder: rounded or square
    if symmetry == "free":  # exactly the hull of the side and the top
        X, Y, Z = np.meshgrid(*(np.linspace(a, b, n) for a, b, n in ((-25, 25, 201), (-50, 50, 401), (0, 30, 121))),
                              indexing="ij")
        inside = ((X / 25) ** 2 + (Y / 50) ** 2 <= 1) & ((Y / 50) ** 2 + (Z / 30) ** 2 <= 1)
        assert m.volume() == pytest.approx(inside.mean() * 50 * 100 * 30, rel=0.02)


def test_pipeline_leaves_out_a_front_that_shows_the_side(tmp_path, monkeypatch):
    """Espresso draws the side profile for every front wording. They are within 2.5x of the
    planned proportions, so the visual check sees each one, says "side", and the front is
    stood in for instead of setting W to the length."""
    import asyncio

    profile = espresso_svg(("body", "M262 500 A250 150 0 0 1 762 500 Z"))  # 500 x 150 px
    pipeline = fake_services(monkeypatch, {
        "front": profile, "side": profile,
        "top": espresso_svg(("body", "M412 344 A100 200 0 1 1 612 344 A100 200 0 1 1 412 344 Z")),
        "reference": profile,
    })
    from dotmesh.llm.gemini import Verdict

    asked = []

    class Judge:
        async def judge(self, png, spec, view, **kw):
            asked.append(view)
            shown = "side" if view == "front" else view
            return Verdict(passed=shown == view, view_shown=shown, reason="ok")

    monkeypatch.setattr(pipeline, "get_llm", lambda s: Judge())
    spec = ShapeSpec(object_phrase="a computer mouse", symmetry="mirror", mirror_axis="x",
                     bbox_mm={"W": 50, "D": 100, "H": 30}, layer_height_mm=1.0)
    res = asyncio.run(pipeline.run("a mouse", spec=spec, run_dir=tmp_path))

    assert res["status"] == "best_effort"
    assert set(res["views"]) == {"side", "top"}
    assert asked.count("front") == 2  # each of the two front wordings checked once
    assert all(c["gates"]["G5_visual"]["view_shown"] == "side" for c in res["candidates"]["front"])
    assert any(n.startswith("front view: no usable drawing (the drawings show: side, side)") for n in res["best_effort"])
    assert res["stood_in"] == ["front"]
    assert res["spec"]["bbox_mm"]["W"] == pytest.approx(50, abs=1)
    assert res["spec"]["bbox_mm"]["D"] == pytest.approx(100, abs=1)
    assert res["mesh"]["watertight"] and res["mesh"]["bodies"] == 1
    assert (tmp_path / "masks" / "hull_front.png").exists()


# ---------------------------------------------------------------- sizes and missing views

def box_masks(W=60, D=40, H=30, top_aspect=None):
    """A W x D x H box drawn in three views; top_aspect overrides the top's proportions."""
    tw = W if top_aspect is None else D * top_aspect
    return {"front": np.ones((H * PX, W * PX), bool), "side": np.ones((H * PX, D * PX), bool),
            "top": np.ones((D * PX, int(round(tw * PX))), bool)}


def box_spec(**kw):
    return ShapeSpec(**{"object_phrase": "a wooden box", "symmetry": "free",
                        "bbox_mm": {"W": 60, "D": 40, "H": 30}, "layer_height_mm": 1.0, **kw})


def test_size_fit_spreads_a_disagreement_over_all_three_views():
    """Before, W came from the front and D from the side and the top was stretched by all of
    the disagreement (the mouse's top view: 3x)."""
    m = box_masks()
    assert hull.size_fit(m["front"], m["side"], m["top"]) == pytest.approx((2.0, 4 / 3, 1.0))
    m = box_masks(top_aspect=1.5 * 1.1)  # the top drawn 10 % too wide
    w_h, d_h, fit = hull.size_fit(m["front"], m["side"], m["top"])
    assert fit == pytest.approx(1 / 1.1, rel=1e-3)
    s = 1.1 ** (1 / 3)  # each view stretched by the cube root
    assert (w_h, d_h) == pytest.approx((2.0 * s, 4 / 3 / s), rel=1e-3)
    hb = hull.build(m, box_spec())
    assert hb.gates["G7_cross_view"]["pass"] and any("each view stretched by 3.2%" in n for n in hb.solid.notes)


@pytest.mark.parametrize("missing", ["side", "top"])
def test_one_view_that_could_not_be_drawn_is_stood_in_for(missing):
    m = box_masks()
    del m[missing]
    hb = hull.build(m, box_spec())
    assert (hb.W, hb.D) == pytest.approx((60, 40), abs=0.2)
    assert hb.solid.manifold.volume() == pytest.approx(60 * 40 * 30, rel=0.01)
    assert missing not in hb.gates["G9_reprojection"] and "G7_cross_view" not in hb.gates
    assert any(f"{missing} view not drawn" in n for n in hb.solid.notes)


def test_two_missing_views_are_refused():
    with pytest.raises(ValueError, match="at least two drawn views"):
        hull.build({"front": box_masks()["front"]}, box_spec())


def test_free_object_with_an_appendage_stands_in_for_the_side():
    """Only a mirror object's side can be derived from the front's body."""
    m = box_masks()
    del m["side"]
    hb = hull.build(m, box_spec(appendage="handle"))
    assert any("side view not drawn" in n for n in hb.solid.notes)


def test_views_that_agree_pass_the_cross_view_check():
    m = box_masks()
    m["front"][:100, :150] = False  # a step: front and side are different pictures
    assert hull.check_views(m, box_spec())["pass"]


def test_the_same_picture_twice_is_caught():
    """Live stool: the side was the front drawn again (overlap 0.98). The suspect is the one
    further from the plan."""
    m = box_masks(W=40, D=40)
    m["front"][:150, :100] = False
    m["side"] = m["front"].copy()
    spec = box_spec(bbox_mm={"W": 40, "D": 25, "H": 30})  # the side is planned narrower
    c = hull.check_views(m, spec)
    assert not c["pass"] and c["overlap"]["front-side"] == 1.0 and c["suspect"] == "side"


def test_views_that_disagree_on_the_size_are_caught():
    """Live mouse: front 0.91 (the top seen from the front), side 2.79, top 1.0: the views
    disagree 3x. The front is furthest from the plan (2.4)."""
    m = {"front": np.ones((300, 274), bool), "side": np.ones((300, 837), bool), "top": np.ones((600, 602), bool)}
    spec = box_spec(bbox_mm={"W": 60, "D": 110, "H": 25})
    c = hull.check_views(m, spec)
    assert not c["pass"] and c["size_ratio"] == pytest.approx(0.33, abs=0.01) and c["suspect"] == "front"


def watering_can_masks():
    """Body radius 40, height 100 at x = 0; a slanted spout out to x = 110 on +X and a C
    handle out to x = -80 on -X; in the top view both are thin bars along y = 0."""
    R, H = 40.0, 100.0
    X, Z = grid(-80, 110, 0, H)
    front = (np.abs(X) <= R) | ((X > R) & (np.abs((Z - 20) - (X - R)) <= 7))
    front |= (X < -R) & (X >= -80) & (Z >= 40) & (Z <= 90) & ~((X > -72) & (Z > 48) & (Z < 82))
    Xt, Yt = grid(-80, 110, -40, 40)
    top = (Xt ** 2 + Yt ** 2 <= R * R) | ((Xt > 30) & (np.abs(Yt) <= 5)) | ((Xt < -30) & (Xt >= -80) & (np.abs(Yt) <= 4))
    return {"front": front, "top": top}


def test_two_appendages_on_opposite_sides():
    """A watering can: spout on +X, handle on -X. Each overlaps the other's reflection, so
    the plain body-and-reflection left a ghost that made the derived side 160 mm wide
    instead of 80; only the body's thick core now decides."""
    spec = ShapeSpec(object_phrase="a watering can", symmetry="mirror", appendage="spout",
                     second_appendage="handle", bbox_mm={"W": 190, "D": 80, "H": 100}, layer_height_mm=1.0)
    assert spec.views == ["front", "top"] and spec.mirror_axis == "y"
    hb = hull.build(watering_can_masks(), spec)
    m = hb.solid.manifold
    side_w = hb.masks["side"].shape[1] / hb.masks["side"].shape[0] * 100
    assert side_w == pytest.approx(80, abs=1)
    assert hb.W == pytest.approx(190, abs=0.3) and hb.D == pytest.approx(80, rel=0.025)
    cx = -15  # the body's axis: the solid is centred on its bounding box (-80..110)
    assert contains(m, cx + 60, 0, 40) and contains(m, cx + 100, 0, 80)   # the spout
    assert contains(m, cx - 76, 0, 65) and not contains(m, cx - 60, 0, 65)  # the handle and its loop
    assert m.genus() == 1 and printable(m) and hb.gates["G9_reprojection"]["pass"]


def test_second_appendage_wording():
    from dotmesh.espresso import prompts
    spec = ShapeSpec(object_phrase="a galvanised watering can", symmetry="mirror", second_appendage="spout",
                     bbox_mm={"W": 300, "D": 200, "H": 300}, layer_height_mm=2.0)
    assert spec.appendage == "spout" and spec.second_appendage is None  # a lone second becomes the first
    spec = ShapeSpec(object_phrase="a galvanised watering can", symmetry="mirror", appendage="spout",
                     second_appendage="handle", bbox_mm={"W": 300, "D": 200, "H": 300}, layer_height_mm=2.0)
    front, top = prompts.wordings(spec, "front")[0], prompts.wordings(spec, "top")[0]
    assert "with the spout sticking out to the right and the handle to the left" in front
    assert "with the spout pointing to the right and the handle to the left" in top
