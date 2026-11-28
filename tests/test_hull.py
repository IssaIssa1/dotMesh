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
    assert hb.W == pytest.approx(110, abs=0.2) and hb.D == pytest.approx(80, abs=0.2) and hb.flipped is None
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
    assert hb.flipped == "front"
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

    from dotmesh import pipeline
    from dotmesh.espresso.client import Drawing
    from dotmesh.llm.gemini import Verdict

    body = ("body", "M300 150 H600 V520 A150 30 0 0 1 300 520 Z")
    rim = ("opening", "M300 150 A150 30 0 0 1 600 150 A150 30 0 0 1 300 150 Z")
    handle = ("handle", "M600 250 H760 V450 H600 V420 H730 V280 H600 Z")
    svgs = {
        "front elevation": espresso_svg(body, rim, handle),
        "side elevation": espresso_svg(body, rim),
        "top view": espresso_svg(("body", "M300 344 A150 150 0 1 1 600 344 A150 150 0 1 1 300 344 Z"),
                                 ("handle", "M590 329 H760 V359 H590 Z")),
        "isometric": espresso_svg(body),
    }

    class FakeEspresso:
        async def draw(self, prompt, **kw):
            svg = next(v for k, v in svgs.items() if k in prompt)
            return Drawing(prompt, svg, None, True, 0.0, "k", "call")

    class FakeJudge:
        async def judge(self, png, spec, view, **kw):
            return Verdict(passed=True, view_shown=view, reason="ok")

    monkeypatch.setattr(pipeline.EspressoClient, "shared", classmethod(lambda cls, s: FakeEspresso()))
    monkeypatch.setattr(pipeline, "get_llm", lambda s: FakeJudge())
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


def test_rebuild_from_the_view_cube(tmp_path, monkeypatch):
    """A drawing put on the back face is mirrored onto the front; a part the user removes is
    gone even when the name rule would keep it, and one the user keeps stays; two faces
    giving one view are refused."""
    from dotmesh import pipeline

    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    parent = tmp_path / "parent"
    parent.mkdir()
    spec = mug_spec(type="hollow", wall_mm=4, open_top=True)
    spec.bbox_mm.H = 95.0
    (parent / "spec.json").write_text(spec.model_dump_json())
    body = ("body", "M300 150 H600 V520 A150 30 0 0 1 300 520 Z")
    rim = ("opening", "M300 150 A150 30 0 0 1 600 150 A150 30 0 0 1 300 150 Z")
    handle_left = ("handle", "M300 250 H140 V450 H300 V420 H170 V280 H300 Z")  # seen from the back
    back = espresso_svg(body, rim, handle_left)
    top = espresso_svg(("body", "M300 344 A150 150 0 1 1 600 344 A150 150 0 1 1 300 344 Z"),
                       ("handle", "M590 329 H760 V359 H590 Z"))
    faces = [pipeline.FaceEdit("back", back, ["component-2"]), pipeline.FaceEdit("top", top, [])]

    res = pipeline.rebuild("parent", faces, run_dir=tmp_path / "edit")
    assert res["status"] == "ok", res["best_effort"]
    assert res["faces"]["back"]["removed"] == ["opening"] and res["views"]["front"]["face"] == "back"
    built = (tmp_path / "edit" / res["views"]["front"]["svg"]).read_text()
    assert "opening" not in built and "handle" in built
    assert not any("front view mirrored" in n for n in res["notes"])  # the back face already flipped it
    assert res["mesh"]["watertight"] and res["mesh"]["bodies"] == 1

    both = pipeline.faces_by_view(spec, faces + [pipeline.FaceEdit("front", back)])
    assert [fe.face for fe in both["front"]] == ["back", "front"]  # opposite faces combine
    with pytest.raises(ValueError, match="needs a drawing on the top"):
        pipeline.faces_by_view(spec, faces[:1])
