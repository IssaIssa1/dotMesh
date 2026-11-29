"""Radial objects (legs around a vertical axis) from the front view: leg count and
placement, body rows, the top face seen from above, feet, and the whole run offline."""
import math

import numpy as np
import pytest
from pydantic import ValidationError

from dotmesh.geometry import radial
from dotmesh.spec import ShapeSpec
from test_hull import contains, grid, printable

PX = 4  # px per mm
H = 100.0


def stool_spec(n=3, outline="polygon", **kw):
    return ShapeSpec(object_phrase="a wooden stool", symmetry="radial", radial_count=n,
                     body_outline=outline, bbox_mm={"W": 90, "D": 90, "H": H}, layer_height_mm=1.0, **kw)


def stool_front(centre_leg=True, column=0.0, cap=0.0, tips=False):
    """Seat |x| <= 40 from z = 88 to 100; outer legs (radius 3) from x = ±34 at the seat to
    ±44 at the floor; a straight leg on the axis if centre_leg; a central column of that
    half-width; a cap of that height on the seat narrowing to a point (a flat top seen from
    above); rounded leg tips if tips."""
    top = H + cap
    X, Z = grid(-48, 48, 0, top, PX)
    seat = (np.abs(X) <= 40) & (Z >= 88) & (Z <= H)
    if cap:
        seat |= (Z > H) & (np.abs(X) <= 40 * (top - Z) / cap)
    cx = 44 - 10 * np.clip(Z, 0, 88) / 88
    legs = (np.abs(np.abs(X) - cx) <= 3) & (Z < 88)
    if centre_leg:
        legs |= (np.abs(X) <= 3) & (Z < 88)
    if tips:  # round off the bottom 3 mm of every leg
        for x0 in (-44, 0, 44) if centre_leg else (-44, 44):
            near = (np.abs(X - x0) <= 3.5) & (Z < 3)
            legs &= ~near | ((X - x0) ** 2 + (Z - 3) ** 2 <= 9)
    m = seat | legs
    if column:
        m |= np.abs(X) <= column
    return m


def regions(m, z):
    return m.slice(z).to_polygons()


def centroid(poly):
    p = np.asarray(poly)
    return p.mean(axis=0)


def test_three_legs_stand_at_their_own_places():
    """The front view shows three legs; the solid has three, not the hull's six."""
    rb = radial.build(stool_front(), stool_spec(3))
    m = rb.solid.manifold
    assert rb.angles_deg == [90.0, 210.0, 330.0]
    assert printable(m)
    assert rb.gates["G9_reprojection"]["pass"], rb.gates
    for z in (2.0, 40.0, 80.0):
        assert len(regions(m, z)) == 3, z
    assert len(regions(m, 95.0)) == 1
    # each leg at its azimuth, its distance from the axis read off the outer leg
    rho = (44 - 10 * 40 / 88) / math.cos(math.radians(30))
    for poly in regions(m, 40.0):
        x, y = centroid(poly)
        assert math.hypot(x, y) == pytest.approx(rho, abs=1.0)
        assert round(math.degrees(math.atan2(y, x)) % 360) in (90, 210, 330)
    x0, y0, z0, x1, y1, z1 = m.bounding_box()
    assert z0 == pytest.approx(0, abs=1e-6) and z1 == pytest.approx(H, abs=0.3)
    assert x1 - x0 == pytest.approx(94, abs=1.5)


def test_rounded_triangle_seat_has_a_corner_over_each_leg():
    m = radial.build(stool_front(), stool_spec(3, "polygon")).solid.manifold
    r_corner = [math.hypot(*centroid(p)) for p in regions(m, 40.0)]
    assert len(r_corner) == 3
    # the seat reaches further toward a leg than between two legs
    assert contains(m, 0, 40, 95) and not contains(m, 0, -40, 95)
    round_m = radial.build(stool_front(), stool_spec(3, "round")).solid.manifold
    assert contains(round_m, 0, -40, 95)


def test_four_legs_without_one_on_the_axis_turn_half_a_step():
    rb = radial.build(stool_front(centre_leg=False), stool_spec(4))
    assert rb.angles_deg == [135.0, 225.0, 315.0, 45.0]
    assert len(regions(rb.solid.manifold, 40.0)) == 4
    assert printable(rb.solid.manifold)


def test_four_legs_with_one_on_the_axis():
    rb = radial.build(stool_front(centre_leg=True), stool_spec(4))
    assert rb.angles_deg == [90.0, 180.0, 270.0, 0.0]
    assert len(regions(rb.solid.manifold, 40.0)) == 4


def test_a_wide_run_on_the_axis_among_legs_is_a_column():
    rb = radial.build(stool_front(centre_leg=False, column=10), stool_spec(4, "polygon"))
    m = rb.solid.manifold
    assert len(regions(m, 40.0)) == 5  # four legs and the column
    assert contains(m, 0, 0, 40) and contains(m, 9, 0, 40)
    assert printable(m)


def test_legs_outside_the_top_are_pulled_in_to_meet_it():
    """Four legs at 45° drawn at x = 34 stand 48 mm out, past a round top of radius 40."""
    rb = radial.build(stool_front(centre_leg=False), stool_spec(4, "round"))
    assert any("pulled in" in n for n in rb.solid.notes)
    assert printable(rb.solid.manifold)


def test_top_face_seen_from_above_is_cut_flat():
    rb = radial.build(stool_front(cap=12), stool_spec(3, "round"))
    m = rb.solid.manifold
    assert any("top face seen from above" in n for n in rb.solid.notes)
    # flat: just under the top the seat is as wide as further down
    assert m.slice(H - 0.5).area() == pytest.approx(m.slice(H - 6).area(), rel=0.05)
    assert m.bounding_box()[5] == pytest.approx(H, abs=0.3)


def test_wide_top_is_not_mistaken_for_a_top_face():
    """A shade that narrows upward but ends wide is part of the object."""
    mask = stool_front()
    X, Z = grid(-48, 48, 0, H + 20, PX)
    shade = (Z > H) & (np.abs(X) <= 40 - (Z - H))
    full = np.vstack([shade[: 20 * PX], mask])
    trimmed, cut = radial.trim_top_face(full)
    assert cut == 0 and trimmed.shape == full.shape


def test_rounded_leg_tips_become_flat_feet():
    rb = radial.build(stool_front(tips=True), stool_spec(3))
    m = rb.solid.manifold
    assert any("leg tips squared" in n for n in rb.solid.notes)
    foot, shin = m.slice(0.3).area(), m.slice(8.0).area()
    assert foot == pytest.approx(shin, rel=0.15)


def test_radial_spec_needs_a_leg_count_and_one_view():
    s = stool_spec(3)
    assert s.views == ["front"]
    with pytest.raises(ValidationError):
        ShapeSpec(object_phrase="a stool", symmetry="radial", bbox_mm={"W": 1, "D": 1, "H": 1},
                  layer_height_mm=1.0)
    assert stool_spec(3, reference_view="side").reference_view is None
    assert stool_spec(3, reference_view="front").reference_view == "front"


def test_pipeline_builds_a_stool_offline(tmp_path, monkeypatch):
    """The whole run for a three-legged stool, with Espresso and the judge faked."""
    import asyncio

    from dotmesh import pipeline
    from dotmesh.espresso.client import Drawing
    from dotmesh.llm.gemini import Verdict
    from test_geometry import espresso_svg

    seat = ("seat", "M312 140 H712 V200 H312 Z")
    left = ("leg", "M352 200 H392 L352 600 H312 Z")
    right = ("leg", "M632 200 H672 L712 600 H672 Z")
    back = ("leg", "M497 200 H527 V600 H497 Z")
    svgs = {"front elevation": espresso_svg(seat, left, right, back),
            "isometric": espresso_svg(seat, left, right, back)}

    class FakeEspresso:
        async def draw(self, prompt, **kw):
            return Drawing(prompt, svgs["isometric" if "isometric" in prompt else "front elevation"],
                           None, True, 0.0, "k", "call")

    class FakeJudge:
        async def judge(self, png, spec, view, **kw):
            return Verdict(passed=True, view_shown=view, reason="ok")

    monkeypatch.setattr(pipeline.EspressoClient, "shared", classmethod(lambda cls, s: FakeEspresso()))
    monkeypatch.setattr(pipeline, "get_llm", lambda s: FakeJudge())
    spec = stool_spec(3)
    spec.bbox_mm.W, spec.bbox_mm.D, spec.bbox_mm.H = 400, 400, 450
    spec.layer_height_mm = 4.5
    res = asyncio.run(pipeline.run("a stool", spec=spec, run_dir=tmp_path))

    assert res["status"] == "ok", res["best_effort"]
    assert set(res["views"]) == {"front"}
    assert res["volume"]["method"].startswith("radial")
    assert res["mesh"]["watertight"] and res["mesh"]["bodies"] == 1
    assert res["slices"]["layer_count"] == 100
    assert (tmp_path / "masks" / "radial_front.png").exists()
    report = (tmp_path / "report.md").read_text()
    assert "3 legs at 90°, 210°, 330°" in report
