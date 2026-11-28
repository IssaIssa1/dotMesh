"""The Gemini route: cross-sections -> solid, the variant runner, and the pipeline hook, offline."""
import asyncio
import json
import math

import pytest

from dotmesh import gemini_route
from dotmesh.geometry import export, sections
from dotmesh.geometry.sections import SectionStack
from dotmesh.spec import Interior, ShapeSpec
from test_geometry import espresso_svg


def stack(*secs, notes="") -> SectionStack:
    return SectionStack(sections=[{"z": z, "regions": regs} for z, regs in secs], notes=notes)


def disc(w, d=None, **kw):
    return {"kind": "superellipse", "w": w, "d": d if d is not None else w, **kw}


def printable(m) -> bool:
    tm = export.to_trimesh(m)
    return tm.is_watertight and len(tm.split(only_watertight=False)) == 1


def test_cylinder_and_cone_volumes():
    cyl = sections.build(stack((0, [disc(40)]), (50, [disc(40)])), 50, Interior()).manifold
    assert cyl.volume() == pytest.approx(math.pi * 20 ** 2 * 50, rel=0.01)
    cone = sections.build(stack((0, [disc(40)]), (60, [disc(10)])), 60, Interior()).manifold
    assert cone.volume() == pytest.approx(math.pi * 60 / 3 * (20 ** 2 + 20 * 5 + 5 ** 2), rel=0.01)
    assert printable(cyl) and printable(cone)


def test_box_roundness_and_rotation():
    box = sections.build(stack((0, [disc(40, 20, n=12)]), (10, [disc(40, 20, n=12)])), 10, Interior()).manifold
    assert box.volume() == pytest.approx(40 * 20 * 10, rel=0.03)  # n = 12 is nearly a sharp box
    turned = sections.build(stack((0, [disc(40, 20, n=12, rot_deg=90)]), (10, [disc(40, 20, n=12, rot_deg=90)])),
                            10, Interior()).manifold
    x0, y0, _, x1, y1, _ = turned.bounding_box()
    assert x1 - x0 == pytest.approx(20, abs=0.3) and y1 - y0 == pytest.approx(40, abs=0.3)


def test_legs_into_a_seat_make_one_printable_body():
    legs = [disc(4, n=10, cx=x, cy=y) for x in (-15, 15) for y in (-15, 15)]
    seat = [disc(40, n=4)]
    s = sections.build(stack((0, legs), (40, legs), (40, seat), (45, seat)), 45, Interior())
    m = s.manifold
    assert printable(m)
    assert m.slice(20).area() == pytest.approx(m.slice(1).area(), rel=0.01)  # straight legs
    assert len(m.slice(20).decompose()) == 4 and len(m.slice(43).decompose()) == 1
    assert any("2 spans lofted" in n for n in s.notes)


def test_polygon_is_extruded_and_region_count_change_steps():
    star = [(20 * math.cos(math.pi * k / 5) * (1 if k % 2 == 0 else 0.4),
             20 * math.sin(math.pi * k / 5) * (1 if k % 2 == 0 else 0.4)) for k in range(10)]
    s = sections.build(stack((0, [{"kind": "polygon", "points": star}]), (8, [{"kind": "polygon", "points": star}])),
                       8, Interior())
    area = abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(star, star[1:] + star[:1]))) / 2
    assert s.manifold.volume() == pytest.approx(area * 8, rel=0.01)
    assert any("1 extruded straight up" in n for n in s.notes)


def test_sections_are_sorted_scaled_to_H_and_cleaned():
    raw = stack((30, [disc(10)]), (0, [disc(20), disc(0)]), (60, []), (15, [disc(20)]))
    s = sections.build(raw, 60, Interior())  # top section is empty: dropped, then scaled 30 -> 60
    _, _, z0, _, _, z1 = s.manifold.bounding_box()
    assert (z0, z1) == pytest.approx((0, 60), abs=1e-6)
    x0, _, _, x1, _, _ = s.manifold.bounding_box()
    assert x1 - x0 == pytest.approx(40, abs=0.1)  # widths scale with the height
    assert any("scaled by 2.000" in n for n in s.notes) and any("without a size dropped" in n for n in s.notes)
    assert sections.Region(n=0.3).n == 1.0 and sections.Region(n=50).n == 12.0
    with pytest.raises(ValueError):
        sections.build(stack((0, [disc(10)]), (0, [disc(10)])), 10, Interior())


def test_hollow_open_top_cup():
    s = sections.build(stack((0, [disc(60)]), (90, [disc(80)])), 90, Interior(type="hollow", wall_mm=3, open_top=True))
    m = s.manifold
    assert printable(m)
    r_out, r_in = 39.33, 39.33 - 3  # radius just under the rim
    assert m.slice(88).area() == pytest.approx(math.pi * (r_out ** 2 - r_in ** 2), rel=0.05)  # open ring
    assert m.slice(1).area() == pytest.approx(math.pi * 30.1 ** 2, rel=0.02)                   # solid floor


def test_agreement_is_one_for_the_same_solid_and_finds_the_turn():
    a = sections.build(stack((0, [disc(20, 60, cy=0)]), (10, [disc(20, 20, cy=20)])), 10, Interior()).manifold
    same = gemini_route.agreement(a, a)
    assert same["iou"] == pytest.approx(1, abs=1e-3) and same["volume_ratio"] == pytest.approx(1)
    flipped = gemini_route.agreement(a, a.mirror((0, 1, 0)))  # drawn facing the other way
    assert flipped["iou"] == pytest.approx(1, abs=1e-3) and flipped["orientation"] != "as is"


def test_inputs_are_checked_and_ordered():
    assert gemini_route.ordered(["top", "photo"]) == ["photo", "top"]
    assert gemini_route.new_variant_id([]).endswith("-words-only")
    with pytest.raises(ValueError):
        gemini_route.ordered(["photo", "back"])


class FakeLLM:
    """Espresso's judge passes everything; Gemini's sections are a fixed cylinder (r 25, h 100)."""

    def __init__(self, fail=False):
        self.asked: list[list[str]] = []
        self.fail = fail

    async def judge(self, png, spec, view, **kw):
        from dotmesh.llm.gemini import Verdict
        return Verdict(passed=True, view_shown=view, reason="ok")

    async def sections(self, spec, pictures, description=""):
        self.asked.append([label for label, _, _ in pictures])
        if self.fail:
            raise RuntimeError("quota")
        s = stack((0, [disc(50)]), (spec.bbox_mm.H, [disc(50)]), notes="a plain cylinder")
        return s, s.model_dump_json()


def vase_run(tmp_path, monkeypatch, llm, **kw):
    """A cylinder drawn 200 x 400 px (radius 25 at height 100), through the whole pipeline."""
    from dotmesh import pipeline
    from dotmesh.espresso.client import Drawing

    svg = espresso_svg(("vase", "M412 144 H612 V544 H412 Z"))

    class FakeEspresso:
        async def draw(self, prompt, **k):
            return Drawing(prompt, svg, None, True, 0.0, "k", "call")

    monkeypatch.setattr(pipeline.EspressoClient, "shared", classmethod(lambda cls, s: FakeEspresso()))
    monkeypatch.setattr(pipeline, "get_llm", lambda s: llm)
    spec = ShapeSpec(object_phrase="a white ceramic cylinder vase", symmetry="axisymmetric",
                     bbox_mm={"W": 50, "D": 50, "H": 100}, layer_height_mm=2.0)
    return asyncio.run(pipeline.run("a vase", spec=spec, run_dir=tmp_path, **kw))


def test_pipeline_builds_a_gemini_variant_next_to_the_f13_solid(tmp_path, monkeypatch):
    llm = FakeLLM()
    res = vase_run(tmp_path, monkeypatch, llm, gemini_inputs=["front", "photo"])
    assert res["status"] == "ok"
    v = res["gemini_variant"]
    assert v["status"] == "done", v
    assert v["inputs"] == ["photo", "front"] and v["used"] == ["front"] and v["missing"] == ["photo"]
    assert llm.asked == [["F13 front drawing"]]  # only the pictures asked for, and the run has
    assert v["bbox_mm"] == {"W": pytest.approx(50, abs=0.2), "D": pytest.approx(50, abs=0.2), "H": 100}
    assert v["agreement"]["iou"] > 0.97  # the same cylinder both ways
    assert v["mesh"]["watertight"] and v["mesh"]["bodies"] == 1 and v["layer_count"] == 50
    vd = tmp_path / "variants" / v["id"]
    for f in ("variant.json", "request.json", "response.txt", "sections.json", "mesh.stl", "mesh.glb",
              "slices/manifest.json"):
        assert (vd / f).exists(), f
    assert gemini_route.list_variants(tmp_path) == [json.loads((vd / "variant.json").read_text())]
    assert (tmp_path / "plan.json").exists()
    assert "gemini_variant" not in json.loads((tmp_path / "result.json").read_text())


def test_a_failed_gemini_variant_leaves_the_run_alone(tmp_path, monkeypatch):
    res = vase_run(tmp_path, monkeypatch, FakeLLM(fail=True), gemini_inputs=[])
    assert res["status"] == "ok" and res["mesh"]["watertight"]
    v = res["gemini_variant"]
    assert v["status"] == "failed" and "quota" in v["message"] and v["inputs"] == []


def test_without_gemini_inputs_there_is_no_variant(tmp_path, monkeypatch):
    llm = FakeLLM()
    res = vase_run(tmp_path, monkeypatch, llm)
    assert "gemini_variant" not in res and not (tmp_path / "variants").exists() and not llm.asked


def test_reslicing_a_finished_run_uses_the_plan_not_the_drawn_size(tmp_path, monkeypatch):
    """A variant added later gets the planner's estimate: W and D in spec.json come from F13."""
    llm = FakeLLM()
    vase_run(tmp_path, monkeypatch, llm)
    plan = json.loads((tmp_path / "plan.json").read_text())
    spec = json.loads((tmp_path / "spec.json").read_text())
    spec["bbox_mm"]["W"] = spec["bbox_mm"]["D"] = 999  # as if F13 had drawn it far wider
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    seen = []

    async def sections_spy(spec, pictures, description=""):
        seen.append(spec.bbox_mm.W)
        return await FakeLLM.sections(llm, spec, pictures, description)

    llm.sections = sections_spy
    v = asyncio.run(gemini_route.run_variant(tmp_path, ["front"], llm=llm))
    assert v["status"] == "done" and seen == [plan["bbox_mm"]["W"]]
    (tmp_path / "plan.json").unlink()  # an older run: spec.json it is, and the note says so
    v = asyncio.run(gemini_route.run_variant(tmp_path, ["front"], llm=llm, variant_id="older"))
    assert seen[-1] == 999 and any("predates plan.json" in n for n in v["notes"])
