"""The run as a whole, with Espresso and Gemini faked: which drawings are asked for, in what
order, which are used, and what happens when views are missing or disagree."""
import asyncio
import json

import pytest

from dotmesh.spec import ShapeSpec
from test_geometry import espresso_svg
from test_hull import view_of
from test_reference_image import photo

# a 60 x 40 x 30 mm box with a step cut out of its front-top corner, as Espresso-style SVGs:
# 5 px per mm, front/side y_px = 500 - 5z, top y_px = 344 - 5y, x_px = 512 + 5x
FRONT = espresso_svg(("body", "M362 500 V350 H587 V400 H662 V500 Z"))        # step on the right
SIDE = espresso_svg(("body", "M412 500 V350 H612 V500 Z"))                     # 40 x 30
TOP = espresso_svg(("body", "M362 244 H662 V444 H362 Z"))                      # 60 x 40
STOOL_34 = espresso_svg(("seat", "M362 360 H662 V400 H362 Z"), ("legs", "M380 400 H640 V500 H380 Z"))


def box_spec(**kw):
    return ShapeSpec(**{"object_phrase": "a wooden step box", "symmetry": "free",
                        "bbox_mm": {"W": 60, "D": 40, "H": 30}, "layer_height_mm": 1.0, **kw})


class Fakes:
    """Espresso answers from `svgs` by the view a prompt asks for (photos: `photo_svg`); the
    judge passes unless `shows` says a view's drawings show something else."""

    def __init__(self, monkeypatch, svgs, shows=None, photo_svg=None, judge_error=False):
        from dotmesh import pipeline
        from dotmesh.espresso.client import Drawing
        from dotmesh.llm.gemini import Verdict
        self.calls, self.judged = [], []
        fakes = self

        class Esp:
            async def draw(self, prompt, *, image=None, labels=False, tag="", **kw):
                view = "photo" if image is not None and not labels else view_of(prompt)
                fakes.calls.append((tag or view, image))
                await asyncio.sleep(0.01)
                svg = photo_svg if view == "photo" else svgs.get(view, svgs.get("front"))
                return Drawing(prompt, svg, None, False, 0.0, "k", f"call-{len(fakes.calls)}")

        class Judge:
            trace_dir = None

            async def judge(self, png, spec, view, from_image=False):
                fakes.judged.append(view)
                if judge_error:
                    raise RuntimeError("gemini is down")
                shown = (shows or {}).get(view, view)
                return Verdict(passed=shown == view, view_shown=shown, reason="ok" if shown == view else f"shows {shown}")

        monkeypatch.setattr(pipeline.EspressoClient, "shared", classmethod(lambda cls, s: Esp()))
        monkeypatch.setattr(pipeline, "get_llm", lambda s: Judge())
        self.pipeline = pipeline

    def run(self, tmp_path, spec, **kw):
        return asyncio.run(self.pipeline.run("a box", spec=spec, run_dir=tmp_path, **kw))


def test_each_view_is_drawn_once_when_the_first_drawing_is_usable(tmp_path, monkeypatch):
    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP, "reference": TOP})
    res = f.run(tmp_path, box_spec())
    assert res["status"] == "ok", res["best_effort"]
    drawn = [t for t, _ in f.calls if "wording" in t]
    assert sorted(drawn) == ["front · wording 1", "side · wording 1", "top · wording 1"]
    assert res["volume"]["cross_view"]["pass"]


def test_the_command_line_does_not_draw_the_viewer_picture(tmp_path, monkeypatch):
    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP})
    f.run(tmp_path, box_spec(), reference=False)
    assert not any("reference" in t or t == "reference" for t, _ in f.calls)


def test_a_drawing_outside_the_soft_limits_is_still_checked_and_used(tmp_path, monkeypatch):
    """The planner's sizes are estimates: proportions 1.5x off are reported, not refused,
    and the visual check sees the drawing either way."""
    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP})
    spec = box_spec(bbox_mm={"W": 60, "D": 40, "H": 45})  # front planned 1.33, drawn 2.0
    res = f.run(tmp_path, spec, reference=False)
    assert f.judged.count("front") == 1 and "front" in res["views"]
    assert any("front view: wording 1 used; outside the soft limits of G6_aspect" in n for n in res["notes"])


def test_a_view_that_is_never_usable_is_stood_in_for(tmp_path, monkeypatch):
    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP}, shows={"top": "three-quarter"})
    res = f.run(tmp_path, box_spec(), reference=False)
    assert res["status"] == "best_effort" and res["stood_in"] == ["top"]
    assert [t for t, _ in f.calls if t.startswith("top")] == ["top · wording 1", "top · wording 2"]
    assert any("top view: no usable drawing (the drawings show: three-quarter, three-quarter)" in n
               for n in res["best_effort"])
    assert res["mesh"]["watertight"] and res["mesh"]["bodies"] == 1


def test_two_unusable_views_stop_the_run_and_ask_for_photos(tmp_path, monkeypatch):
    """Live stool: every front and side drawing was a three-quarter view. A solid from them
    was garbage; the run now stops and says what would help."""
    from dotmesh.pipeline import ViewsUnavailable
    f = Fakes(monkeypatch, {"front": STOOL_34, "side": STOOL_34, "top": TOP},
              shows={"front": "three-quarter", "side": "three-quarter"})
    with pytest.raises(ViewsUnavailable) as e:
        f.run(tmp_path, box_spec(object_phrase="a blue stool"))
    msg = str(e.value)
    assert e.value.missing == ["front", "side"]
    assert "front: the drawings show three-quarter, three-quarter" in msg
    assert "photo of the front taken level, from the front; the side taken level, from the right side" in msg
    res = json.loads((tmp_path / "result.json").read_text())
    assert res["status"] == "failed" and res["missing_views"] == ["front", "side"]
    assert json.loads((tmp_path / "status.json").read_text())["stage"] == "error"
    assert not (tmp_path / "mesh.stl").exists()


def test_the_same_picture_for_two_views_is_left_out(tmp_path, monkeypatch):
    """Live engine: the 'side' was the front drawn again, and the visual check passed it.
    The cross-view check catches it; the one further from the plan is stood in for."""
    f = Fakes(monkeypatch, {"front": FRONT, "side": FRONT, "top": TOP})
    res = f.run(tmp_path, box_spec(), reference=False)
    assert res["status"] == "best_effort" and res["stood_in"] == ["side"]
    cv = res["volume"]["cross_view"]
    assert not cv["pass"] and cv["overlap"]["front-side"] == 1.0 and cv["suspect"] == "side"
    assert any(n.startswith("side view left out: it is the same picture as the front view") for n in res["best_effort"])
    assert res["candidates"]["side"][0]["accepted"] is False


def test_an_appendage_object_cannot_do_without_its_top(tmp_path, monkeypatch):
    from dotmesh.pipeline import ViewsUnavailable
    f = Fakes(monkeypatch, {"front": FRONT, "top": TOP}, shows={"top": "front"})
    spec = ShapeSpec(object_phrase="a mug", symmetry="mirror", appendage="handle",
                     bbox_mm={"W": 60, "D": 40, "H": 30}, layer_height_mm=1.0)
    with pytest.raises(ViewsUnavailable, match="usable top view"):
        f.run(tmp_path, spec, reference=False)


def test_spec_json_stays_the_plan(tmp_path, monkeypatch):
    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP})
    spec = box_spec(bbox_mm={"W": 50, "D": 45, "H": 30})
    res = f.run(tmp_path, spec, reference=False)
    saved = json.loads((tmp_path / "spec.json").read_text())
    assert saved["bbox_mm"] == {"W": 50, "D": 45, "H": 30} == res["planned_bbox_mm"]
    assert res["spec"]["bbox_mm"]["W"] == pytest.approx(60, abs=0.5)  # built from the drawings
    assert "planned 50.0 x 45.0 x 30.0 mm" in (tmp_path / "report.md").read_text()


def test_a_broken_mesh_is_not_reported_ok(tmp_path, monkeypatch):
    from dotmesh.geometry import export
    real = export.export

    def leaky(m, d):
        out = real(m, d)
        return {**out, "watertight": False}

    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP})
    monkeypatch.setattr(f.pipeline.export, "export", leaky)
    res = f.run(tmp_path, box_spec(), reference=False)
    assert res["status"] == "best_effort"
    assert any(n.startswith("the mesh is not one closed body") for n in res["best_effort"])


def test_the_visual_check_being_down_does_not_stop_the_run(tmp_path, monkeypatch):
    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP}, judge_error=True)
    res = f.run(tmp_path, box_spec(), reference=False)
    assert res["status"] == "best_effort" and set(res["views"]) == {"front", "side", "top"}
    assert sum("used unchecked" in n for n in res["best_effort"]) == 3


def test_the_photo_goes_first_and_alone(tmp_path, monkeypatch):
    """Before, a drawing from words ran beside the photo and won if it came back first."""
    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP}, photo_svg=FRONT)
    res = f.run(tmp_path, box_spec(reference_view="front"), image=photo(), reference=False)
    front_calls = [t for t, _ in f.calls if t.startswith("front")]
    assert front_calls == ["front · from your photo"]
    assert res["views"]["front"]["from_image"] is True


def test_each_photo_is_traced_for_the_view_it_shows(tmp_path, monkeypatch):
    """Espresso cannot draw some views at all (the mouse's front, the stool level from the
    side); a straight-on photo of that side is drawn from its own viewpoint."""
    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP}, photo_svg=SIDE)
    res = f.run(tmp_path, box_spec(), images=[photo(), photo(300, 400)], image_views=[None, "side"],
                reference=False)
    assert res["spec"]["photo_views"] == [None, "side"]
    assert [t for t, _ in f.calls if t.startswith("side")] == ["side · from your photo"]
    assert res["views"]["side"]["from_image"] and not res["views"]["front"]["from_image"]
    assert res["reference_images"] == ["reference_image.jpg", "reference_image_2.jpg"]
    assert (tmp_path / "reference_image_2.jpg").exists()
    report = (tmp_path / "report.md").read_text()
    assert "reference_image_2.jpg), traced for the side view" in report
    assert "reference_image.jpg), used for the plan only" in report


def test_two_photos_of_one_side_use_the_first(tmp_path, monkeypatch):
    f = Fakes(monkeypatch, {"front": FRONT, "side": SIDE, "top": TOP}, photo_svg=SIDE)
    res = f.run(tmp_path, box_spec(), images=[photo(), photo(300, 400)], image_views=["side", "side"],
                reference=False)
    assert res["spec"]["photo_views"] == ["side", None]


def test_gemini_calls_are_logged_with_their_time(tmp_path, monkeypatch):
    from dataclasses import replace

    from dotmesh.config import get_settings
    from dotmesh.llm.gemini import GeminiLLM
    llm = GeminiLLM(replace(get_settings(), gemini_api_key="test"))
    llm.trace_dir = tmp_path

    class Resp:
        text = '{"pass": true, "view_shown": "front", "reason": "ok"}'

    async def ok(**kw):
        return Resp()

    async def down(**kw):
        raise RuntimeError("quota")

    monkeypatch.setattr(llm._client.aio.models, "generate_content", ok)
    asyncio.run(llm.judge(b"png", box_spec(), "front"))
    monkeypatch.setattr(llm._client.aio.models, "generate_content", down)
    with pytest.raises(RuntimeError):
        asyncio.run(llm.judge(b"png", box_spec(), "side"))
    recs = [json.loads(line) for line in (tmp_path / "llm.jsonl").read_text().splitlines()]
    assert [(r["kind"], r["view"], r["ok"]) for r in recs] == [("judge", "front", True), ("judge", "side", False)]
    assert all("secs" in r for r in recs) and "quota" in recs[1]["error"]
