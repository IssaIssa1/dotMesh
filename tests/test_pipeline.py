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
    # spec.json stays the plan; the built size is in result.json
    assert json.loads((tmp_path / "spec.json").read_text())["bbox_mm"] == res["planned_bbox_mm"]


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
