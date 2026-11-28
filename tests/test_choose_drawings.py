"""The run pauses after the drawings so the user picks the one each view is built from."""
import asyncio
import json

import pytest

from dotmesh import pipeline
from dotmesh.espresso.client import Drawing
from dotmesh.llm.gemini import Verdict
from dotmesh.spec import ShapeSpec
from test_geometry import espresso_svg

VASE = espresso_svg(("vase", "M412 144 H612 V544 H412 Z"))  # 1:2, like the spec


class FakeEspresso:
    def __init__(self):
        self.calls = 0

    async def draw(self, prompt, *, image=None, labels=False, **kw):
        self.calls += 1
        await asyncio.sleep(0.01)
        return Drawing(prompt, VASE, None, False, 0.0, "k", f"call-{self.calls}")


class FakeJudge:
    async def judge(self, png, spec, view, from_image=False):
        return Verdict(passed=True, view_shown=view, reason="ok")


def spec():
    return ShapeSpec(object_phrase="a blue glass vase", symmetry="axisymmetric",
                     bbox_mm={"W": 50, "D": 50, "H": 100}, layer_height_mm=1.0)


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(pipeline.EspressoClient, "shared", classmethod(lambda cls, s: FakeEspresso()))
    monkeypatch.setattr(pipeline, "get_llm", lambda s: FakeJudge())


async def wait_for_choice(run_dir):
    for _ in range(1000):
        if run_dir.name in pipeline._pending_choices:
            break
        await asyncio.sleep(0.01)
    st = json.loads((run_dir / "status.json").read_text())
    return st


def test_the_run_waits_for_a_pick_and_builds_from_it(tmp_path, fakes):
    async def scenario():
        task = asyncio.create_task(pipeline.run("", spec=spec(), run_dir=tmp_path, choose=True))
        st = await wait_for_choice(tmp_path)
        assert st["stage"] == "choose" and st["done"] is False
        ev = st["events"][-1]
        assert len(ev["offers"]["front"]) == 1 and ev["more"] == ["front"]  # one drawing per view first
        assert ev["auto"]["front"] == ev["offers"]["front"][0]["index"]  # the usable one is the default
        pipeline.request_more(tmp_path.name, "front")  # "draw another"
        for _ in range(1000):
            st = json.loads((tmp_path / "status.json").read_text())
            if st["stage"] == "choose" and len(st["events"][-1]["offers"]["front"]) == 2:
                break
            await asyncio.sleep(0.01)
        offers = st["events"][-1]["offers"]["front"]
        pick = offers[-1]["index"]  # not the default
        pipeline.submit_choice(tmp_path.name, {"front": pick})
        return await task, pick

    res, pick = asyncio.run(scenario())
    assert res["status"] == "ok", res["best_effort"]
    accepted = [c for c in res["candidates"]["front"] if c["accepted"]]
    assert [c["index"] for c in accepted] == [pick]
    assert res["views"]["front"]["svg"] == accepted[0]["svg"]
    assert res["mesh"]["watertight"]
    calls = [json.loads(line) for line in (tmp_path / "candidates.jsonl").read_text().splitlines()]
    assert any(c.get("event") == "accepted" and c.get("chosen_by") == "user" for c in calls)


def test_picks_are_checked_against_what_was_offered(tmp_path, fakes):
    async def scenario():
        task = asyncio.create_task(pipeline.run("", spec=spec(), run_dir=tmp_path, choose=True))
        st = await wait_for_choice(tmp_path)
        offers = st["events"][-1]["offers"]["front"]
        with pytest.raises(ValueError, match="front"):
            pipeline.submit_choice(tmp_path.name, {})  # a view left out
        with pytest.raises(ValueError):
            pipeline.submit_choice(tmp_path.name, {"front": 99})  # not a drawing on offer
        with pytest.raises(ValueError):
            pipeline.submit_choice(tmp_path.name, {"front": offers[0]["index"], "side": 0})  # not a view here
        with pytest.raises(KeyError):
            pipeline.submit_choice("no-such-run", {"front": 0})
        pipeline.submit_choice(tmp_path.name, {"front": offers[0]["index"]})
        return await task

    res = asyncio.run(scenario())
    assert res["status"] == "ok"
    assert pipeline._pending_choices == {}  # the run is no longer waiting
