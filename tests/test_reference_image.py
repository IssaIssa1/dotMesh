"""Reference image: normalising the picture, the request Espresso gets, the planner, and a
whole run that traces one view from the photo, all offline."""
import asyncio
import base64
import io
import json
from dataclasses import replace

import httpx2 as httpx
import numpy as np
import openai
import pytest
from openai.types.chat import ChatCompletion
from PIL import Image

from dotmesh.config import get_settings
from dotmesh.espresso import reference_image as ri
from dotmesh.espresso.client import EspressoClient, ImageRejected
from dotmesh.spec import ShapeSpec
from test_geometry import espresso_svg


def png_bytes(im: Image.Image, fmt="PNG", **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def photo(w=400, h=300) -> ri.ReferenceImage:
    return ri.load(png_bytes(Image.new("RGB", (w, h), (120, 130, 140))))


# ---------- normalising ----------

def test_transparent_png_becomes_jpeg_on_white():
    im = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    im.paste((200, 0, 0, 255), (50, 25, 150, 75))
    ref = ri.load(png_bytes(im))
    assert ref.mime == "image/jpeg" and (ref.width, ref.height) == (200, 100)
    out = np.asarray(Image.open(io.BytesIO(ref.data)).convert("RGB")).astype(int)
    assert (out[5, 5] > 245).all()  # background white, not black
    assert out[50, 100, 0] > 180 and out[50, 100, 1] < 60  # the object kept


def test_large_photo_is_downscaled_under_the_limit():
    rng = np.random.default_rng(0)  # noise: the worst case for JPEG size
    raw = png_bytes(Image.fromarray(rng.integers(0, 255, (3000, 4000, 3), dtype=np.uint8)), "JPEG", quality=95)
    assert len(raw) > ri.MAX_BYTES  # too big to send as it is
    ref = ri.load(raw)
    assert max(ref.width, ref.height) == ri.LONG_SIDE and ref.width / ref.height == pytest.approx(4 / 3, abs=0.01)
    assert len(ref.data) <= ri.MAX_BYTES


def test_exif_rotation_is_applied():
    im = Image.new("RGB", (300, 100), "white")
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, shown rotated 90 degrees
    ref = ri.load(png_bytes(im, "JPEG", exif=exif))
    assert (ref.width, ref.height) == (100, 300)


@pytest.mark.parametrize("raw, words", [
    (b"", "empty"),
    (b"not a picture at all", "not a picture"),
    (png_bytes(Image.new("RGB", (10, 10))), "too small"),
])
def test_unusable_pictures_say_why(raw, words):
    with pytest.raises(ri.BadImage, match=words):
        ri.load(raw)


def test_data_url_round_trip_and_links_refused():
    raw = png_bytes(Image.new("RGB", (64, 64), "red"))
    ref = ri.from_data_url("data:image/png;base64," + base64.b64encode(raw).decode())
    assert ref.mime == "image/jpeg" and ref.data_url().startswith("data:image/jpeg;base64,/9j/")
    assert ri.from_data_url(base64.b64encode(raw).decode()).sha == ref.sha  # bare base64 too
    with pytest.raises(ri.BadImage, match="link"):
        ri.from_data_url("https://example.com/can.jpg")
    with pytest.raises(ri.BadImage, match="base64"):
        ri.from_data_url("data:image/png;base64,***")


# ---------- the request ----------

def completion(svg="<svg/>") -> ChatCompletion:
    return ChatCompletion.model_validate({
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "espresso",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": svg}}]})


@pytest.fixture
def esp(tmp_path):
    s = replace(get_settings(), espresso_api_key="test-key", espresso_cache_dir=tmp_path / "cache")
    return EspressoClient(s)


def test_image_goes_in_the_user_message_and_never_in_the_log(esp, tmp_path, monkeypatch):
    sent = []

    async def create(**kw):
        sent.append(kw)
        return completion()

    monkeypatch.setattr(esp._client.chat.completions, "create", create)
    ref = photo()
    d = asyncio.run(esp.draw("my watering can", image=ref, labels=True, run_dir=tmp_path, tag="t"))
    content = sent[0]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "my watering can"}
    assert content[1]["type"] == "image_url" and content[1]["image_url"]["url"] == ref.data_url()
    assert sent[0]["extra_body"]["labels"] is True

    log = (tmp_path / "calls.jsonl").read_text()
    assert ref.data_url()[30:90] not in log and ref.sha in log
    start = json.loads(log.splitlines()[0])
    assert start["request"]["messages"][0]["content"][1]["image_url"]["url"].startswith("<image/jpeg:")

    # cached per picture: the same words with another picture are a new call
    assert asyncio.run(esp.draw("my watering can", image=ref, labels=True)).cached
    asyncio.run(esp.draw("my watering can", image=photo(300, 400), labels=True))
    assert len(sent) == 2 and d.key != EspressoClient.cache_key("my watering can", False, True)


def test_picture_alone_and_text_keys_unchanged(esp, monkeypatch):
    sent = []

    async def create(**kw):
        sent.append(kw)
        return completion()

    monkeypatch.setattr(esp._client.chat.completions, "create", create)
    asyncio.run(esp.draw("", image=photo()))
    assert [p["type"] for p in sent[0]["messages"][0]["content"]] == ["image_url"]
    asyncio.run(esp.draw("a vase"))
    assert sent[1]["messages"][0]["content"] == "a vase"
    # text-only keys are what they were before images, so the disk cache stays valid
    import hashlib
    old = hashlib.sha256(json.dumps({"p": "a vase", "photo": False, "labels": False}, sort_keys=True)
                         .encode()).hexdigest()[:20]
    assert EspressoClient.cache_key("a vase", False, False) == old


def test_400_on_a_picture_is_image_rejected(esp, monkeypatch):
    async def create(**kw):
        req = httpx.Request("POST", "https://espresso.test/v1/chat/completions")
        raise openai.BadRequestError("the picture can't be read",
                                     response=httpx.Response(400, request=req), body=None)

    monkeypatch.setattr(esp._client.chat.completions, "create", create)
    with pytest.raises(ImageRejected):
        asyncio.run(esp.draw("x", image=photo()))


# ---------- spec and planner ----------

def spec_dict(**kw):
    d = dict(object_phrase="a blue glass vase", symmetry="axisymmetric",
             bbox_mm={"W": 50, "D": 50, "H": 100}, layer_height_mm=1.0)
    return {**d, **kw}


@pytest.mark.parametrize("sym, given, expected", [
    ("axisymmetric", "front", "front"),
    ("axisymmetric", "side", "front"),  # round: the side is the front
    ("axisymmetric", "top", None),
    ("prismatic", "top", "top"),
    ("prismatic", "front", None),
    ("mirror", "side", "side"),
])
def test_reference_view_is_a_view_that_is_drawn(sym, given, expected):
    assert ShapeSpec(**spec_dict(symmetry=sym, reference_view=given)).reference_view == expected


def test_mug_side_photo_is_not_used_when_the_side_is_derived():
    s = ShapeSpec(**spec_dict(symmetry="mirror", appendage="handle", reference_view="side"))
    assert s.views == ["front", "top"] and s.reference_view is None


def test_planner_sees_the_photo(monkeypatch):
    from google.genai import types

    from dotmesh.llm.gemini import GeminiLLM
    llm = GeminiLLM(replace(get_settings(), gemini_api_key="test"))
    seen = []

    async def generate(model, system, contents, **kw):
        seen.append(contents)
        return json.dumps(spec_dict(reference_view="side", size_source="estimate"))

    monkeypatch.setattr(llm, "_generate", generate)
    ref = photo()
    spec = asyncio.run(llm.plan("", image=ref))
    assert spec.reference_view == "front"
    part, user = seen[0]
    assert isinstance(part, types.Part) and part.inline_data.data == ref.data
    assert "Reference photos: attached" in user and "name the object from the photo" in user
    asyncio.run(llm.plan("a vase"))
    assert seen[1][0].startswith("Object request: a vase\nReference photos: none")


# ---------- a whole run ----------

def run_with_photo(tmp_path, monkeypatch, photo_svg):
    from dotmesh import pipeline
    from dotmesh.espresso.client import Drawing
    from dotmesh.llm.gemini import Verdict

    vase = espresso_svg(("vase", "M412 144 H612 V544 H412 Z"))  # 1:2, like the spec
    calls, judged = [], []

    class FakeEspresso:
        async def draw(self, prompt, *, image=None, labels=False, **kw):
            calls.append({"prompt": prompt, "image": image, "labels": labels})
            if image is None:
                await asyncio.sleep(0.05)  # the photo comes back first, as it does live
            return Drawing(prompt, photo_svg if image is not None and not labels else vase,
                           None, False, 0.0, "k", f"call-{len(calls)}")

    class FakeJudge:
        async def judge(self, png, spec, view, from_image=False):
            judged.append(from_image)
            return Verdict(passed=True, view_shown=view, reason="ok")

    class FakeViews:  # the image model: hands the photo back as the "generated" view
        def __init__(self, settings):
            pass

        async def generate(self, image, spec, view, out_dir=None):
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{view}.jpg").write_bytes(image.data)
            return image

    monkeypatch.setattr(pipeline.EspressoClient, "shared", classmethod(lambda cls, s: FakeEspresso()))
    monkeypatch.setattr(pipeline, "get_llm", lambda s: FakeJudge())
    monkeypatch.setattr(pipeline, "ViewGenerator", FakeViews)
    spec = ShapeSpec(**spec_dict(reference_view="front"))
    res = asyncio.run(pipeline.run("", spec=spec, run_dir=tmp_path, image=photo()))
    return res, calls, judged


def test_run_traces_the_view_generated_from_the_photo(tmp_path, monkeypatch):
    photo_svg = espresso_svg(("vase", "M432 164 H592 V484 H432 Z"))  # also 1:2
    res, calls, judged = run_with_photo(tmp_path, monkeypatch, photo_svg)

    assert res["status"] == "ok", res["best_effort"]
    assert res["description"] == "a blue glass vase"  # photo only: named by the planner
    assert res["views"]["front"]["from_image"] is True and judged[0] is True
    first = res["candidates"]["front"][0]
    assert first["label"] == "the generated view" and first["accepted"]
    assert res["generated_views"] == {"front": "generated/front.jpg"}
    assert res["reference_image"] == "reference_image.jpg" and (tmp_path / "reference_image.jpg").exists()
    # the viewer picture is the labelled drawing of the photo, not the isometric text one
    ref_calls = [c for c in calls if c["labels"]]
    assert len(ref_calls) == 1 and ref_calls[0]["image"] is not None
    assert res["reference"] == "views/reference.svg"
    assert "traced for the front view" in (tmp_path / "report.md").read_text()
    assert res["mesh"]["watertight"]


def test_photo_drawing_that_fails_a_gate_falls_back_to_words(tmp_path, monkeypatch):
    wide = espresso_svg(("vase", "M112 300 H912 V400 H112 Z"))  # 8:1, fails G6 proportions
    res, calls, _ = run_with_photo(tmp_path, monkeypatch, wide)

    assert res["status"] == "ok", res["best_effort"]
    assert res["views"]["front"]["from_image"] is False
    photo_cand, words_cand = res["candidates"]["front"]
    assert photo_cand["from_image"] and not photo_cand["gates"]["G6_aspect"]["pass"]
    assert words_cand["label"] == "wording 1" and words_cand["accepted"]
    assert "used for the plan only" in (tmp_path / "report.md").read_text()


def test_iphone_heic_photo_is_read():
    """iPhones save HEIC, which Pillow alone cannot open (pillow-heif reads it)."""
    raw = png_bytes(Image.new("RGB", (4032, 3024), (30, 120, 200)), "HEIF")
    assert raw[4:12] == b"ftypheic"
    ref = ri.load(raw)
    assert ref.mime == "image/jpeg" and (ref.width, ref.height) == (1600, 1200)
    # a browser that cannot place the file sends it untyped
    untyped = "data:application/octet-stream;base64," + base64.b64encode(raw).decode()
    assert ri.from_data_url(untyped).mime == "image/jpeg"


# ---------- the web endpoint ----------

def test_generate_refuses_bad_pictures_before_starting():
    from fastapi.testclient import TestClient

    from dotmesh.server import app
    c = TestClient(app)
    r = c.post("/api/generate", json={"description": "", "image": "data:image/png;base64,aGVsbG8="})
    assert r.status_code == 400 and "reference photo" in r.json()["detail"]
    assert c.post("/api/generate", json={"description": " "}).status_code == 422


def test_photo_endpoint_converts_what_the_browser_cannot_open():
    """Chrome and Firefox cannot decode HEIC, so the page sends the file here for a JPEG."""
    from fastapi.testclient import TestClient

    from dotmesh.server import app
    c = TestClient(app)
    heic = png_bytes(Image.new("RGB", (3000, 2000), (200, 60, 40)), "HEIF")
    r = c.post("/api/photo", json={"image": "data:image/heic;base64," + base64.b64encode(heic).decode()})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["image"].startswith("data:image/jpeg;base64,/9j/") and (body["width"], body["height"]) == (1600, 1067)
    bad = c.post("/api/photo", json={"image": "data:image/heic;base64,aGVsbG8="})
    assert bad.status_code == 400 and "reference photo" in bad.json()["detail"]
