"""Gemini as planner (spec) and judge (visual gate G5)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from ..config import Settings
from ..espresso.reference_image import ReferenceImage
from ..spec import Question, ShapeSpec
from . import prompts


class Verdict(BaseModel):
    passed: bool
    view_shown: str = ""
    object_matches: bool = True
    problems: list[str] = []
    reason: str = ""


def _json(text: str) -> dict:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    return json.loads(t[t.find("{"): t.rfind("}") + 1])


class GeminiLLM:
    def __init__(self, settings: Settings):
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        self._s = settings
        # preview models (gemini-3.1-pro-preview) are served on v1beta only
        self._client = genai.Client(api_key=settings.gemini_api_key,
                                    http_options=types.HttpOptions(api_version="v1beta"))
        # a run sets this; every call is then logged to <run>/llm.jsonl with its time (the
        # visual check takes 10-18 s per drawing whatever the settings: probed 2026-11-28,
        # thinking level "low" is no faster, "minimal" is refused, a smaller image no faster)
        self.trace_dir: Path | None = None

    async def _generate(self, model: str, system: str, contents: list, kind: str = "", **tag) -> str:
        t0 = time.monotonic()
        rec = {"kind": kind, "model": model, **tag}
        try:
            resp = await self._client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=system,
                                                   response_mime_type="application/json"),
            )
            rec["ok"] = True
            return resp.text or ""
        except Exception as e:
            rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            raise
        finally:
            if self.trace_dir is not None:
                rec = {"ts": round(time.time(), 3), "secs": round(time.monotonic() - t0, 2), **rec}
                with open(self.trace_dir / "llm.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")

    async def plan(self, description: str, constraints: str = "none",
                   previous: ShapeSpec | None = None, critic: str = "none",
                   image: ReferenceImage | None = None, images: list[ReferenceImage] | None = None,
                   labels: list[str | None] | None = None) -> ShapeSpec | Question:
        """`images`: the user's photos in order (`image` is one photo); `labels`: the view the
        user said each one shows, or None."""
        images = list(images or ([image] if image else []))
        if not images:
            photo = "none"
        else:
            photo = (f"{len(images)} attached (the user's own object), in this order"
                     if len(images) > 1 else "attached (the user's own object)")
            said = [f"photo {i + 1}: {v}" for i, v in enumerate(labels or []) if v]
            if said:
                photo += "; the user says " + ", ".join(said) + " (use these in photo_views)"
        user = prompts.PLANNER_USER.format(
            description=description or "(none: name the object from the photo)",
            photo=photo, constraints=constraints or "none",
            previous=previous.model_dump_json() if previous else "none", critic=critic or "none")
        head: list = [types.Part.from_bytes(data=im.data, mime_type=im.mime) for im in images]
        contents: list = head + [user]
        last_err = ""
        for _ in range(2):
            text = await self._generate(self._s.gemini_planner_model, prompts.PLANNER, contents, kind="plan")
            try:
                data = _json(text)
                if "question" in data and "object_phrase" not in data:
                    return Question(**data)
                return ShapeSpec(**data)
            except (ValueError, ValidationError) as e:
                last_err = str(e)[:800]
                contents = head + [user, text, f"That JSON was invalid: {last_err}. Return the corrected JSON only."]
        raise RuntimeError(f"planner returned invalid JSON twice: {last_err}")

    async def judge(self, png: bytes, spec: ShapeSpec, view: str, from_image: bool = False) -> Verdict:
        ask = (f"Requested object: {spec.object_phrase}\nRequested view: {view}\n"
               f"Appendage: {spec.appendage or 'none'}")
        if spec.second_appendage:
            ask += f"\nSecond appendage (pointing the other way): {spec.second_appendage}"
        if from_image and spec.appendage and view == "front":
            # traced from the user's photo, which may show the appendage on the left; the
            # hull mirrors a front view drawn facing the wrong way
            ask += "\nThis drawing is traced from the user's photo: the appendage may stick out to the left or the right."
        text = await self._generate(self._s.gemini_judge_model, prompts.JUDGE,
                                    [types.Part.from_bytes(data=png, mime_type="image/png"), ask],
                                    kind="judge", view=view)
        try:
            d = _json(text)
            return Verdict(passed=bool(d.get("pass")), view_shown=str(d.get("view_shown", "")),
                           object_matches=bool(d.get("object_matches", True)),
                           problems=[str(p) for p in d.get("problems", [])], reason=str(d.get("reason", "")))
        except ValueError:
            return Verdict(passed=False, reason=f"judge reply was not JSON: {text[:200]}")


def get_llm(settings: Settings) -> GeminiLLM:
    if settings.llm_provider == "gemini":
        return GeminiLLM(settings)
    raise NotImplementedError(
        f"LLM_PROVIDER={settings.llm_provider!r} is not implemented yet; set LLM_PROVIDER=gemini")
