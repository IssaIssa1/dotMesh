"""Gemini as planner (spec) and judge (visual gate G5)."""
from __future__ import annotations

import json

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from ..config import Settings
from ..espresso.reference_image import ReferenceImage
from ..geometry.sections import SectionStack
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

    async def _generate(self, model: str, system: str, contents: list) -> str:
        resp = await self._client.aio.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system,
                                               response_mime_type="application/json"),
        )
        return resp.text or ""

    async def plan(self, description: str, constraints: str = "none",
                   previous: ShapeSpec | None = None, critic: str = "none",
                   image: ReferenceImage | None = None) -> ShapeSpec | Question:
        user = prompts.PLANNER_USER.format(
            description=description or "(none: name the object from the photo)",
            photo="attached (the user's own object)" if image else "none",
            constraints=constraints or "none",
            previous=previous.model_dump_json() if previous else "none", critic=critic or "none")
        head: list = [types.Part.from_bytes(data=image.data, mime_type=image.mime)] if image else []
        contents: list = head + [user]
        last_err = ""
        for _ in range(2):
            text = await self._generate(self._s.gemini_planner_model, prompts.PLANNER, contents)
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
        if from_image and spec.appendage and view == "front":
            # traced from the user's photo, which may show the appendage on the left; the
            # hull mirrors a front view drawn facing the wrong way
            ask += "\nThis drawing is traced from the user's photo: the appendage may stick out to the left or the right."
        text = await self._generate(self._s.gemini_judge_model, prompts.JUDGE,
                                    [types.Part.from_bytes(data=png, mime_type="image/png"), ask])
        try:
            d = _json(text)
            return Verdict(passed=bool(d.get("pass")), view_shown=str(d.get("view_shown", "")),
                           object_matches=bool(d.get("object_matches", True)),
                           problems=[str(p) for p in d.get("problems", [])], reason=str(d.get("reason", "")))
        except ValueError:
            return Verdict(passed=False, reason=f"judge reply was not JSON: {text[:200]}")


    async def sections(self, spec: ShapeSpec, pictures: list[tuple[str, bytes, str]],
                       description: str = "") -> tuple[SectionStack, str]:
        """The Gemini route: the object as horizontal cross-sections, from the pictures given
        (label, bytes, mime), each introduced by its label. Returns the stack and the raw reply."""
        b = spec.bbox_mm
        it = spec.interior
        user = prompts.SLICER_USER.format(
            object_phrase=spec.object_phrase, description=description or "(none)", H=round(b.H, 2),
            W=round(b.W, 2), D=round(b.D, 2), symmetry=spec.symmetry,
            mirror=f" (mirror plane {'X' if spec.mirror_axis == 'x' else 'Y'} = 0)" if spec.mirror_axis else "",
            interior=it.type if it.type == "solid" else
            f"hollow, wall {it.wall_mm} mm, open top {it.open_top}, open bottom {it.open_bottom}",
            pictures=", ".join(label for label, _, _ in pictures) or "none")
        contents: list = []
        for label, data, mime in pictures:
            contents += [f"Picture: {label}", types.Part.from_bytes(data=data, mime_type=mime)]
        contents.append(user)
        last_err, text = "", ""
        for _ in range(2):
            text = await self._generate(self._s.gemini_slicer_model, prompts.SLICER, contents)
            try:
                return SectionStack(**_json(text)), text
            except (ValueError, ValidationError) as e:
                last_err = str(e)[:800]
                contents = contents + [text, f"That JSON was invalid: {last_err}. Return the corrected JSON only."]
        raise RuntimeError(f"Gemini returned invalid sections twice: {last_err}")


def get_llm(settings: Settings) -> GeminiLLM:
    if settings.llm_provider == "gemini":
        return GeminiLLM(settings)
    raise NotImplementedError(
        f"LLM_PROVIDER={settings.llm_provider!r} is not implemented yet; set LLM_PROVIDER=gemini")
