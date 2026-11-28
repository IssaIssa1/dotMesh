"""Generated views: the user's photo -> one straight-on picture per view the solid needs.

Espresso draws a picture from the picture's own viewpoint and ignores view words, so a photo
can stand in for one view at most. A Gemini image model redraws the photographed object
from each needed viewpoint (level front elevation, plan from above, ...) on white; Espresso
then traces each generated picture, and every view comes from the user's own object.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from google import genai
from google.genai import types

from ..config import Settings
from ..espresso import reference_image
from ..espresso.reference_image import ReferenceImage
from ..spec import ShapeSpec

_VIEW = {
    "front": ("a front elevation: orthographic, camera level with the middle of the object and looking "
              "straight at it, no perspective, no top surface visible"),
    "side": ("a side elevation seen from the right: orthographic, camera level with the middle of the "
             "object and looking straight at it, no perspective, no top surface visible"),
    "top": "a plan view: orthographic, camera directly above the object looking straight down",
}

_TAIL = ("Keep its exact shape and proportions. Only the object, centred, the whole object in frame "
         "with a margin, on a pure white background, no shadow, no table, no text.")


def view_prompt(spec: ShapeSpec, view: str) -> str:
    """Same orientation rules as the Espresso word templates: the appendage is on +X."""
    a = spec.appendage
    turn = ""
    if a and view == "front":
        turn = f" The {a} sticks out to the right, fully in profile."
    elif a and view == "side":
        turn = f" The {a} points straight toward the camera."
    elif a and view == "top":
        turn = f" The {a} points to the right."
    return f"Show this exact object ({spec.object_phrase}) in {_VIEW[view]}.{turn} {_TAIL}"


class ViewGenerator:
    def __init__(self, settings: Settings):
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        self._model = settings.gemini_image_model
        self._client = genai.Client(api_key=settings.gemini_api_key,
                                    http_options=types.HttpOptions(api_version="v1beta"))

    async def generate(self, image: ReferenceImage, spec: ShapeSpec, view: str,
                       out_dir: Path | None = None, attempts: int = 2) -> ReferenceImage:
        prompt = view_prompt(spec, view)
        photo = types.Part.from_bytes(data=image.data, mime_type=image.mime)
        last = ""
        for _ in range(attempts):
            try:
                resp = await self._client.aio.models.generate_content(
                    model=self._model, contents=[photo, prompt],
                    config=types.GenerateContentConfig(response_modalities=["IMAGE"]))
            except Exception as e:  # noqa: BLE001 - network / quota: try once more
                last = f"{type(e).__name__}: {e}"[:300]
                await asyncio.sleep(2)
                continue
            parts = (resp.candidates[0].content.parts if resp.candidates and resp.candidates[0].content else []) or []
            data = next((p.inline_data.data for p in parts if p.inline_data and p.inline_data.data), None)
            if not data:
                last = f"no image in the reply: {(resp.text or '')[:200]}"
                continue
            img = reference_image.load(data)  # normalised as any upload: JPEG on white, <= 5 MB
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{view}.jpg").write_bytes(img.data)
                (out_dir / f"{view}.txt").write_text(prompt + "\n")
            return img
        raise RuntimeError(f"{self._model} could not generate the {view} view: {last}")
