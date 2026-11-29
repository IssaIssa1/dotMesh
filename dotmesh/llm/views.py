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

_LEVEL = "orthographic, camera level with the middle of the object and looking straight at it, " \
         "no perspective, no top surface visible"
# Views and the view cube's faces. "side" is the right face.
_VIEW = {
    "front": f"a front elevation: {_LEVEL}",
    "back": f"a back elevation, seen from directly behind: {_LEVEL}",
    "side": f"a side elevation seen from the right: {_LEVEL}",
    "right": f"a side elevation seen from the right: {_LEVEL}",
    "left": f"a side elevation seen from the left: {_LEVEL}",
    "top": "a plan view: orthographic, camera directly above the object looking straight down",
    "bottom": "a view from directly below, looking straight up at the underside: orthographic",
}
_TURN = {  # where the appendage (+X) shows from each side
    "front": "sticks out to the right, fully in profile", "back": "sticks out to the left, fully in profile",
    "side": "points straight toward the camera", "right": "points straight toward the camera",
    "left": "points straight away from the camera, behind the body", "top": "points to the right",
    "bottom": "points to the right",
}

_TAIL = ("Keep its exact shape and proportions. Only the object, centred, the whole object in frame "
         "with a margin, on a pure white background, no shadow, no table, no text.")


def view_prompt(spec: ShapeSpec, view: str, from_photo: bool = True, note: str = "") -> str:
    """Same orientation rules as the Espresso word templates: the appendage is on +X.
    `view` is a view or a face of the view cube."""
    turn = f" The {spec.appendage} {_TURN[view]}." if spec.appendage else ""
    what = f"Show this exact object ({spec.object_phrase})" if from_photo else f"Draw {spec.object_phrase}"
    extra = f" {note.strip().rstrip('.')}." if note.strip() else ""
    return f"{what} in {_VIEW[view]}.{turn}{extra} {_TAIL}"


class ViewGenerator:
    def __init__(self, settings: Settings):
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        self._model = settings.gemini_image_model
        self._client = genai.Client(api_key=settings.gemini_api_key,
                                    http_options=types.HttpOptions(api_version="v1beta"))

    async def generate(self, image: ReferenceImage | None, spec: ShapeSpec, view: str,
                       out_dir: Path | None = None, attempts: int = 2, name: str | None = None,
                       note: str = "") -> ReferenceImage:
        """One picture of `view` (a view or a cube face), from the photo when there is one,
        else from the spec's words. Saved as <out_dir>/<name or view>.jpg."""
        prompt = view_prompt(spec, view, from_photo=image is not None, note=note)
        contents: list = ([types.Part.from_bytes(data=image.data, mime_type=image.mime)] if image else []) + [prompt]
        last = ""
        for _ in range(attempts):
            try:
                resp = await self._client.aio.models.generate_content(
                    model=self._model, contents=contents,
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
                (out_dir / f"{name or view}.jpg").write_bytes(img.data)
                (out_dir / f"{name or view}.txt").write_text(prompt + "\n")
            return img
        raise RuntimeError(f"{self._model} could not generate the {view} view: {last}")
