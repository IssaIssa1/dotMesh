"""Async Espresso client: shared rate limit, disk cache, own retry policy, call log."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import openai
from aiolimiter import AsyncLimiter

from ..config import Settings
from .reference_image import ReferenceImage


class EspressoError(Exception):
    def __init__(self, status: int | str, code: str | None, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class UnsupportedRequest(EspressoError):
    """422: the words name nothing drawable. Rephrase."""


class KeyExpired(EspressoError):
    """401: key missing, wrong or past its 48 h. Stop and ask for a new one."""


class ImageRejected(EspressoError):
    """400 on a request carrying a reference image: the picture can't be used. Draw from
    words instead."""


@dataclass
class Drawing:
    prompt: str
    svg: str
    photo_png: bytes | None
    cached: bool
    secs: float
    key: str  # cache hash
    call_id: str = ""  # id in <run>/calls.jsonl


class EspressoClient:
    def __init__(self, settings: Settings):
        if not settings.espresso_api_key:
            raise KeyExpired(401, "invalid_api_key", "ESPRESSO_API_KEY is not set in .env")
        self._s = settings
        self._client = openai.AsyncOpenAI(
            base_url=settings.espresso_base_url,
            api_key=settings.espresso_api_key,
            timeout=settings.espresso_timeout_s,
            max_retries=0,  # the docs say turn client retries off; we retry ourselves
        )
        self._limiter = AsyncLimiter(settings.espresso_max_rps, 1)
        self._sem = asyncio.Semaphore(settings.espresso_max_in_flight)
        self._cache = settings.espresso_cache_dir
        self._cache.mkdir(parents=True, exist_ok=True)

    _shared: "EspressoClient | None" = None

    @classmethod
    def shared(cls, settings: Settings) -> "EspressoClient":
        """One client per process, so concurrent runs share one rate limit (the limit is
        per email, across all keys)."""
        if cls._shared is None or cls._shared._s.espresso_api_key != settings.espresso_api_key:
            cls._shared = cls(settings)
        return cls._shared

    @staticmethod
    def cache_key(prompt: str, photo: bool, labels: bool, image_sha: str | None = None) -> str:
        key = {"p": prompt, "photo": photo, "labels": labels}
        if image_sha:  # only when present, so text-only keys match the existing cache
            key["img"] = image_sha
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]

    async def draw(self, prompt: str, *, image: ReferenceImage | None = None, photo: bool = False,
                   labels: bool = False, run_dir: Path | None = None, tag: str = "") -> Drawing:
        """With `image`, the drawing is always of that picture, from the picture's own
        viewpoint: view words in `prompt` are ignored (probe, 2026-11-28), and the words only
        name the thing for the labels."""
        key = self.cache_key(prompt, photo, labels, image.sha if image else None)
        body = {"model": self._s.espresso_model,
                "messages": [{"role": "user", "content": _content(prompt, image, redact=True)}],
                "labels": labels, "photo": photo}
        trace = CallTrace(run_dir, prompt, tag, body, key)
        svg_p, png_p, json_p = (self._cache / f"{key}.{ext}" for ext in ("svg", "png", "json"))
        if svg_p.exists() and (not photo or png_p.exists()):
            svg = svg_p.read_text()
            photo_png = png_p.read_bytes() if photo else None
            trace.end(200, source="local-cache", svg=svg, photo=photo_png,
                      response=json.loads(json_p.read_text()) if json_p.exists() else None)
            return Drawing(prompt, svg, photo_png, True, 0.0, key, trace.id)

        attempt_5xx = 0
        while True:
            try:
                async with self._sem:
                    async with self._limiter:
                        pass
                    trace.sent()
                    resp = await self._client.chat.completions.create(
                        model=self._s.espresso_model,
                        messages=[{"role": "user", "content": _content(prompt, image)}],
                        extra_body={"labels": labels, "photo": photo},
                    )
                break
            except openai.APIStatusError as e:
                status = e.status_code
                code = getattr(e, "code", None)
                err_body = _safe_text(e.response)
                if status == 429:
                    wait = float(e.response.headers.get("retry-after", "1") or 1)
                    trace.retry(status, code, wait, err_body)
                    await asyncio.sleep(wait)
                    continue
                if status in (502, 504) and attempt_5xx < 2:
                    attempt_5xx += 1
                    trace.retry(status, code, 2 * attempt_5xx, err_body)
                    await asyncio.sleep(2 * attempt_5xx)
                    continue
                trace.end(status, error={"code": code, "message": str(e)[:500], "body": err_body})
                if status == 401:
                    raise KeyExpired(status, code, "Espresso key expired or invalid; get a new one") from e
                if status == 422:
                    raise UnsupportedRequest(status, code, str(e)) from e
                if status == 400 and image is not None:
                    raise ImageRejected(status, code, str(e)) from e
                raise EspressoError(status, code, str(e)) from e
            except asyncio.CancelledError:
                # the pipeline stops other wordings once one passes; record it so the call
                # does not look like it is still in flight
                trace.end("cancelled", error={"code": "cancelled",
                                              "message": "stopped by the pipeline (another wording was accepted first)"})
                raise
            except (openai.APIConnectionError, openai.APITimeoutError) as e:
                if attempt_5xx < 2:
                    attempt_5xx += 1
                    trace.retry("conn", type(e).__name__, 2 * attempt_5xx, str(e)[:300])
                    await asyncio.sleep(2 * attempt_5xx)
                    continue
                trace.end("conn", error={"code": type(e).__name__, "message": str(e)[:500]})
                raise EspressoError("conn", type(e).__name__, str(e)) from e

        svg = resp.choices[0].message.content or ""
        photo_png = None
        if photo:
            gi = (resp.model_extra or {}).get("generated_image") or {}
            b64 = (gi.get("image") or {}).get("b64_json")
            photo_png = base64.b64decode(b64) if b64 else None
        response = _redacted_response(resp, len(svg), photo_png)
        svg_p.write_text(svg)
        json_p.write_text(json.dumps(response))
        if photo_png:
            png_p.write_bytes(photo_png)
        trace.end(200, source="espresso", svg=svg, photo=photo_png, response=response)
        return Drawing(prompt, svg, photo_png, False, trace.secs, key, trace.id)


def _content(prompt: str, image: ReferenceImage | None, redact: bool = False) -> str | list[dict]:
    """The user message: plain text, or text and one image part as OpenAI's clients send a
    picture. `redact` swaps the base64 for a size note, for the call log."""
    if image is None:
        return prompt
    url = image.note() if redact else image.data_url()
    parts: list[dict] = [{"type": "text", "text": prompt}] if prompt else []
    return parts + [{"type": "image_url", "image_url": {"url": url}}]


def _safe_text(response) -> str:
    try:
        return response.text[:2000]
    except Exception:  # noqa: BLE001
        return ""


def _redacted_response(resp, svg_len: int, photo: bytes | None) -> dict:
    """The full chat completion as JSON, with the SVG and the photo replaced by size notes
    (they are saved as their own files)."""
    d = resp.model_dump(mode="json")
    for ch in d.get("choices", []):
        msg = ch.get("message") or {}
        if msg.get("content"):
            msg["content"] = f"<svg: {svg_len} bytes, saved as its own file>"
    gi = d.get("generated_image")
    if isinstance(gi, dict):
        if gi.get("svg"):
            gi["svg"] = "<svg: same drawing as content>"
        if isinstance(gi.get("image"), dict) and gi["image"].get("b64_json"):
            gi["image"]["b64_json"] = f"<png: {len(photo or b'')} bytes, saved as its own file>"
    return d


class CallTrace:
    """Dev-mode trace of one Espresso call, appended to <run>/calls.jsonl as start / sent /
    retry / end records sharing one id. Outputs land in <run>/calls/<id>.*. Never logs the key."""

    def __init__(self, run_dir: Path | None, prompt: str, tag: str, body: dict, key: str):
        self.dir = run_dir
        self.id = f"{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.t0 = time.monotonic()
        self.secs = 0.0
        self._write({"event": "start", "prompt": prompt, "tag": tag, "request": body, "key": key})

    def sent(self) -> None:
        self._write({"event": "sent", "queued_secs": round(time.monotonic() - self.t0, 2)})

    def retry(self, status, code, wait: float, body: str = "") -> None:
        self._write({"event": "retry", "status": status, "code": code, "wait_secs": wait, "body": body})

    def end(self, status, *, source: str = "", svg: str | None = None, photo: bytes | None = None,
            response: dict | None = None, error: dict | None = None) -> None:
        self.secs = time.monotonic() - self.t0
        rec: dict = {"event": "end", "status": status, "secs": round(self.secs, 2), "source": source}
        if self.dir:
            out = self.dir / "calls"
            out.mkdir(exist_ok=True)
            files = {}
            if svg is not None:
                (out / f"{self.id}.svg").write_text(svg)
                files["svg"] = f"calls/{self.id}.svg"
                rec["svg_bytes"] = len(svg.encode())
            if photo:
                (out / f"{self.id}.png").write_bytes(photo)
                files["photo"] = f"calls/{self.id}.png"
            if response is not None:
                (out / f"{self.id}.json").write_text(json.dumps(response, indent=1))
                files["response"] = f"calls/{self.id}.json"
                rec["response_id"] = response.get("id")
                ch = (response.get("choices") or [{}])[0]
                rec["finish_reason"] = ch.get("finish_reason")
            rec["files"] = files
        if error:
            rec["error"] = error
        self._write(rec)

    def _write(self, rec: dict) -> None:
        if not self.dir:
            return
        rec = {"id": self.id, "ts": round(time.time(), 3), **rec}
        with open(self.dir / "calls.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
