"""Async Espresso client: shared rate limit, disk cache, own retry policy, call log."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import openai
from aiolimiter import AsyncLimiter

from ..config import Settings


class EspressoError(Exception):
    def __init__(self, status: int | str, code: str | None, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class UnsupportedRequest(EspressoError):
    """422: the words name nothing drawable. Rephrase."""


class KeyExpired(EspressoError):
    """401: key missing, wrong or past its 48 h. Stop and ask for a new one."""


@dataclass
class Drawing:
    prompt: str
    svg: str
    photo_png: bytes | None
    cached: bool
    secs: float
    key: str  # cache hash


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
    def cache_key(prompt: str, photo: bool, labels: bool) -> str:
        body = json.dumps({"p": prompt, "photo": photo, "labels": labels}, sort_keys=True)
        return hashlib.sha256(body.encode()).hexdigest()[:20]

    async def draw(self, prompt: str, *, photo: bool = False, labels: bool = False,
                   log_path: Path | None = None) -> Drawing:
        key = self.cache_key(prompt, photo, labels)
        svg_p, png_p = self._cache / f"{key}.svg", self._cache / f"{key}.png"
        if svg_p.exists() and (not photo or png_p.exists()):
            d = Drawing(prompt, svg_p.read_text(), png_p.read_bytes() if photo else None, True, 0.0, key)
            self._log(log_path, prompt, 200, 0.0, True, key)
            return d

        t0 = time.monotonic()
        attempt_5xx = 0
        while True:
            try:
                async with self._sem:
                    async with self._limiter:
                        pass
                    resp = await self._client.chat.completions.create(
                        model=self._s.espresso_model,
                        messages=[{"role": "user", "content": prompt}],
                        extra_body={"labels": labels, "photo": photo},
                    )
                break
            except openai.APIStatusError as e:
                status = e.status_code
                code = getattr(e, "code", None)
                if status == 429:
                    wait = float(e.response.headers.get("retry-after", "1") or 1)
                    await asyncio.sleep(wait)
                    continue
                if status in (502, 504) and attempt_5xx < 2:
                    attempt_5xx += 1
                    await asyncio.sleep(2 * attempt_5xx)
                    continue
                self._log(log_path, prompt, status, time.monotonic() - t0, False, key, code)
                if status == 401:
                    raise KeyExpired(status, code, "Espresso key expired or invalid; get a new one") from e
                if status == 422:
                    raise UnsupportedRequest(status, code, str(e)) from e
                raise EspressoError(status, code, str(e)) from e
            except (openai.APIConnectionError, openai.APITimeoutError) as e:
                if attempt_5xx < 2:
                    attempt_5xx += 1
                    await asyncio.sleep(2 * attempt_5xx)
                    continue
                self._log(log_path, prompt, "conn", time.monotonic() - t0, False, key, type(e).__name__)
                raise EspressoError("conn", type(e).__name__, str(e)) from e

        secs = time.monotonic() - t0
        svg = resp.choices[0].message.content or ""
        photo_png = None
        if photo:
            gi = (resp.model_extra or {}).get("generated_image") or {}
            b64 = (gi.get("image") or {}).get("b64_json")
            photo_png = base64.b64decode(b64) if b64 else None
        svg_p.write_text(svg)
        if photo_png:
            png_p.write_bytes(photo_png)
        self._log(log_path, prompt, 200, secs, False, key)
        return Drawing(prompt, svg, photo_png, False, secs, key)

    @staticmethod
    def _log(path: Path | None, prompt: str, status, secs: float, cached: bool, key: str,
             code: str | None = None) -> None:
        if not path:
            return
        rec = {"ts": round(time.time(), 3), "prompt": prompt, "status": status, "secs": round(secs, 2),
               "cached": cached, "key": key}
        if code:
            rec["code"] = code
        with open(path, "a") as f:  # never logs the API key
            f.write(json.dumps(rec) + "\n")
