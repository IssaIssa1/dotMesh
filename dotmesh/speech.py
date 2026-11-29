"""Speech to text with Gradium's REST endpoint.

The browser records and sends WAV (Gradium takes WAV, raw PCM or Ogg Opus, not the WebM that
browsers record), the server forwards it here, so the API key never reaches the page."""
from __future__ import annotations

import asyncio
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .config import Settings

# Boosted so shape words win over sound-alikes ("neck" not "next", "rim" not "rem").
# Gradium keywords are single words, no spaces.
KEYWORDS = [
    "vase", "neck", "rim", "lip", "base", "foot", "stem", "bowl", "cup", "mug", "handle", "spout",
    "lid", "knob", "pawn", "rook", "knight", "gear", "teeth", "cog", "cutter", "lampshade", "shade",
    "bottle", "goblet", "spindle", "dowel", "flange", "hollow", "taper", "tapered", "chamfer",
    "fillet", "hexagonal", "octagonal", "millimetres", "centimetres", "thinner", "wider",
    "narrower", "taller", "shorter", "flared", "fluted", "ribbed",
]


class SpeechError(RuntimeError):
    pass


def _transcribe(wav: bytes, s: Settings) -> str:
    cfg = {"language": s.gradium_language, "keywords": {"words": KEYWORDS, "boost": 3}}
    req = Request(f"{s.gradium_base_url}/speech/asr?{urlencode({'json_config': json.dumps(cfg)})}",
                  data=wav, method="POST",
                  headers={"x-api-key": s.gradium_api_key, "Content-Type": "audio/wav"})
    try:
        with urlopen(req, timeout=90) as r:
            body = r.read().decode("utf-8", "replace")
    except HTTPError as e:  # errors before the stream starts are plain text
        raise SpeechError(f"Gradium {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
    except URLError as e:
        raise SpeechError(f"Gradium could not be reached: {e.reason}") from e
    parts = []
    for line in body.splitlines():  # NDJSON: text / end_text / error messages
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("type") == "text":
            parts.append(str(msg.get("text", "")).strip())
        elif msg.get("type") == "error":
            raise SpeechError(f"Gradium: {msg.get('message', 'unknown error')}")
    return " ".join(p for p in parts if p)


async def transcribe(wav: bytes, settings: Settings) -> str:
    if not settings.gradium_api_key:
        raise SpeechError("GRADIUM_API_KEY is not set in .env")
    return await asyncio.to_thread(_transcribe, wav, settings)
