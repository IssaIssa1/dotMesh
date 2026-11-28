"""The user's reference image: checked and normalised once, before any call.

Espresso takes at most one picture per request: a PNG, JPEG or WebP of at most 5 MB, sent
as a base64 data URL (a link is not fetched). Any picture Pillow can read is accepted here
and re-encoded as a JPEG on white, so phone photos (EXIF rotation, 12 MP, HEIC from an
iPhone), transparent product shots and GIFs all arrive in a form Espresso takes. What draws best is one thing on
a plain background, so transparency becomes white rather than black.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

register_heif_opener()  # iPhones save photos as HEIC, which Pillow alone cannot read

MAX_BYTES = 5 * 1024 * 1024  # Espresso's limit for the picture itself
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # what we accept before normalising
LONG_SIDE = 1600  # px; more detail than Espresso needs, far under the size limit


class BadImage(ValueError):
    """The picture can't be used; the message says why, in words for the user."""


@dataclass(frozen=True)
class ReferenceImage:
    data: bytes
    mime: str
    width: int
    height: int

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.data).hexdigest()[:16]

    def data_url(self) -> str:
        return f"data:{self.mime};base64,{base64.b64encode(self.data).decode()}"

    def note(self) -> str:
        """Stands in for the picture in logs: never write the base64 out."""
        return f"<{self.mime}: {len(self.data)} bytes, {self.width}x{self.height}, sha {self.sha}>"


def load(raw: bytes) -> ReferenceImage:
    if not raw:
        raise BadImage("the picture is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise BadImage(f"the picture is {len(raw) / 1e6:.0f} MB; send one under {MAX_UPLOAD_BYTES // 2**20} MB")
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise BadImage("that file is not a picture that can be read (use PNG, JPEG, WebP or HEIC)") from e
    im = ImageOps.exif_transpose(im)  # phone photos are stored sideways with a rotation tag
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        im = Image.new("RGB", rgba.size, (255, 255, 255))
        im.paste(rgba, mask=rgba.getchannel("A"))
    else:
        im = im.convert("RGB")
    if min(im.size) < 32:
        raise BadImage(f"the picture is too small ({im.width}x{im.height} px)")
    im.thumbnail((LONG_SIDE, LONG_SIDE), Image.Resampling.LANCZOS)
    for quality in (90, 80, 70):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality, optimize=True)
        if buf.tell() <= MAX_BYTES:
            return ReferenceImage(buf.getvalue(), "image/jpeg", im.width, im.height)
    raise BadImage("the picture stays over 5 MB even when compressed")


def from_data_url(s: str) -> ReferenceImage:
    """A data URL (data:image/...;base64,...) or bare base64, as a browser sends it."""
    s = (s or "").strip()
    if s.startswith(("http://", "https://")):
        raise BadImage("a link is not fetched: upload the picture itself")
    if s.startswith("data:"):
        head, _, s = s.partition(",")
        if ";base64" not in head:
            raise BadImage("the data URL is not base64")
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError) as e:
        raise BadImage("the picture is not valid base64") from e
    return load(raw)
