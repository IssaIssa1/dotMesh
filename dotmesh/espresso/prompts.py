"""Fixed F13 prompt templates. The planner never writes image prompts.

Espresso caches identical requests (probe, 2026-11-28: a repeat came back in 0.8 s,
byte-identical), so a new candidate needs new wording, never a repeat.

Rewording rarely changes what Espresso draws (2026-11-28 runs: drawings of one view had a
median outline overlap of 0.94; a third "silhouette of ..." wording often came back
byte-identical to an earlier one; later wordings rescued 1 failed view in 20, at 40
drawings). Probes the same day found no wording that does better: a corrective phrase
written by Gemini from the rejected drawing (0 of 5 wrong views fixed), a grey guide
picture from the wanted side (0 of 3: Espresso ignored its viewpoint), and "a few large
shapes" for an engine (still 200 parts). So a view gets two wordings, then a photo of that
side is the way to get it.
"""
from __future__ import annotations

from ..spec import ShapeSpec

_TAIL = "single object, centred, plain white background, no shadow, no text"

_VIEW = {
    "front": "front elevation, orthographic, seen straight on at eye level, no perspective",
    "side": "side elevation seen from the right, orthographic, seen straight on at eye level, no perspective",
    "top": "top view seen from directly above, plan view, orthographic",
}

_VIEW_NAME = {"front": "front view", "side": "right side view", "top": "top view"}


def _appendage_clause(spec: ShapeSpec, view: str) -> str:
    """Orientation lives here, per view, not in object_phrase (the mug probe drew the
    handle on the right in the side view because the phrase said 'on the right'). A second
    appendage (a watering can's handle, opposite its spout) sticks out the other way."""
    a, b = spec.appendage, spec.second_appendage
    if not a:
        return ""
    if view == "front":
        return f", with the {a} sticking out to the right" + (f" and the {b} to the left" if b else "")
    if view == "side":
        return f", with the {a} pointing straight toward the viewer"
    return f", with the {a} pointing to the right" + (f" and the {b} to the left" if b else "")


def wordings(spec: ShapeSpec, view: str) -> list[str]:
    """Candidate prompts for one view, in the order they are tried (see the module doc)."""
    obj = spec.object_phrase + _appendage_clause(spec, view)
    out = [
        f"{obj}, {_VIEW[view]}, {_TAIL}",
        # R1: fights perspective / three-quarter views
        f"technical drawing: {_VIEW_NAME[view]} of {obj}, flat orthographic projection, no depth, no shading, {_TAIL}",
    ]
    return out


def image_prompt(spec: ShapeSpec) -> str:
    """Words sent beside the user's reference image. With a picture attached Espresso draws
    the picture from its own viewpoint and ignores view words (probe, 2026-11-28: "front
    elevation", "side elevation" and "top view" with a three-quarter photo all came back as
    the same three-quarter drawing), so the words only say what the object is."""
    return f"{spec.object_phrase}, {_TAIL}"


def reference_prompt(spec: ShapeSpec) -> str:
    """Isometric picture for the critic and for the viewer; never used for geometry."""
    return f"{spec.object_phrase}, isometric view from the front right, plain white background, no shadow, no text"
