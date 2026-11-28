"""Fixed F13 prompt templates. The planner never writes image prompts.

Espresso caches identical requests (probe, 2026-11-28: a repeat came back in 0.8 s,
byte-identical), so a new candidate needs new wording, never a repeat.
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
_SEEN_FROM = {"front": "the front", "side": "the right", "top": "directly above"}


def _appendage_clause(spec: ShapeSpec, view: str) -> str:
    """Orientation lives here, per view, not in object_phrase (the mug probe drew the
    handle on the right in the side view because the phrase said 'on the right')."""
    a = spec.appendage
    if not a:
        return ""
    if view == "front":
        return f", with the {a} sticking out to the right"
    if view == "side":
        return f", with the {a} pointing straight toward the viewer"
    return f", with the {a} pointing to the right"


def wordings(spec: ShapeSpec, view: str, critic_hint: str | None = None) -> list[str]:
    """Candidate prompts for one view, in the order they are tried."""
    obj = spec.object_phrase + _appendage_clause(spec, view)
    out = [
        f"{obj}, {_VIEW[view]}, {_TAIL}",
        # R1: fights perspective / three-quarter views
        f"technical drawing: {_VIEW_NAME[view]} of {obj}, flat orthographic projection, no depth, no shading, {_TAIL}",
        # R2: fights clutter and extra objects
        f"silhouette of {obj} seen from {_SEEN_FROM[view]}, one object, plain white background",
    ]
    if critic_hint:
        # R3: content change from the critic, not only a style change
        out.append(f"{obj}, {_VIEW[view]}, {critic_hint}, {_TAIL}")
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
