"""The shape spec: the only contract between the planner and every later stage."""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Symmetry = Literal["axisymmetric", "prismatic", "radial", "mirror", "free"]
View = Literal["front", "side", "top"]

VIEWS_BY_SYMMETRY: dict[str, list[str]] = {
    "axisymmetric": ["front"],
    "prismatic": ["top"],
    # legs around a vertical axis: the top view adds nothing a visual hull could use (see
    # geometry/radial.py), and Espresso drew it as another elevation anyway
    "radial": ["front"],
    "mirror": ["front", "side", "top"],
    "free": ["front", "side", "top"],
}


class BBox(BaseModel):
    W: float = Field(gt=0, description="width along X, mm")
    D: float = Field(gt=0, description="depth along Y, mm")
    H: float = Field(gt=0, description="height along Z, mm")


class Interior(BaseModel):
    type: Literal["solid", "hollow"] = "solid"
    wall_mm: float | None = None
    open_top: bool = False
    open_bottom: bool = False


class Feature(BaseModel):
    name: str
    z_frac: float = Field(ge=0, le=1)


class Part(BaseModel):
    name: str
    z_from: float = Field(ge=0, le=1)
    z_to: float = Field(ge=0, le=1)


class ShapeSpec(BaseModel):
    object_phrase: str
    symmetry: Symmetry
    mirror_axis: Literal["x", "y"] | None = None
    # Part that sticks out to +X (handle, spout, arm). View templates place it per view,
    # so object_phrase never carries view-relative words like "on the right".
    appendage: str | None = None
    # A second part sticking out the other way, to -X (a watering can's handle, opposite its
    # spout). Like the first, it cannot be drawn end-on, so the side view is derived.
    second_appendage: str | None = None
    # Radial objects: how many identical legs stand evenly around the vertical axis, and
    # the top's outline seen from above (a circle, or a rounded regular polygon with a leg
    # under each corner).
    radial_count: int | None = Field(default=None, ge=2, le=12)
    body_outline: Literal["round", "polygon"] = "round"
    views: list[View] = []
    bbox_mm: BBox
    size_source: Literal["user", "estimate"] = "estimate"
    layer_height_mm: float = Field(gt=0)
    interior: Interior = Interior()
    features: list[Feature] = []
    parts: list[Part] = []
    notes: str = ""
    revision_note: str | None = None
    # The view the user's reference image shows straight on, if any. Espresso draws a
    # picture from the picture's own viewpoint whatever the words ask, so only this view
    # can be drawn from it; the others are drawn from words.
    reference_view: View | None = None
    # With several photos: the view each one shows straight on, in the order attached (null
    # for one that shows none). reference_view is the first photo's.
    photo_views: list[View | None] = []

    @model_validator(mode="after")
    def _derive(self) -> "ShapeSpec":
        # Views always follow from symmetry; never trust a free-form list.
        self.views = list(VIEWS_BY_SYMMETRY[self.symmetry])  # type: ignore[assignment]
        if self.second_appendage and not self.appendage:
            self.appendage, self.second_appendage = self.second_appendage, None
        if self.symmetry == "mirror":
            # The appendage is placed on +X, which breaks left-right symmetry: the plane
            # must then be Y = 0. Symmetrising across the appendage would erase it.
            if self.appendage:
                self.mirror_axis = "y"
                # Espresso cannot draw an appendage end-on: asked for the side view of a mug
                # with the handle toward the viewer, it drew the front view again, 3 of 3
                # wordings (2026-11-28). The side is derived from the front view instead.
                self.views = ["front", "top"]  # type: ignore[assignment]
            elif not self.mirror_axis:
                self.mirror_axis = "x"
        if self.symmetry == "radial" and not self.radial_count:
            raise ValueError("radial_count (the number of legs) is required for a radial object")
        if not self.photo_views and self.reference_view:
            self.photo_views = [self.reference_view]
        self.photo_views = [self.drawn_view(v) for v in self.photo_views]
        self.reference_view = self.photo_views[0] if self.photo_views else None
        if self.interior.type == "hollow" and not self.interior.wall_mm:
            self.interior.wall_mm = max(1.0, round(min(self.bbox_mm.W, self.bbox_mm.D) * 0.04, 1))
        return self

    def drawn_view(self, view: str | None) -> str | None:
        """The drawn view a photo of `view` can stand for, or None."""
        if view in self.views:
            return view
        # a round object looks the same from the side as from the front
        return "front" if view == "side" and self.symmetry == "axisymmetric" else None

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()[:12]


class Question(BaseModel):
    question: str


def default_layer_height(H: float) -> float:
    return float(min(5.0, max(0.2, round(H / 100, 1))))
