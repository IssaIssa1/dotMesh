"""CLI: python -m dotmesh "a red ceramic vase" [--height 250] [--layer 2.5] [--spec spec.json]
         python -m dotmesh --image my_vase.jpg ["my vase"]
         python -m dotmesh "my mouse" --image side=mouse_side.jpg --image front=mouse_front.jpg"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .espresso import reference_image
from .pipeline import NeedsInput, run
from .spec import ShapeSpec


def main() -> int:
    ap = argparse.ArgumentParser(prog="dotmesh", description="Describe an object, get a 3D mesh and SVG slices.")
    ap.add_argument("description", nargs="?", default="",
                    help="what the object is; optional with --image")
    ap.add_argument("--image", action="append", default=[], metavar="[VIEW=]PATH",
                    help="reference photo of your own object (PNG, JPEG, WebP or HEIC; one thing, plain "
                         "background). Repeat for more sides; prefix front=, side= or top= to say which "
                         "side a photo shows straight on, e.g. --image side=mouse_side.jpg")
    ap.add_argument("--height", type=float, help="object height in mm")
    ap.add_argument("--layer", type=float, help="layer height in mm")
    ap.add_argument("--spec", type=Path, help="skip the planner and use this spec.json")
    a = ap.parse_args()
    if not a.description.strip() and not a.image:
        ap.error("describe the object, or give --image")

    images, views = [], []
    for arg in a.image:
        view, _, path = arg.partition("=") if arg.split("=", 1)[0] in ("front", "side", "top") else (None, "", arg)
        try:
            images.append(reference_image.load(Path(path).read_bytes()))
        except (OSError, reference_image.BadImage) as e:
            ap.error(f"--image {arg}: {e}")
        views.append(view)
    spec = ShapeSpec(**json.loads(a.spec.read_text())) if a.spec else None
    try:  # no isometric picture: it is only shown in the web viewer
        res = asyncio.run(run(a.description.strip(), spec=spec, height_mm=a.height, layer_mm=a.layer,
                              images=images, image_views=views, reference=False,
                              emit=lambda stage, msg: print(f"[{stage}] {msg}", flush=True)))
    except NeedsInput as q:
        print(f"Question: {q.question}")
        return 2
    except Exception as e:  # noqa: BLE001
        print(f"Failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"\n{res['status']}: runs/{res['id']}  ({res['seconds']} s)")
    print(f"  mesh: {res['mesh']['stl']}, {res['mesh']['glb']}  slices: {res['slices']['layer_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
