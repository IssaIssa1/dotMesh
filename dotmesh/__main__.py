"""CLI: python -m dotmesh "a red ceramic vase" [--height 250] [--layer 2.5] [--spec spec.json]
         python -m dotmesh --image my_vase.jpg ["my vase"] [--gemini photo,front,side,top]
         python -m dotmesh "my mouse" --image side=mouse_side.jpg --image front=mouse_front.jpg
         python -m dotmesh --image tote.jpg --route parts     (parts only, no fallback to the views)
         python -m dotmesh --reslice runs/<id> --gemini photo,top     (one more Gemini variant)"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import gemini_route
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
    ap.add_argument("--gemini", metavar="INPUTS",
                    help="also build it the Gemini way from these pictures, comma-separated: "
                         f"{','.join(gemini_route.INPUTS)}; 'none' for words only")
    ap.add_argument("--route", choices=("auto", "parts", "views"), default="auto",
                    help="with --image: 'auto' builds mirror, free and prismatic objects from parts fitted to "
                         "Espresso's labelled drawing of the photo and falls back to the views; 'parts' "
                         "never falls back; 'views' always draws the views")
    ap.add_argument("--reslice", type=Path, metavar="RUN_DIR",
                    help="add a Gemini variant to a finished run instead of starting a new one (needs --gemini)")
    a = ap.parse_args()
    gemini = None
    if a.gemini is not None:
        try:
            gemini = gemini_route.ordered([] if a.gemini.strip() == "none" else
                                          [i.strip() for i in a.gemini.split(",") if i.strip()])
        except ValueError as e:
            ap.error(str(e))
    if a.reslice:
        if gemini is None:
            ap.error("--reslice needs --gemini")
        if not (a.reslice / "result.json").exists():
            ap.error(f"--reslice {a.reslice}: no result.json there")
        return _print_variant(asyncio.run(gemini_route.run_variant(a.reslice, gemini)), a.reslice)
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
    try:  # the isometric picture is for the viewer, unless the Gemini route is to read it
        res = asyncio.run(run(a.description.strip(), spec=spec, height_mm=a.height, layer_mm=a.layer,
                              images=images, image_views=views,
                              reference=bool(gemini and "labelled" in gemini), gemini_inputs=gemini,
                              route=a.route,
                              emit=lambda stage, msg: print(f"[{stage}] {msg}", flush=True)))
    except NeedsInput as q:
        print(f"Question: {q.question}")
        return 2
    except Exception as e:  # noqa: BLE001
        print(f"Failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"\n{res['status']}: runs/{res['id']}  ({res['seconds']} s)")
    print(f"  mesh: {res['mesh']['stl']}, {res['mesh']['glb']}  slices: {res['slices']['layer_count']}")
    if res.get("gemini_variant"):
        _print_variant(res["gemini_variant"], Path("runs") / res["id"])
    return 0


def _print_variant(v: dict, rd: Path) -> int:
    print(f"\nGemini ({', '.join(v['inputs']) or 'words only'}): {v['status']} -> {rd}/variants/{v['id']}")
    if v["status"] != "done":
        print(f"  {v.get('message')}")
        return 1
    b, ag = v["bbox_mm"], v.get("agreement")
    print(f"  {b['W']:.1f} x {b['D']:.1f} x {b['H']:.1f} mm, {v['mesh']['volume_mm3']:.0f} mm3, "
          f"{v['sections']} sections, {v['seconds']} s"
          + (f"; IoU with the F13 solid {ag['iou']:.2f} ({ag['orientation']})" if ag else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
