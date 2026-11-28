"""CLI: python -m dotmesh "a red ceramic vase" [--height 250] [--layer 2.5] [--spec spec.json]"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .pipeline import NeedsInput, run
from .spec import ShapeSpec


def main() -> int:
    ap = argparse.ArgumentParser(prog="dotmesh", description="Describe an object, get a 3D mesh and SVG slices.")
    ap.add_argument("description")
    ap.add_argument("--height", type=float, help="object height in mm")
    ap.add_argument("--layer", type=float, help="layer height in mm")
    ap.add_argument("--spec", type=Path, help="skip the planner and use this spec.json")
    a = ap.parse_args()

    spec = ShapeSpec(**json.loads(a.spec.read_text())) if a.spec else None
    try:
        res = asyncio.run(run(a.description, spec=spec, height_mm=a.height, layer_mm=a.layer,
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
