"""Known-answer tests: synthetic Espresso-style SVGs -> solids with exact volumes."""
import json
import math

import numpy as np
import pytest

from dotmesh.geometry import profile, slicing, solids
from dotmesh.spec import Interior
from dotmesh.vision import silhouette


def espresso_svg(*parts: tuple[str, str], w=1024, h=688) -> str:
    """Mimic Espresso's structure: one <g id=component-N> per part, named by a comment."""
    groups = "".join(
        f'<g id="component-{i}" data-component-id="{i}"><g fill="#000000" stroke="none">'
        f'<!--{name}--><path fill-rule="nonzero" d="{d}" fill="#bd0505" /></g></g>'
        for i, (name, d) in enumerate(parts, 1))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" version="1.0" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}">{groups}</svg>')


def test_cylinder_revolve_volume():
    # 200 x 400 px rectangle -> drawn as radius 100 px, height 400 px
    svg = espresso_svg(("cylinder", "M412 144 H612 V544 H412 Z"))
    sil = silhouette.extract(svg)
    assert sil.passed, sil.gates
    H = 100.0
    prof = profile.radius_profile(sil.mask, H)
    R = H * 100 / 400
    solid = solids.revolve(prof.z, prof.r, Interior())
    exact = math.pi * R**2 * H
    assert abs(solid.manifold.volume() - exact) / exact < 0.01
    assert prof.mirror_iou > 0.99


def test_cone_revolve_volume():
    svg = espresso_svg(("cone", "M512 100 L662 580 L362 580 Z"))
    sil = silhouette.extract(svg)
    H = 120.0
    prof = profile.radius_profile(sil.mask, H)
    R = H * 150 / 480
    solid = solids.revolve(prof.z, prof.r, Interior())
    exact = math.pi * R**2 * H / 3
    assert abs(solid.manifold.volume() - exact) / exact < 0.01


def test_square_ends_flattens_drawn_base_arc_but_not_a_cone():
    # cylinder whose bottom edge is drawn as an arc (seen slightly from above)
    svg = espresso_svg(("vase", "M412 144 H612 V520 A100 24 0 0 1 412 520 Z"))
    prof = profile.radius_profile(silhouette.extract(svg).mask, 100.0)
    R = float(prof.r[len(prof.r) // 2])
    assert prof.r[0] < 0.5 * R  # raw profile: pointy base
    sq, info = profile.square_ends(prof)
    assert sq.r[0] > 0.97 * R and info["base_squared_mm"] > 0
    # a real taper is left alone
    cone = espresso_svg(("cone", "M512 100 L662 580 L362 580 Z"))
    cp = profile.radius_profile(silhouette.extract(cone).mask, 120.0)
    cs, _ = profile.square_ends(cp, top_frac=0.08)
    assert np.allclose(cs.r, cp.r)


def star_d(cx=512, cy=344, r1=250, r2=120, n=8):
    pts = []
    for i in range(2 * n):
        r = r1 if i % 2 == 0 else r2
        a = math.pi * i / n
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return "M" + " L".join(f"{x:.3f} {y:.3f}" for x, y in pts) + " Z", pts


def test_prismatic_extrude_volume_and_slices(tmp_path):
    d, pts = star_d()
    svg = espresso_svg(("gear", d))
    sil = silhouette.extract(svg)
    assert sil.passed, sil.gates
    h_px, w_px = sil.mask.shape
    W = 80.0
    D = W * h_px / w_px
    contours = profile.mask_contours_mm(sil.mask, W, D)
    H = 10.0
    solid = solids.extrude(contours, H, Interior())
    xs, ys = np.array(pts).T
    area_units = 0.5 * abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))
    mm_per_unit = W / (xs.max() - xs.min())  # scale-free: the drawing's width maps to W
    exact = area_units * mm_per_unit**2 * H
    assert abs(solid.manifold.volume() - exact) / exact < 0.01

    man = slicing.slice_solid(solid.manifold, 1.0, tmp_path / "slices")
    assert man["layer_count"] == 10
    assert man["gates"]["G10_slice_validity"]["pass"]
    first = (tmp_path / "slices" / man["layers"][0]["file"]).read_text()
    assert 'fill-rule="evenodd"' in first and 'data-z-mm="0.500"' in first
    assert json.loads((tmp_path / "slices" / "manifest.json").read_text())["units"] == "mm"


def test_hollow_open_top_cylinder():
    svg = espresso_svg(("cup", "M412 144 H612 V544 H412 Z"))
    sil = silhouette.extract(svg)
    H = 100.0
    prof = profile.radius_profile(sil.mask, H)
    R = H * 100 / 400
    wall = 3.0
    solid = solids.revolve(prof.z, prof.r, Interior(type="hollow", wall_mm=wall, open_top=True))
    exact = math.pi * R**2 * H - math.pi * (R - wall) ** 2 * (H - wall)
    assert abs(solid.manifold.volume() - exact) / exact < 0.02
    # top layer is a ring (hole), bottom layer is a full disc
    top = solid.manifold.slice(H - 0.5)
    bottom = solid.manifold.slice(0.5)
    assert top.area() < 0.3 * bottom.area()


def test_drops_named_opening_and_keeps_handle_loop():
    body = ("body", "M300 150 H600 V550 H300 Z")
    opening = ("opening", "M300 120 H600 V160 H300 Z")  # rim ellipse sticking out above
    # handle: a ring to the right, with a real hole that must stay open
    handle = ("handle", "M600 250 H760 V450 H600 V420 H730 V280 H600 Z")
    sil = silhouette.extract(espresso_svg(body, opening, handle))
    assert "opening" in sil.dropped and "handle" in sil.parts
    h, w = sil.mask.shape
    assert abs((h / w) / (400 / 460) - 1) < 0.02  # rim ellipse did not add height
    # pixel inside the handle loop stays background
    x_hole = int((680 - 300) / (760 - 300) * w)
    y_hole = int((350 - 150) / 400 * h)
    assert not sil.mask[y_hole, x_hole]


def test_white_object_on_white_is_found():
    svg = espresso_svg(("mug", "M412 144 H612 V544 H412 Z")).replace("#bd0505", "#ebebeb")
    sil = silhouette.extract(svg)
    assert sil.passed and sil.mask.mean() > 0.98


def test_full_canvas_background_rect_dropped():
    svg = espresso_svg(("vase", "M412 144 H612 V544 H412 Z")).replace(
        'viewBox="0 0 1024 688">', 'viewBox="0 0 1024 688"><rect x="0" y="0" width="1024" height="688" fill="#fafafa"/>')
    sil = silhouette.extract(svg)
    assert "background-rect" in sil.dropped and sil.passed
