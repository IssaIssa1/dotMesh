"""Which named parts leave the silhouette, the seam closing, and the part-cap flag."""
import numpy as np
import pytest
from scipy import ndimage
from skimage import morphology

from dotmesh.vision import silhouette
from test_geometry import espresso_svg

BODY = ("body", "M300 150 H700 V550 H300 Z")             # 400 x 400
INSIDE = "M420 270 H580 V430 H420 Z"                      # 160 x 160, surrounded by the body
# Espresso's parts tile the picture: a part inside the object fills a gap in the body
RING = ("body", "M300 150 H700 V550 H300 Z M420 270 V430 H580 V270 Z")


def hole_at_centre(sil) -> bool:
    h, w = sil.mask.shape
    return not sil.mask[h // 2, w // 2]


@pytest.mark.parametrize("name", ["label", "highlight", "top surface", "shine"])
def test_paint_on_the_object_is_kept(name):
    sil = silhouette.extract(espresso_svg(RING, (name, INSIDE)))
    assert name in sil.parts and not sil.dropped and not hole_at_centre(sil)


def test_step_block_keeps_its_top_surface():
    """Live step block: the top was named 'top surface', the rest a thin 'side edge'.
    Dropping the top left the edge strip: 15:1 instead of about 2.3:1."""
    top = ("top surface", "M200 200 H824 V470 H200 Z")
    edge = ("side edge", "M200 470 H824 V500 H200 Z")
    sil = silhouette.extract(espresso_svg(top, edge), "top")
    assert sil.aspect == pytest.approx(624 / 300, rel=0.02)


@pytest.mark.parametrize("name", ["cylinder head cavity", "interior", "opening"])
def test_enclosed_see_through_part_is_kept(name):
    """Dropping a part the object surrounds punches a hole, and a hole in a view is a
    tunnel through the whole solid (the engine's top view: two vertical tunnels)."""
    sil = silhouette.extract(espresso_svg(RING, (name, INSIDE)), "top")
    assert sil.kept_back == [name] and not sil.dropped and not hole_at_centre(sil)


@pytest.mark.parametrize("name", ["hole", "centre bore"])
def test_enclosed_real_hole_is_dropped(name):
    sil = silhouette.extract(espresso_svg(RING, (name, INSIDE)), "top")
    assert sil.dropped == [name] and hole_at_centre(sil)


def test_flat_object_top_view_drops_an_enclosed_opening():
    sil = silhouette.extract(espresso_svg(RING, ("opening", INSIDE)), "top", through=True)
    assert sil.dropped == ["opening"] and hole_at_centre(sil)


def test_rim_ellipse_sticking_out_is_dropped():
    rim = ("interior", "M300 110 H700 V160 H300 Z")  # mostly above the body's top edge
    sil = silhouette.extract(espresso_svg(BODY, rim))
    assert sil.dropped == ["interior"] and sil.mask.shape[0] / sil.mask.shape[1] == pytest.approx(1, abs=0.02)


def test_see_through_parts_never_take_most_of_the_object():
    big = ("opening", "M300 150 H700 V450 H300 Z")       # 3/4 of the outline, at the edge
    sil = silhouette.extract(espresso_svg(("base", "M300 450 H700 V550 H300 Z"), big))
    assert not sil.dropped and sil.kept_back == ["opening"]


@pytest.mark.parametrize("name", ["shadow", "ground", "background"])
def test_not_the_object_is_dropped(name):
    sil = silhouette.extract(espresso_svg(BODY, (name, "M200 540 H800 V600 H200 Z")))
    assert sil.dropped == [name]


def test_part_cap_is_flagged():
    parts = [(f"bolt {i}", f"M{300 + (i % 20) * 20} {150 + (i // 20) * 20} h10 v10 h-10 Z") for i in range(200)]
    assert not silhouette.extract(espresso_svg(*parts)).gates["G13_complete"]["pass"]
    assert silhouette.extract(espresso_svg(*parts[:199])).gates["G13_complete"]["pass"]


@pytest.mark.parametrize("seed", range(4))
def test_seam_closing_matches_a_disk_closing(seed):
    rng = np.random.default_rng(seed)
    raw = ndimage.binary_dilation(rng.random((300, 420)) > 0.995, iterations=4)
    rad = max(1, round(0.004 * 420 * 5))  # frac 0.02 -> radius 8 here
    ref = ndimage.binary_closing(np.pad(raw, rad), structure=morphology.disk(rad))[rad:-rad, rad:-rad] | raw
    assert (silhouette.close_seams(raw, frac=0.02) == ref).all()
