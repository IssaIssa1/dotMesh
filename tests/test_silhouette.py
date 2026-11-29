"""Which named parts leave the silhouette, and the seam closing."""
import numpy as np
from scipy import ndimage
from skimage import morphology

from dotmesh.vision import silhouette
from test_geometry import espresso_svg

INSIDE = "M420 270 H580 V430 H420 Z"
# Espresso's parts tile the picture: a part inside the object fills a gap in the body
RING = ("body", "M300 150 H700 V550 H300 Z M420 270 V430 H580 V270 Z")


def test_step_block_keeps_its_top_surface():
    """Live step block: the top was named 'top surface' and dropped, leaving the front edge
    strip, 15:1 instead of about 2.3:1."""
    sil = silhouette.extract(espresso_svg(("top surface", "M200 200 H824 V470 H200 Z"),
                                          ("side edge", "M200 470 H824 V500 H200 Z")), "top")
    assert not sil.dropped and abs(sil.aspect - 624 / 300) < 0.05


def test_enclosed_cavity_is_kept_but_a_real_hole_is_not():
    """Live engine: dropping 'cylinder head cavity' punched holes in the top view, tunnels
    through the solid. A part named as a hole is a real one."""
    centre = lambda s: s.mask[s.mask.shape[0] // 2, s.mask.shape[1] // 2]
    cavity = silhouette.extract(espresso_svg(RING, ("cylinder head cavity", INSIDE)), "top")
    hole = silhouette.extract(espresso_svg(RING, ("bolt hole", INSIDE)), "top")
    assert cavity.kept_back == ["cylinder head cavity"] and centre(cavity)
    assert hole.dropped == ["bolt hole"] and not centre(hole)


def test_seam_closing_matches_a_disk_closing():
    raw = ndimage.binary_dilation(np.random.default_rng(0).random((300, 420)) > 0.995, iterations=4)
    ref = ndimage.binary_closing(np.pad(raw, 8), structure=morphology.disk(8))[8:-8, 8:-8] | raw
    assert (silhouette.close_seams(raw, frac=0.02) == ref).all()
