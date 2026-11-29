"""Known-answer tests for the parts route: a known model is rendered as F13 would label it,
and the camera fit and the part fit must find it again. No network."""
import numpy as np
from scipy import ndimage

from dotmesh.geometry import camera, fit, parts, render
from dotmesh.vision.faces import Drawing, Face, _polygon

SIZE = (512, 340)
CAM = camera.Camera(azimuth=0.05, elevation=np.radians(35), distance=3.0, scale=420, tx=256, ty=170,
                    target=(0.0, 0.0, 0.15))
TRAY = parts.Tray(W=0.5, H=0.3, exterior_label="exterior wall", inner_label="inner wall", floor_label="floor")
FIN = [(-0.25, 0.0), (-0.25, 0.25), (0.25, 0.25), (0.25, 0.0)]


def _drawing(prog: parts.PartProgram) -> Drawing:
    """The model as F13's labelled drawing: one face per connected region of a label."""
    b = parts.build(prog)
    lm = render.label_map(b, CAM, SIZE)
    faces = []
    for k, name in enumerate(b.labels):
        lab, n = ndimage.label(lm == k)
        for i in range(1, n + 1):
            m = lab == i
            if m.sum() > 30:
                faces.append(Face(len(faces) + 1, name, None, m, _polygon(m)))
    return Drawing(faces, SIZE, (0, 0, *SIZE), 1.0)


def test_camera_and_tray_found_from_the_drawing():
    tf = camera.fit_tray(_drawing(parts.PartProgram(tray=TRAY)))
    assert tf.iou_outline > 0.95 and tf.iou_front > 0.95
    # proportions are what the fit can know (one picture has no scale); perspective and
    # taper trade off a little, so a few percent
    assert abs(tf.box.W - TRAY.W) < 0.05
    assert abs(tf.box.H - TRAY.H) < 0.04


def test_partition_found_where_it_stands():
    x_true = 0.2
    prog = parts.PartProgram(tray=TRAY, plates=[parts.Plate(label="partition", plane="yz", offset=x_true,
                                                            outline=FIN)])
    d = _drawing(prog)
    tf = camera.fit_tray(d)
    r = fit.propose(d, tf)
    assert [(p.label, p.plane) for p in r.plates] == [("partition", "yz")]
    fitted = fit.fit(d, r, passes=1)
    assert abs(fitted.offsets[0] - x_true) < 0.03
    assert fitted.score.weighted_iou > 0.85
