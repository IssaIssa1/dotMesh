"""Render a built part program as F13 would label it: per pixel, the label of the nearest
surface. A plain z-buffer in numpy; the meshes are a few thousand triangles."""
from __future__ import annotations

import numpy as np

from .camera import Camera
from .parts import Built


def label_map(b: Built, cam: Camera, size: tuple[int, int], frame_scale: float = 1.0) -> np.ndarray:
    """(h, w) int16: index into b.labels, -1 for background. `frame_scale` renders at a
    different resolution than the camera was fitted at (0.25 -> a quarter-size image)."""
    w, h = size
    tris = [b.triangles]
    labs = [b.tri_label]
    for t, lab in b.extra:
        tris.append(t)
        labs.append(np.full(len(t), b.labels.index(lab), np.int16))
    tris = np.concatenate(tris)
    labs = np.concatenate(labs)

    uv, z = cam.project(tris.reshape(-1, 3))
    uv = uv.reshape(-1, 3, 2) * frame_scale
    z = z.reshape(-1, 3)
    depth = np.full((h, w), np.inf)
    out = np.full((h, w), -1, np.int16)

    x0 = np.clip(np.floor(uv[:, :, 0].min(1)).astype(int), 0, w)
    x1 = np.clip(np.ceil(uv[:, :, 0].max(1)).astype(int) + 1, 0, w)
    y0 = np.clip(np.floor(uv[:, :, 1].min(1)).astype(int), 0, h)
    y1 = np.clip(np.ceil(uv[:, :, 1].max(1)).astype(int) + 1, 0, h)
    (ax, ay), (bx, by), (cx, cy) = uv[:, 0].T, uv[:, 1].T, uv[:, 2].T
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    for i in np.nonzero((np.abs(area) > 1e-9) & (x1 > x0) & (y1 > y0) & (z.min(1) > 0))[0]:
        xs = np.arange(x0[i], x1[i]) + 0.5
        ys = np.arange(y0[i], y1[i]) + 0.5
        px, py = np.meshgrid(xs, ys)
        w0 = ((bx[i] - px) * (cy[i] - py) - (by[i] - py) * (cx[i] - px)) / area[i]
        w1 = ((cx[i] - px) * (ay[i] - py) - (cy[i] - py) * (ax[i] - px)) / area[i]
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        zz = w0 * z[i, 0] + w1 * z[i, 1] + w2 * z[i, 2]
        sub_d = depth[y0[i]:y1[i], x0[i]:x1[i]]
        nearer = inside & (zz < sub_d)
        sub_d[nearer] = zz[nearer]
        out[y0[i]:y1[i], x0[i]:x1[i]][nearer] = labs[i]
    return out


def label_ious(rendered: np.ndarray, labels: list[str], target: dict[str, np.ndarray]) -> dict[str, float]:
    """IoU per F13 label between the render and the drawing's faces with that label."""
    res = {}
    for name, mask in target.items():
        r = rendered == labels.index(name) if name in labels else np.zeros_like(mask)
        u = (r | mask).sum()
        res[name] = float((r & mask).sum() / u) if u else 1.0
    return res
