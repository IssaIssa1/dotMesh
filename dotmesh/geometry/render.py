"""Render a built part program the way F13 labels a drawing: per pixel, the label (or the
surface) of the nearest triangle. A plain z-buffer in numpy; the meshes are a few
thousand triangles."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .camera import Camera
from .parts import Built

# 26 directions: a triangle's surface is its piece plus the nearest of these to its normal
_DIRS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
_DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)
OPENING_ID = 100000  # surface ids from here up are see-through openings (holes)


def zbuffer(tris: np.ndarray, values: np.ndarray, cam: Camera, size: tuple[int, int],
            frame_scale: float = 1.0, with_depth: bool = False):
    """(h, w) int32 of `values` of the nearest triangle per pixel, -1 for background, and
    with `with_depth` the depth per pixel too (inf for background).
    `frame_scale`: render at a different resolution than the camera was fitted at."""
    w, h = size
    uv, z = cam.project(tris.reshape(-1, 3))
    uv = uv.reshape(-1, 3, 2) * frame_scale
    z = z.reshape(-1, 3)
    depth = np.full((h, w), np.inf)
    out = np.full((h, w), -1, np.int32)

    x0 = np.clip(np.floor(uv[:, :, 0].min(1)).astype(int), 0, w)
    x1 = np.clip(np.ceil(uv[:, :, 0].max(1)).astype(int) + 1, 0, w)
    y0 = np.clip(np.floor(uv[:, :, 1].min(1)).astype(int), 0, h)
    y1 = np.clip(np.ceil(uv[:, :, 1].max(1)).astype(int) + 1, 0, h)
    (ax, ay), (bx, by), (cx, cy) = uv[:, 0].T, uv[:, 1].T, uv[:, 2].T
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    for i in np.nonzero((np.abs(area) > 1e-9) & (x1 > x0) & (y1 > y0) & (z.min(1) > 0))[0]:
        px, py = np.meshgrid(np.arange(x0[i], x1[i]) + 0.5, np.arange(y0[i], y1[i]) + 0.5)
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
        out[y0[i]:y1[i], x0[i]:x1[i]][nearer] = values[i]
    return (out, depth) if with_depth else out


def _all(b: Built) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangles, label index and surface id, the see-through openings included."""
    tris, labs, surf = [b.triangles], [b.tri_label.astype(np.int32)], []
    n = np.cross(b.triangles[:, 1] - b.triangles[:, 0], b.triangles[:, 2] - b.triangles[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    surf.append(b.tri_piece.astype(np.int32) * 32 + np.argmax(n @ _DIRS.T, axis=1))
    for k, (t, lab) in enumerate(b.extra):
        tris.append(t)
        labs.append(np.full(len(t), b.labels.index(lab), np.int32))
        surf.append(np.full(len(t), OPENING_ID + k, np.int32))
    return np.concatenate(tris), np.concatenate(labs), np.concatenate(surf)


def label_map(b: Built, cam: Camera, size: tuple[int, int], frame_scale: float = 1.0) -> np.ndarray:
    """(h, w): index into b.labels, -1 for background."""
    tris, labs, _ = _all(b)
    return zbuffer(tris, labs, cam, size, frame_scale)


def maps(b: Built, cam: Camera, size: tuple[int, int], frame_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Label map and surface map from one z-buffer pass."""
    tris, labs, surf = _all(b)
    idx = zbuffer(tris, np.arange(len(tris), dtype=np.int32), cam, size, frame_scale)
    hit = idx >= 0
    lab = np.full(idx.shape, -1, np.int32)
    srf = np.full(idx.shape, -1, np.int32)
    lab[hit], srf[hit] = labs[idx[hit]], surf[idx[hit]]
    return lab, srf


def edges(ids: np.ndarray) -> np.ndarray:
    """Pixels where the id changes to a neighbour (background counts as an id)."""
    e = np.zeros(ids.shape, bool)
    e[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    e[1:, :] |= ids[1:, :] != ids[:-1, :]
    return e


def chamfer(model_edges: np.ndarray, target_dist: np.ndarray, cap: float) -> float:
    """Mean distance, capped, from the model's edge pixels to the nearest target edge."""
    d = target_dist[model_edges]
    return float(np.minimum(d, cap).mean()) if d.size else cap


def edge_distance(target_edges: np.ndarray) -> np.ndarray:
    return ndimage.distance_transform_edt(~target_edges)


def label_ious(rendered: np.ndarray, labels: list[str], target: dict[str, np.ndarray]) -> dict[str, float]:
    """IoU per F13 label between the render and the drawing's faces with that label."""
    res = {}
    for name, mask in target.items():
        r = rendered == labels.index(name) if name in labels else np.zeros_like(mask)
        u = (r | mask).sum()
        res[name] = float((r & mask).sum() / u) if u else 1.0
    return res
