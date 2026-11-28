"""Masks (pixels) -> 2D geometry in millimetres."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage import measure

from ..vision.silhouette import mirror_iou


@dataclass
class RadiusProfile:
    z: np.ndarray        # mm, ascending from 0 to H
    r: np.ndarray        # mm, outer radius at each z
    mirror_iou: float
    drawn_aspect: float  # 2 * max r / H from the drawing


def radius_profile(mask: np.ndarray, H_mm: float, step_mm: float | None = None) -> RadiusProfile:
    """Axisymmetric object from its front mask: r(z) = mean of left and right half-widths
    about the best mirror axis, scaled so the drawn height equals H_mm."""
    iou, axis = mirror_iou(mask)
    h, w = mask.shape
    rows = np.arange(h)
    has = mask.any(axis=1)
    left = np.where(has, mask.argmax(axis=1), axis)
    right = np.where(has, w - 1 - mask[:, ::-1].argmax(axis=1), axis)
    half = 0.5 * ((axis - left) + (right - axis)) + 0.5  # +0.5: pixel centres to edges
    half = np.clip(half, 0, None)
    half = ndimage.median_filter(half, size=5, mode="nearest")

    mm_per_px = H_mm / h
    z_px = (h - rows - 0.5)  # row 0 is the top
    z = z_px * mm_per_px
    r = half * mm_per_px
    order = np.argsort(z)
    z, r = z[order], r[order]

    step = step_mm or max(H_mm / 400, 0.1)
    zs = np.arange(0, H_mm + 1e-9, step)
    if zs[-1] < H_mm:
        zs = np.append(zs, H_mm)
    rs = np.interp(zs, z, r)
    return RadiusProfile(zs, rs, iou, float(2 * rs.max() / H_mm))


def square_ends(prof: RadiusProfile, bottom_frac: float = 0.08, top_frac: float = 0.0,
                max_slope: float = 0.5) -> tuple[RadiusProfile, dict]:
    """Drawings show the base edge (and an open rim) as an arc, because the object is seen
    slightly from above. Revolved as-is that gives a rounded, wobbly base. Within a short
    window at each end, find where the outline stops being steeper than max_slope (dr/dz)
    and hold the radius constant from there to the end. Only an outline that widens going
    inward counts as an arc, so a cone or a flared foot is left alone."""
    z, r = prof.z.copy(), prof.r.copy()
    H = float(z[-1])
    span = max(1, int(round(0.01 * len(z))))  # slope measured over ~1 % of H
    info = {}

    def flatten(zz, rr, limit):
        n = int(np.searchsorted(zz, limit))
        for i in range(0, max(0, n - span)):
            slope = (rr[i + span] - rr[i]) / max(zz[i + span] - zz[i], 1e-9)  # >0: widening inward
            if slope <= max_slope:
                if i > 0:
                    rr[:i] = rr[i]
                return float(zz[i])
        return 0.0

    if bottom_frac > 0:
        info["base_squared_mm"] = round(flatten(z, r, bottom_frac * H), 2)
    if top_frac > 0:
        zt, rt = H - z[::-1], r[::-1].copy()
        info["top_squared_mm"] = round(flatten(zt, rt, top_frac * H), 2)
        r = rt[::-1]
    return RadiusProfile(z, r, prof.mirror_iou, float(2 * r.max() / H)), info


def mask_contours_mm(mask: np.ndarray, width_mm: float, height_mm: float,
                     simplify_mm: float = 0.05) -> list[np.ndarray]:
    """All boundary contours of a mask, in mm, image up = +Y, centred on the origin.
    Nesting (holes) is left to an even-odd fill rule downstream."""
    h, w = mask.shape
    sx, sy = width_mm / w, height_mm / h
    padded = np.pad(mask.astype(float), 1)
    out = []
    for c in measure.find_contours(padded, 0.5):
        if len(c) < 4:
            continue
        rows, cols = c[:, 0] - 1, c[:, 1] - 1
        x = (cols + 0.5) * sx - width_mm / 2
        y = (h - rows - 0.5) * sy - height_mm / 2
        pts = np.column_stack([x, y])
        pts = _simplify(pts, simplify_mm)
        if len(pts) >= 3:
            out.append(pts)
    return out


def _simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    from shapely.geometry import LinearRing
    ring = LinearRing(pts)
    s = ring.simplify(tol, preserve_topology=True)
    return np.asarray(s.coords)[:-1]
