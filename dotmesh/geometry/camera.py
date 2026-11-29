"""The camera F13's drawing was seen from, fitted together with the tray it shows.

Frame as everywhere else: X across the front, +Y to the back, Z up, base at Z = 0. Sizes
are in units of the tray's top length L = 1 until the spec's millimetres scale them.

Vanishing points are ill-conditioned on the drawings that matter: a tote seen square-on
has front and back rims almost parallel, so the length direction's vanishing point is
near infinity. Instead the camera and a tapered box are fitted at once to two outlines
F13 gives directly: the convex outline of every tray face (a hexagon: two front bottom
corners, two front rim corners, two back rim corners) and the exterior wall face (the
front quad). Twelve-odd corners against nine numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from shapely.geometry import MultiPoint, Polygon

from ..vision.faces import Drawing

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Camera:
    azimuth: float      # rad; 0 looks straight at the front (from -Y towards +Y)
    elevation: float    # rad; above the horizontal
    distance: float     # from the target, in L
    scale: float        # image px per unit of x/z at the image plane
    tx: float           # image position of the target, px
    ty: float
    target: tuple[float, float, float] = (0.0, 0.0, 0.2)
    roll: float = 0.0   # rad, about the viewing direction

    def basis(self):
        t = np.asarray(self.target, float)
        ca, sa, ce, se = np.cos(self.azimuth), np.sin(self.azimuth), np.cos(self.elevation), np.sin(self.elevation)
        eye = t + self.distance * np.array([sa * ce, -ca * ce, se])
        fwd = (t - eye) / np.linalg.norm(t - eye)
        right = np.cross(fwd, UP)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        cr, sr = np.cos(self.roll), np.sin(self.roll)
        return eye, fwd, right * cr + up * sr, up * cr - right * sr

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) points -> (N, 2) image px (x right, y down) and (N,) depth along the view."""
        eye, fwd, right, up = self.basis()
        p = np.asarray(pts, float) - eye
        z = p @ fwd
        zc = np.maximum(z, 1e-6)
        x = self.scale * (p @ right) / zc * self.distance
        y = self.scale * (p @ up) / zc * self.distance
        return np.stack([self.tx + x, self.ty - y], axis=1), z

    def ray(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Image px -> (origin, unit directions) of the rays through them."""
        eye, fwd, right, up = self.basis()
        uv = np.atleast_2d(uv)
        x = (uv[:, 0] - self.tx) / (self.scale * self.distance)
        y = -(uv[:, 1] - self.ty) / (self.scale * self.distance)
        d = fwd[None] + x[:, None] * right[None] + y[:, None] * up[None]
        return eye, d / np.linalg.norm(d, axis=1, keepdims=True)


def lift(cam: Camera, uv: np.ndarray, normal, offset: float) -> np.ndarray:
    """Image px -> the 3D points where their rays meet the plane normal . X = offset."""
    eye, d = cam.ray(np.asarray(uv, float))
    n = np.asarray(normal, float)
    t = (offset - eye @ n) / (d @ n)
    return eye[None] + t[:, None] * d


@dataclass
class Box:
    """Tapered open box: top L x W at Z = H, bottom inset by `inset` on every side."""
    W: float
    H: float
    inset: float
    L: float = 1.0

    def corners(self) -> np.ndarray:
        L, W, H, i = self.L, self.W, self.H, self.inset
        bot = [(-L / 2 + i, -W / 2 + i, 0), (L / 2 - i, -W / 2 + i, 0), (L / 2 - i, W / 2 - i, 0), (-L / 2 + i, W / 2 - i, 0)]
        top = [(-L / 2, -W / 2, H), (L / 2, -W / 2, H), (L / 2, W / 2, H), (-L / 2, W / 2, H)]
        return np.array(bot + top, float)

    def front_face(self) -> np.ndarray:
        c = self.corners()
        return c[[0, 1, 5, 4]]


TRAY_WORDS = ("wall", "floor", "base", "rim", "side", "bottom", "edge", "body", "shell", "tub", "basin")


def tray_labels(d: Drawing) -> list[str]:
    return [lab for lab in d.labels() if any(w in lab.lower() for w in TRAY_WORDS)]


def _iou(a: Polygon, b: Polygon) -> float:
    if a.is_empty or b.is_empty or not a.is_valid or not b.is_valid:
        return 0.0
    u = a.union(b).area
    return a.intersection(b).area / u if u else 0.0


@dataclass
class TrayFit:
    camera: Camera
    box: Box
    iou_outline: float
    iou_front: float


def _unpack(x, base: Camera) -> tuple[Camera, Box]:
    az, el, dist, s, tx, ty, W, H, inset, roll = x
    cam = replace(base, azimuth=az, elevation=el, distance=dist, scale=s, tx=tx, ty=ty,
                  target=(0.0, 0.0, H / 2), roll=roll)
    return cam, Box(W=W, H=H, inset=inset)


def fit_tray(d: Drawing, front_label: str = "exterior wall") -> TrayFit:
    """Fit camera + tapered box to the tray's outline and its front face."""
    labels = tray_labels(d)
    tray = np.zeros(d.size[::-1], bool)
    for lab in labels:
        tray |= d.label_mask(lab)
    ys, xs = np.nonzero(tray)
    outline = MultiPoint(np.stack([xs, ys], 1)[:: max(1, len(xs) // 4000)]).convex_hull
    front_faces = [f.polygon for f in d.faces if f.label == front_label]
    front = max(front_faces, key=lambda p: p.area) if front_faces else None

    x0, y0, x1, y1 = outline.bounds
    w = x1 - x0
    base = Camera(0, 0, 0, 0, 0, 0)
    # start: square-on, 30 degrees down, mild perspective, sized to the outline
    # (at the target's depth one unit of X is `scale` px, so the top length is about w)
    start = np.array([0.0, np.radians(30), 3.0, w * 0.9, (x0 + x1) / 2, (y0 + y1) / 2,
                      0.5, 0.35, 0.03, 0.0])

    def cost(x):
        az, el, dist, s, tx, ty, W, H, inset, roll = x
        if not (0.05 < el < 1.45 and dist > 0.6 and 0.1 < W < 2 and 0.05 < H < 2 and 0 <= inset < min(W, 1) / 3
                and s > 0 and abs(az) < 1.2 and abs(roll) < 0.3):
            return 10.0
        cam, box = _unpack(x, base)
        uv, z = cam.project(box.corners())
        if (z <= 0).any():
            return 10.0
        c = 1 - _iou(MultiPoint(uv).convex_hull, outline)
        if front is not None:
            fuv, _ = cam.project(box.front_face())
            c += 1 - _iou(Polygon(fuv), front)
        return c

    best = None
    for el0 in (np.radians(20), np.radians(35), np.radians(50)):
        for dist0 in (2.0, 4.0):
            x = start.copy()
            x[1], x[2] = el0, dist0
            r = minimize(cost, x, method="Nelder-Mead",
                         options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6, "adaptive": True})
            r = minimize(cost, r.x, method="Powell", options={"maxiter": 4000, "xtol": 1e-4, "ftol": 1e-7})
            if best is None or r.fun < best.fun:
                best = r
    cam, box = _unpack(best.x, base)
    uv, _ = cam.project(box.corners())
    io_out = _iou(MultiPoint(uv).convex_hull, outline)
    io_front = _iou(Polygon(cam.project(box.front_face())[0]), front) if front is not None else 0.0
    return TrayFit(cam, box, round(io_out, 4), round(io_front, 4))
