"""Camera model, calibration from pitch lines + player heights, and per-frame tracking.

The footage is shot from a fixed spot in the stands by a hand-held phone, so the camera
is modelled as a pinhole with a fixed centre C and focal f, whose orientation R(t)
changes from frame to frame (pan / tilt / roll). For a camera that only rotates,
two images are related by a homography H = K R_rel K^-1, which we estimate from
background features (stands, roof, adverts). This gives a full 3D camera per frame,
so we can map image <-> pitch and also project 3D points (e.g. player height).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


# ----------------------------------------------------------------------------- model

@dataclass
class CameraModel:
    f: float
    cx: float
    cy: float
    rvec: np.ndarray  # world -> camera rotation (Rodrigues)
    C: np.ndarray  # camera centre in world coordinates (metres)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.asarray(self.rvec, float))[0]

    @property
    def t(self) -> np.ndarray:
        return -self.R @ np.asarray(self.C, float)

    def project(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> pixels (N,2) and depth (N,)."""
        P = np.atleast_2d(P).astype(float)
        Xc = P @ self.R.T + self.t
        z = Xc[:, 2]
        uv = self.f * Xc[:, :2] / z[:, None] + np.array([self.cx, self.cy])
        return uv, z

    @property
    def H(self) -> np.ndarray:
        """Homography pitch plane (X, Y, 1) -> image (u, v, 1)."""
        R, t = self.R, self.t
        return self.K @ np.column_stack([R[:, 0], R[:, 1], t])

    def image_to_pitch(self, uv: np.ndarray) -> np.ndarray:
        uv = np.atleast_2d(uv).astype(float)
        Hi = np.linalg.inv(self.H)
        p = np.column_stack([uv, np.ones(len(uv))]) @ Hi.T
        return p[:, :2] / p[:, 2:3]

    def pitch_to_image(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy).astype(float)
        p = np.column_stack([xy, np.ones(len(xy))]) @ self.H.T
        return p[:, :2] / p[:, 2:3]

    def above_ground(self) -> "CameraModel":
        """Line residuals cannot tell a camera from its mirror image under the pitch
        (same homography up to sign). Return the physical solution: centre above
        the ground and pitch in front of the lens."""
        if self.C[2] >= 0:
            return self
        M = np.diag([1.0, 1.0, -1.0])
        R = -self.R @ M
        return CameraModel(self.f, self.cx, self.cy, cv2.Rodrigues(R)[0].ravel(), M @ np.asarray(self.C, float))

    def with_rotation(self, R: np.ndarray) -> "CameraModel":
        return CameraModel(self.f, self.cx, self.cy, cv2.Rodrigues(R)[0].ravel(), np.asarray(self.C).copy())

    def to_dict(self) -> dict:
        return {"f": float(self.f), "cx": float(self.cx), "cy": float(self.cy),
                "rvec": [float(v) for v in np.ravel(self.rvec)], "C": [float(v) for v in np.ravel(self.C)]}

    @staticmethod
    def from_dict(d: dict) -> "CameraModel":
        return CameraModel(d["f"], d["cx"], d["cy"], np.array(d["rvec"]), np.array(d["C"]))


def look_at(C, target, f, cx, cy, roll_deg: float = 0.0) -> CameraModel:
    C, target = np.asarray(C, float), np.asarray(target, float)
    fwd = target - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    if roll_deg:
        a = np.deg2rad(roll_deg)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        R = Rz @ R
    return CameraModel(f, cx, cy, cv2.Rodrigues(R)[0].ravel(), C)


# ----------------------------------------------------------------------- line pixels

def line_mask(frame: np.ndarray, boxes: np.ndarray | None = None, tophat: int = 15,
              thresh: int = 35) -> np.ndarray:
    """Binary mask of white pitch-line pixels (on grass, outside player boxes)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((tophat, tophat), np.uint8))
    m = ((th > thresh) & (grass > 0)).astype(np.uint8)
    if boxes is not None:
        for x1, y1, x2, y2 in np.asarray(boxes, int):
            pad = int(0.15 * (x2 - x1)) + 2
            m[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad] = 0
    return m


def pixels_near_line(mask: np.ndarray, p1, p2, tol: float, xrange=None) -> np.ndarray:
    """Mask pixels within `tol` px of the image line p1-p2 (optionally limited in x)."""
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(float)
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    d = p2 - p1
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    dist = np.abs((pts - p1) @ n)
    keep = dist < tol
    if xrange is not None:
        ok = np.zeros(len(pts), bool)
        ranges = xrange if isinstance(xrange[0], (list, tuple)) else [xrange]
        for lo, hi in ranges:
            ok |= (pts[:, 0] >= lo) & (pts[:, 0] <= hi)
        keep &= ok
    return pts[keep]


def refine_line_pixels(pts: np.ndarray, tol: float = 3.0) -> np.ndarray:
    """Robustly fit a line to pts and keep inliers."""
    if len(pts) < 10:
        return pts
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    n = np.array([-vy, vx])
    dist = np.abs((pts - [x0, y0]) @ n)
    return pts[dist < tol]


# ----------------------------------------------------------------------- calibration

def _world_line_homog(p1, p2) -> np.ndarray:
    a = np.array([p1[0], p1[1], 1.0])
    b = np.array([p2[0], p2[1], 1.0])
    return np.cross(a, b)


def calibrate(observations: dict[str, np.ndarray], pitch, init: CameraModel,
              player_boxes: np.ndarray | None = None, player_height: float = 1.83,
              f_prior: tuple[float, float] = (1550.0, 400.0), max_pts_per_line: int = 150,
              fix_f: bool = False) -> tuple[CameraModel, dict]:
    """Fit f, R, C so that projected pitch lines pass through the observed line pixels
    and players standing on the pitch have a plausible height."""
    obs = {}
    rng = np.random.default_rng(0)
    for name, pts in observations.items():
        if len(pts) > max_pts_per_line:
            pts = pts[rng.choice(len(pts), max_pts_per_line, replace=False)]
        obs[name] = (np.column_stack([pts, np.ones(len(pts))]),
                     _world_line_homog(pitch.line(name).p1, pitch.line(name).p2))

    cx, cy = init.cx, init.cy

    def unpack(x):
        f = init.f if fix_f else x[0]
        o = 0 if fix_f else 1
        return CameraModel(f, cx, cy, x[o:o + 3], x[o + 3:o + 6])

    def residuals(x):
        cam = unpack(x)
        H = cam.H
        Hit = np.linalg.inv(H).T
        res = []
        for name, (P, lw) in obs.items():
            li = Hit @ lw
            li = li / np.linalg.norm(li[:2])
            res.append(P @ li)  # signed pixel distance
        if player_boxes is not None and len(player_boxes):
            b = player_boxes
            feet = np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]])
            xy = cam.image_to_pitch(feet)
            head, z = cam.project(np.column_stack([xy, np.full(len(xy), player_height)]))
            hpx = np.maximum(b[:, 3] - b[:, 1], 5)
            res.append(0.5 * (head[:, 1] - b[:, 1]) / (0.08 * hpx) * 3.0)
        if not fix_f:
            res.append(np.array([(cam.f - f_prior[0]) / f_prior[1] * 3.0]))
        return np.concatenate(res)

    x0 = np.concatenate([[] if fix_f else [init.f], np.ravel(init.rvec), np.ravel(init.C)])
    sol = least_squares(residuals, x0, loss="soft_l1", f_scale=3.0, max_nfev=5000)
    cam = unpack(sol.x).above_ground()
    # report per-line RMS error
    report = {}
    Hit = np.linalg.inv(cam.H).T
    for name, (P, lw) in obs.items():
        li = Hit @ lw
        li = li / np.linalg.norm(li[:2])
        report[name] = float(np.sqrt(np.mean((P @ li) ** 2)))
    return cam, report


def calibrate_from_config(frame: np.ndarray, cfg: dict, pitch, person_boxes: np.ndarray):
    """Multi-start calibration of the reference frame from line hints in the clip config."""
    import itertools

    h, w = frame.shape[:2]
    m = line_mask(frame, person_boxes, **cfg.get("mask", {}))
    obs = {}
    for name, l in cfg["lines"].items():
        pts = pixels_near_line(m, l["p1"], l["p2"], l["tol"], l.get("x"))
        obs[name] = refine_line_pixels(pts, l.get("refine", 3.0)) if l.get("refine", 3.0) else pts
    ex = cfg.get("exclude_people", {})
    b = np.asarray(person_boxes).reshape(-1, 4)
    players = b[(b[:, 0] > ex.get("min_x", 0)) & (b[:, 3] < ex.get("max_bottom", h))
                & (b[:, 3] > ex.get("min_bottom", 0))]
    s = cfg.get("search", {})
    f0 = float(cfg.get("f_init", 1550.0))
    f_prior = tuple(cfg.get("f_prior", (f0, 0.26 * f0)))
    best = None
    for psi, xc, hc, yc in itertools.product(s.get("yaw_deg", [0, 20, 40]), s.get("X", [50]),
                                             s.get("height", [3]), s.get("Y", [-10])):
        a = np.deg2rad(psi)
        C = np.array([xc, yc, hc], float)
        init = look_at(C, C + np.array([-np.sin(a) * 30, np.cos(a) * 30, -hc]), f0, w / 2, h / 2)
        try:
            cam, rep = calibrate(obs, pitch, init, None, f_prior=f_prior)
        except Exception:  # pragma: no cover - degenerate start
            continue
        cost = sum(rep.values())
        if best is None or cost < best[0]:
            best = (cost, cam)
    cam, rep = calibrate(obs, pitch, best[1], players, f_prior=f_prior)
    return cam, rep, obs, players


def estimate_heights(cam: CameraModel, boxes: np.ndarray) -> np.ndarray:
    """Height (m) of each person box, assuming feet on the ground."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    xy = cam.image_to_pitch(feet)
    hh = np.arange(0.2, 3.5, 0.01)
    out = []
    for (x, y), bb in zip(xy, boxes):
        v = cam.project(np.column_stack([np.full_like(hh, x), np.full_like(hh, y), hh]))[0][:, 1]
        out.append(hh[np.argmin(np.abs(v - bb[1]))])
    return np.array(out)


# ----------------------------------------------------------------------- tracking

def _rays(K_inv: np.ndarray, pts: np.ndarray) -> np.ndarray:
    r = np.column_stack([pts, np.ones(len(pts))]) @ K_inv.T
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def fit_rotation(K: np.ndarray, p_src: np.ndarray, p_dst: np.ndarray) -> np.ndarray:
    """Best rotation R with dst_ray ~ R @ src_ray (Kabsch on unit bearing vectors)."""
    Ki = np.linalg.inv(K)
    a, b = _rays(Ki, p_src), _rays(Ki, p_dst)
    U, _, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def fit_rotation_zoom(f_src: float, f_init: float, c: np.ndarray, p_src: np.ndarray,
                      p_dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotation R and focal f of the destination view, for a camera that rotates and zooms
    about a fixed centre: p_dst ~ K(f) R K(f_src)^-1 p_src. Kabsch gives the start,
    a robust least-squares refines (R, log f) on the reprojection error."""
    def K(f):
        return np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])

    a = _rays(np.linalg.inv(K(f_src)), p_src)
    R0 = fit_rotation(K(f_init), p_src, p_dst) if abs(f_init - f_src) < 1e-9 else None
    if R0 is None:
        b = _rays(np.linalg.inv(K(f_init)), p_dst)
        U, _, Vt = np.linalg.svd(b.T @ a)
        R0 = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt

    def res(x):
        q = a @ cv2.Rodrigues(x[:3])[0].T
        uv = np.exp(x[3]) * q[:, :2] / q[:, 2:3] + c
        return (uv - p_dst).ravel()

    x0 = np.concatenate([cv2.Rodrigues(R0)[0].ravel(), [np.log(f_init)]])
    sol = least_squares(res, x0, loss="huber", f_scale=1.0, max_nfev=50)
    return cv2.Rodrigues(sol.x[:3])[0], float(np.exp(sol.x[3]))


class RotationTracker:
    """Estimates the camera rotation (and optionally the zoom) of every frame relative to
    the first frame.

    Features (SIFT) are matched against the current keyframe; when the overlap gets
    too small, the previous frame becomes the new keyframe. Moving players are rejected
    by RANSAC and an optional mask (detection boxes, foreground fence). With `zoom=True`
    the focal length is re-estimated for every frame (phone pinch-zoom, broadcast zoom).
    """

    def __init__(self, K: np.ndarray, scale: float = 0.5, min_inliers: int = 120,
                 ignore_bottom: float = 0.27, zoom: bool = False):
        self.K = K
        self.scale = scale
        self.Ks = np.diag([scale, scale, 1.0]) @ K
        self.c = self.Ks[:2, 2].copy()
        self.min_inliers = min_inliers
        self.ignore_bottom = ignore_bottom
        self.zoom = zoom
        self.sift = cv2.SIFT_create(nfeatures=2500)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.key = None  # (feat, R_key, f_key)
        self.prev = None
        self.R = np.eye(3)

    def _features(self, frame, boxes):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        mask = np.full(g.shape, 255, np.uint8)
        if self.ignore_bottom > 0:
            mask[int(g.shape[0] * (1 - self.ignore_bottom)):] = 0
        if boxes is not None:
            for x1, y1, x2, y2 in (np.asarray(boxes) * self.scale).astype(int):
                mask[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = 0
        kp, des = self.sift.detectAndCompute(g, mask)
        pts = np.array([k.pt for k in kp], np.float32) if kp else np.zeros((0, 2), np.float32)
        return pts, des

    def _match(self, a, b):
        (pa, da), (pb, db) = a, b
        if da is None or db is None or len(da) < 8 or len(db) < 8:
            return None
        m = self.matcher.knnMatch(da, db, k=2)
        good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(good) < 12:
            return None
        src = pa[[g.queryIdx for g in good]]
        dst = pb[[g.trainIdx for g in good]]
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if H is None:
            return None
        inl = inl.ravel().astype(bool)
        return src[inl], dst[inl], H

    def _solve(self, res):
        src, dst, H = res
        f_key = self.key[2]
        if not self.zoom:
            return fit_rotation(self.Ks, src, dst), f_key
        # zoom ratio from the homography's linear part (scale of a rotation+zoom map)
        A = np.diag([1, 1, 1.0])
        A[:2, 2] = -self.c
        Hc = A @ H @ np.linalg.inv(A)
        Kk = np.diag([f_key, f_key, 1.0])
        B = Hc @ Kk @ Kk.T @ Hc.T
        f_init = float(np.sqrt(max((B[0, 0] + B[1, 1]) / (2 * B[2, 2]), 1e-6)))
        if not (0.5 * f_key < f_init < 2.0 * f_key):
            f_init = f_key
        return fit_rotation_zoom(f_key, f_init, self.c, src, dst)

    def update(self, frame: np.ndarray, boxes=None) -> tuple[np.ndarray, int, float]:
        """Returns R_rel (rotation from the first frame to this frame), #inliers and the
        focal length (in pixels of the full-resolution frame)."""
        feat = self._features(frame, boxes)
        f_full = self.Ks[0, 0]
        if self.key is None:
            self.key = (feat, np.eye(3), f_full)
            self.prev = (feat, np.eye(3), f_full)
            return np.eye(3), len(feat[0]), f_full / self.scale
        res = self._match(self.key[0], feat)
        n = 0 if res is None else len(res[0])
        if n < self.min_inliers and self.prev is not None:
            # promote previous frame to keyframe and retry
            self.key = self.prev
            res = self._match(self.key[0], feat)
            n = 0 if res is None else len(res[0])
        if res is None or n < 8:
            R, f = self.prev[1], self.prev[2]  # lost: keep previous orientation and zoom
        else:
            R_k2t, f = self._solve(res)
            R = R_k2t @ self.key[1]
        self.prev = (feat, R, f)
        return R, n, f / self.scale


def track_cameras(video_path: str, cam_ref: CameraModel, ref_frame: int = 0, boxes_per_frame=None,
                  progress=True, zoom: bool = False, ignore_bottom: float = 0.27,
                  smooth_f: int = 9) -> list[CameraModel]:
    """Camera model for every frame of the video (the calibrated frame must be `ref_frame`).

    The tracker starts at frame 0 with the reference focal length; with `zoom` the focal
    of every frame is estimated, then rescaled so that the reference frame keeps exactly
    its calibrated focal, and lightly smoothed (zoom changes are slow, noise is not)."""
    f_start = cam_ref.f
    for _ in range(2 if zoom else 1):
        cap = cv2.VideoCapture(video_path)
        frames_R, inl, focal = [], [], []
        K0 = np.array([[f_start, 0, cam_ref.cx], [0, f_start, cam_ref.cy], [0, 0, 1.0]])
        tracker = RotationTracker(K0, zoom=zoom, ignore_bottom=ignore_bottom)
        i = 0
        it = None
        if progress:
            from tqdm import tqdm
            it = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), desc="camera")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            boxes = None if boxes_per_frame is None else boxes_per_frame.get(i)
            R_rel, n, f = tracker.update(frame, boxes)
            frames_R.append(R_rel)
            inl.append(n)
            focal.append(f)
            i += 1
            if it:
                it.update()
        cap.release()
        focal = np.asarray(focal, float)
        ratio = cam_ref.f / focal[ref_frame]
        if abs(ratio - 1) < 0.02:
            break
        # the first frame's focal was a guess: restart from the corrected value so that
        # rotations are estimated with the right intrinsics
        f_start *= ratio
    if zoom and smooth_f > 1:
        from scipy.ndimage import median_filter, uniform_filter1d
        focal = uniform_filter1d(median_filter(focal, smooth_f, mode="nearest"), smooth_f, mode="nearest")
    focal *= cam_ref.f / focal[ref_frame]
    R_ref_rel = frames_R[ref_frame]
    R0 = cam_ref.R
    cams = []
    for R_rel, f in zip(frames_R, focal):
        # camera rotation in world: R_t = R_rel(first->t) @ R_rel(first->ref)^T @ R_ref
        R_t = R_rel @ R_ref_rel.T @ R0
        cams.append(CameraModel(float(f), cam_ref.cx, cam_ref.cy, cv2.Rodrigues(R_t)[0].ravel(),
                                np.asarray(cam_ref.C).copy()))
    return cams, inl


# ----------------------------------------------------------------------- drawing

def draw_pitch_overlay(frame: np.ndarray, cam: CameraModel, pitch, color=(0, 255, 255),
                       thickness: int = 2, step: float = 0.5) -> np.ndarray:
    """Project every pitch line into the frame (useful to check a calibration)."""
    out = frame.copy()
    h, w = frame.shape[:2]
    for l in pitch.lines:
        p1, p2 = np.array(l.p1), np.array(l.p2)
        n = max(2, int(np.linalg.norm(p2 - p1) / step))
        pts = p1 + np.linspace(0, 1, n)[:, None] * (p2 - p1)
        uv, z = cam.project(np.column_stack([pts, np.zeros(len(pts))]))
        ok = (z > 0.5) & (uv[:, 0] > -w) & (uv[:, 0] < 2 * w) & (uv[:, 1] > -h) & (uv[:, 1] < 2 * h)
        uv = uv[ok]
        for a, b in zip(uv[:-1], uv[1:]):
            cv2.line(out, tuple(a.astype(int)), tuple(b.astype(int)), color, thickness, cv2.LINE_AA)
    return out
