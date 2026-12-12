"""Multi-object tracking on the pitch plane (metres), not in image space.

Working in world coordinates removes the camera motion entirely: a player standing
still stays still even when the phone pans. Each track is a constant-velocity Kalman
filter whose measurement noise comes from the camera geometry (a 3 px error on the
feet is ~0.1 m close to the camera but several metres on the far side), and the
association cost combines Mahalanobis distance with the team colour, which prevents
most identity swaps between the two teams inside rucks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .camera import CameraModel

CHI2_GATE = 13.8  # 99.9 % for 2 dof


def feet_covariance(cam: CameraModel, feet_px: np.ndarray, sigma_px=(2.5, 4.0)) -> tuple[np.ndarray, np.ndarray]:
    """Pitch position and 2x2 covariance of each feet pixel (first-order propagation)."""
    xy = cam.image_to_pitch(feet_px)
    eps = 1.0
    jx = (cam.image_to_pitch(feet_px + [eps, 0]) - xy) / eps
    jy = (cam.image_to_pitch(feet_px + [0, eps]) - xy) / eps
    J = np.stack([jx, jy], axis=2)  # (N, 2, 2) d(world)/d(pixel)
    S = np.diag(np.square(sigma_px))
    cov = J @ S @ np.transpose(J, (0, 2, 1))
    cov += np.eye(2) * 0.05  # floor: players are not points
    return xy, cov


@dataclass
class Track:
    tid: int
    x: np.ndarray  # [X, Y, vX, vY]
    P: np.ndarray
    team_votes: np.ndarray = field(default_factory=lambda: np.zeros(3))
    hits: int = 1
    misses: int = 0
    age: int = 1
    box: np.ndarray | None = None
    confirmed: bool = False

    @property
    def team(self) -> int:
        if self.team_votes.sum() < 1e-6:
            return -1
        return int(np.argmax(self.team_votes))

    def team_confidence(self) -> float:
        s = self.team_votes.sum()
        return 0.0 if s < 1e-6 else float(self.team_votes.max() / s)


class PitchTracker:
    def __init__(self, fps: float = 30.0, accel_std: float = 4.0, max_misses: int = 45,
                 confirm_hits: int = 4, team_weight: float = 6.0):
        self.dt = 1.0 / fps
        self.q = accel_std
        self.max_misses = max_misses
        self.confirm_hits = confirm_hits
        self.team_weight = team_weight
        self.tracks: list[Track] = []
        self.next_id = 1
        dt = self.dt
        self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        self.Q = G @ G.T * self.q ** 2
        self.Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

    def _predict(self):
        for t in self.tracks:
            t.x = self.F @ t.x
            if t.misses > 5:  # unseen players slow down instead of flying away
                t.x[2:] *= 0.9
            t.P = self.F @ t.P @ self.F.T + self.Q
            t.age += 1

    def _cost(self, tracks, xy, cov, team_p):
        C = np.full((len(tracks), len(xy)), 1e6)
        for i, t in enumerate(tracks):
            S = self.Hm @ t.P @ self.Hm.T + cov  # (N,2,2)
            d = xy - t.x[:2]
            Si = np.linalg.inv(S)
            m2 = np.einsum("ni,nij,nj->n", d, Si, d)
            tv = t.team_votes / max(t.team_votes.sum(), 1e-6)
            if t.team_votes.sum() > 3:
                agree = (team_p * tv).sum(1)  # probability the detection has the track's team
                team_cost = self.team_weight * (1 - agree)
            else:
                team_cost = np.zeros(len(xy))
            c = m2 + team_cost
            c[m2 > CHI2_GATE] = 1e6
            C[i] = c
        return C

    def update(self, xy: np.ndarray, cov: np.ndarray, conf: np.ndarray, team_p: np.ndarray,
               boxes: np.ndarray) -> list[tuple[int, int]]:
        """Returns [(track_id, detection_index)] for confirmed tracks matched this frame."""
        self._predict()
        n = len(xy)
        unmatched_det = set(range(n))
        matched: list[tuple[Track, int]] = []
        # two passes: confident detections first (ByteTrack idea), then the rest
        for sel in (conf >= 0.5, conf < 0.5):
            dets = [j for j in sorted(unmatched_det) if sel[j]]
            trks = [t for t in self.tracks if t not in [m[0] for m in matched]]
            if not dets or not trks:
                continue
            # confirmed tracks get priority by a small cost bonus
            C = self._cost(trks, xy[dets], cov[dets], team_p[dets])
            for i, t in enumerate(trks):
                if not t.confirmed:
                    C[i] += 2.0
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if C[i, j] < 1e5:
                    matched.append((trks[i], dets[j]))
                    unmatched_det.discard(dets[j])
        for t, j in matched:
            S = self.Hm @ t.P @ self.Hm.T + cov[j]
            K = t.P @ self.Hm.T @ np.linalg.inv(S)
            t.x = t.x + K @ (xy[j] - self.Hm @ t.x)
            t.P = (np.eye(4) - K @ self.Hm) @ t.P
            t.team_votes = t.team_votes * 0.995 + team_p[j]
            t.hits += 1
            t.misses = 0
            t.box = boxes[j]
            if t.hits >= self.confirm_hits:
                t.confirmed = True
        matched_ids = {id(t) for t, _ in matched}
        for t in self.tracks:
            if id(t) not in matched_ids:
                t.misses += 1
        # births
        for j in unmatched_det:
            if conf[j] < 0.45:
                continue
            P = np.zeros((4, 4))
            P[:2, :2] = cov[j]
            P[2:, 2:] = np.eye(2) * 9.0
            self.tracks.append(Track(self.next_id, np.array([*xy[j], 0, 0], float), P,
                                     team_votes=team_p[j].copy(), box=boxes[j]))
            self.next_id += 1
        # deaths
        self.tracks = [t for t in self.tracks
                       if t.misses <= (self.max_misses if t.confirmed else 3)]
        return [(t.tid, j) for t, j in matched if t.confirmed]
