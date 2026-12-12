"""Rugby union pitch model (World Rugby Law 1) and top-down drawing.

Coordinate system (metres):
    X: along the length, 0 = left try line, 100 = right try line
    Y: across the width, 0 = near touchline (camera side), 70 = far touchline
    Z: up
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class Line:
    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    dashed: bool = False
    kind: str = "length"  # "length" (parallel to touch) or "cross" (parallel to try line)


@dataclass
class RugbyPitch:
    length: float = 100.0  # try line to try line
    width: float = 70.0
    in_goal: float = 10.0
    lines: list[Line] = field(default_factory=list)

    def __post_init__(self) -> None:
        L, W, G = self.length, self.width, self.in_goal
        ln = []
        # Touchlines run the full length including in-goal areas.
        ln.append(Line("touch_near", (-G, 0), (L + G, 0)))
        ln.append(Line("touch_far", (-G, W), (L + G, W)))
        ln.append(Line("deadball_left", (-G, 0), (-G, W), kind="cross"))
        ln.append(Line("deadball_right", (L + G, 0), (L + G, W), kind="cross"))
        ln.append(Line("try_left", (0, 0), (0, W), kind="cross"))
        ln.append(Line("try_right", (L, 0), (L, W), kind="cross"))
        ln.append(Line("22_left", (22, 0), (22, W), kind="cross"))
        ln.append(Line("22_right", (L - 22, 0), (L - 22, W), kind="cross"))
        ln.append(Line("10_left", (L / 2 - 10, 0), (L / 2 - 10, W), dashed=True, kind="cross"))
        ln.append(Line("10_right", (L / 2 + 10, 0), (L / 2 + 10, W), dashed=True, kind="cross"))
        ln.append(Line("halfway", (L / 2, 0), (L / 2, W), kind="cross"))
        ln.append(Line("5m_left", (5, 0), (5, W), dashed=True, kind="cross"))
        ln.append(Line("5m_right", (L - 5, 0), (L - 5, W), dashed=True, kind="cross"))
        for y, nm in ((5, "5m_near"), (15, "15m_near"), (W - 15, "15m_far"), (W - 5, "5m_far")):
            ln.append(Line(nm, (0, y), (L, y), dashed=True))
        self.lines = ln

    def line(self, name: str) -> Line:
        for l in self.lines:
            if l.name == name:
                return l
        raise KeyError(name)

    def contains(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """True for points inside the field of play + in-goal areas (with margin)."""
        xy = np.atleast_2d(xy)
        return (
            (xy[:, 0] >= -self.in_goal - margin)
            & (xy[:, 0] <= self.length + self.in_goal + margin)
            & (xy[:, 1] >= -margin)
            & (xy[:, 1] <= self.width + margin)
        )

    def sample_points(self, step: float = 0.5, names: list[str] | None = None) -> np.ndarray:
        """Dense samples (N, 2) along the pitch lines, used for chamfer refinement."""
        pts = []
        for l in self.lines:
            if names is not None and l.name not in names:
                continue
            p1, p2 = np.array(l.p1), np.array(l.p2)
            n = max(2, int(np.linalg.norm(p2 - p1) / step))
            t = np.linspace(0, 1, n)[:, None]
            pts.append(p1 + t * (p2 - p1))
        return np.concatenate(pts, axis=0)


# ---------------------------------------------------------------- top-down drawing

class RadarCanvas:
    """Maps pitch metres <-> pixels of a stylised top-down pitch image."""

    def __init__(self, pitch: RugbyPitch, px_per_m: float = 8.0, pad: float = 4.0,
                 grass=(38, 74, 42), line=(235, 240, 235), stripe=True):
        self.pitch = pitch
        self.s = px_per_m
        self.pad = pad
        self.grass = grass
        self.line_color = line
        self.stripe = stripe
        self.w = int(round((pitch.length + 2 * pitch.in_goal + 2 * pad) * px_per_m))
        self.h = int(round((pitch.width + 2 * pad) * px_per_m))
        self._base = self._draw_base()

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        x = (xy[:, 0] + self.pitch.in_goal + self.pad) * self.s
        # Far touchline at the top of the image, near touchline at the bottom
        y = (self.pitch.width - xy[:, 1] + self.pad) * self.s
        return np.stack([x, y], axis=1)

    def from_px(self, uv: np.ndarray) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        x = uv[:, 0] / self.s - self.pitch.in_goal - self.pad
        y = self.pitch.width - (uv[:, 1] / self.s - self.pad)
        return np.stack([x, y], axis=1)

    def _draw_base(self) -> np.ndarray:
        p = self.pitch
        img = np.zeros((self.h, self.w, 3), np.uint8)
        img[:] = tuple(int(c * 0.8) for c in self.grass)
        # field + in-goals
        a = self.to_px([(-p.in_goal, p.width)])[0].astype(int)
        b = self.to_px([(p.length + p.in_goal, 0)])[0].astype(int)
        cv2.rectangle(img, tuple(a), tuple(b), self.grass, -1)
        if self.stripe:
            for i, x0 in enumerate(np.arange(0, p.length, 10)):
                if i % 2 == 0:
                    a = self.to_px([(x0, p.width)])[0].astype(int)
                    b = self.to_px([(x0 + 10, 0)])[0].astype(int)
                    c = tuple(min(255, int(v * 1.12)) for v in self.grass)
                    cv2.rectangle(img, tuple(a), tuple(b), c, -1)
        lw = max(1, int(round(self.s / 6)))
        for l in p.lines:
            q1, q2 = self.to_px([l.p1, l.p2]).astype(int)
            if l.dashed:
                _dashed_line(img, q1, q2, self.line_color, lw, dash=int(self.s * 2.0), gap=int(self.s * 1.5))
            else:
                cv2.line(img, tuple(q1), tuple(q2), self.line_color, lw, cv2.LINE_AA)
        # goal posts
        for x in (0, p.length):
            for y in (p.width / 2 - 2.8, p.width / 2 + 2.8):
                c = self.to_px([(x, y)])[0].astype(int)
                cv2.circle(img, tuple(c), max(2, lw + 1), (255, 255, 255), -1, cv2.LINE_AA)
        return img

    def base(self) -> np.ndarray:
        return self._base.copy()


def _dashed_line(img, p1, p2, color, thickness, dash=10, gap=8):
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    d = np.linalg.norm(p2 - p1)
    if d < 1:
        return
    u = (p2 - p1) / d
    t = 0.0
    while t < d:
        a = p1 + u * t
        b = p1 + u * min(t + dash, d)
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), color, thickness, cv2.LINE_AA)
        t += dash + gap
