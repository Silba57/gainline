"""Broadcast-style rendering: ground-projected overlays, HUD, tactical radar."""
from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .camera import CameraModel
from .pitch import RadarCanvas, RugbyPitch
from .teams import DARK, LIGHT, REFEREE

# ------------------------------------------------------------------ style

def _hex(h: str) -> tuple[int, int, int]:  # -> BGR
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


COL = {
    DARK: _hex("#FF8C42"),  # orange
    LIGHT: _hex("#4CC9F0"),  # cyan
    REFEREE: _hex("#C77DFF"),  # lavender
    "gain": _hex("#FFD60A"),
    "gap": _hex("#FF2E63"),
    "ruck": _hex("#FFFFFF"),
    "panel": (18, 16, 14),
    "text": (245, 245, 245),
    "muted": (170, 170, 170),
}

FONT_DIRS = ["/System/Library/Fonts/Avenir Next Condensed.ttc", "/System/Library/Fonts/Avenir Next.ttc"]


class Fonts:
    def __init__(self):
        self.cache = {}

    def get(self, size: int, weight: str = "bold") -> ImageFont.FreeTypeFont:
        key = (size, weight)
        if key not in self.cache:
            idx = {"bold": 0, "demi": 2, "medium": 5, "regular": 7, "heavy": 8}[weight]
            font = None
            for p in FONT_DIRS:
                if os.path.exists(p):
                    try:
                        font = ImageFont.truetype(p, size, index=idx)
                        break
                    except OSError:
                        pass
            if font is None:
                try:
                    font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
                except OSError:
                    font = ImageFont.load_default()
            self.cache[key] = font
        return self.cache[key]


FONTS = Fonts()


def fmt(v: float, nd: int = 1) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def rgb(c):
    return (c[2], c[1], c[0])


# ------------------------------------------------------------------ text layer

class TextLayer:
    """Collects text/pill draw calls and renders them with PIL in one go."""

    def __init__(self):
        self.items = []

    def text(self, xy, s, size=22, color=COL["text"], weight="bold", anchor="la", stroke=0):
        self.items.append(("text", xy, s, size, color, weight, anchor, stroke))

    def pill(self, xy, s, size=20, fg=(20, 20, 20), bg=COL["text"], weight="bold", anchor="mm", pad=(10, 5),
             alpha=235, radius=None, outline=None):
        self.items.append(("pill", xy, s, size, fg, bg, weight, anchor, pad, alpha, radius, outline))

    def dot(self, xy, r, color):
        self.items.append(("dot", xy, r, color))

    def legend(self, x_right, y, entries, size=17):
        """Right-aligned row of coloured dots + labels: entries = [(label, colour), ...]."""
        f = FONTS.get(size, "demi")
        x = x_right
        for label, col in reversed(entries):
            w = f.getlength(label)
            self.text((x, y), label, size=size, color=col, anchor="ra", weight="demi")
            self.dot((x - w - 10, y + size * 0.55), size * 0.3, col)
            x -= w + 34

    def render(self, img: np.ndarray) -> np.ndarray:
        if not self.items:
            return img
        base = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
        over = Image.new("RGBA", base.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        for it in self.items:
            if it[0] == "dot":
                _, (x, y), r, color = it
                d.ellipse((x - r, y - r, x + r, y + r), fill=rgb(color) + (255,))
            elif it[0] == "text":
                _, xy, s, size, color, weight, anchor, stroke = it
                f = FONTS.get(size, weight)
                d.text(xy, s, font=f, fill=rgb(color) + (255,), anchor=anchor,
                       stroke_width=stroke, stroke_fill=(0, 0, 0, 200))
            else:
                _, xy, s, size, fg, bg, weight, anchor, pad, alpha, radius, outline = it
                f = FONTS.get(size, weight)
                x0, y0, x1, y1 = d.textbbox(xy, s, font=f, anchor=anchor)
                r = radius if radius is not None else (y1 - y0 + 2 * pad[1]) // 2
                box = (x0 - pad[0], y0 - pad[1], x1 + pad[0], y1 + pad[1])
                d.rounded_rectangle(box, r, fill=rgb(bg) + (alpha,),
                                    outline=None if outline is None else rgb(outline) + (255,), width=2)
                d.text(xy, s, font=f, fill=rgb(fg) + (255,), anchor=anchor)
        out = Image.alpha_composite(base, over).convert("RGB")
        return cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------ geometry helpers

def ground_points(cam: CameraModel, xy: np.ndarray, w: int, h: int, margin: float = 1.5):
    xy = np.atleast_2d(xy)
    uv, z = cam.project(np.column_stack([xy, np.zeros(len(xy))]))
    ok = (z > 1.0) & (uv[:, 0] > -margin * w) & (uv[:, 0] < (1 + margin) * w) & (uv[:, 1] > -margin * h) & (uv[:, 1] < (1 + margin) * h)
    return uv, ok


def ground_circle(cam, c, r, w, h, n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)])
    uv, ok = ground_points(cam, pts, w, h)
    return uv if ok.all() else None


def dashed_polyline(img, pts, color, thickness, dash=14, gap=10):
    pts = np.asarray(pts, float)
    acc, on = 0.0, True
    for a, b in zip(pts[:-1], pts[1:]):
        seg = np.linalg.norm(b - a)
        if seg < 1e-6:
            continue
        u = (b - a) / seg
        t = 0.0
        while t < seg:
            step = (dash if on else gap) - acc
            e = min(seg, t + step)
            if on:
                cv2.line(img, tuple((a + u * t).astype(int)), tuple((a + u * e).astype(int)), color, thickness, cv2.LINE_AA)
            acc += e - t
            if acc >= (dash if on else gap) - 1e-6:
                acc, on = 0.0, not on
            t = e


def blend(dst, layer, alpha, mask=None):
    if mask is None:
        cv2.addWeighted(layer, alpha, dst, 1 - alpha, 0, dst)
    else:
        m = mask.astype(bool)
        dst[m] = (layer[m].astype(np.float32) * alpha + dst[m].astype(np.float32) * (1 - alpha)).astype(np.uint8)


def clip_polygon(poly: np.ndarray, xmin, xmax, ymin, ymax) -> np.ndarray:
    """Sutherland-Hodgman clipping of a polygon against an axis-aligned rectangle."""
    def clip(pts, inside, inter):
        out = []
        for i in range(len(pts)):
            cur, prev = pts[i], pts[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(inter(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(inter(prev, cur))
        return out

    def ix(x0):
        return lambda p, q: (x0, p[1] + (q[1] - p[1]) * (x0 - p[0]) / (q[0] - p[0] + 1e-12))

    def iy(y0):
        return lambda p, q: (p[0] + (q[0] - p[0]) * (y0 - p[1]) / (q[1] - p[1] + 1e-12), y0)

    pts = [tuple(p) for p in poly]
    for inside, inter in ((lambda p: p[0] >= xmin, ix(xmin)), (lambda p: p[0] <= xmax, ix(xmax)),
                          (lambda p: p[1] >= ymin, iy(ymin)), (lambda p: p[1] <= ymax, iy(ymax))):
        pts = clip(pts, inside, inter)
        if not pts:
            return np.zeros((0, 2))
    return np.array(pts)


def camera_footprint(cam: CameraModel, w: int, h: int, pitch: RugbyPitch, bottom_ignore: float = 0.0):
    """Ground polygon (metres) seen by the camera."""
    # horizon: image row where ground points go to infinity -> use rows below it
    Hi = np.linalg.inv(cam.H)
    hl = Hi[2]  # third row: w' = hl . (u, v, 1) ; horizon where w' = 0
    ys = []
    for u in (0, w):
        v_h = -(hl[0] * u + hl[2]) / hl[1] if abs(hl[1]) > 1e-12 else -1e9
        ys.append(v_h)
    top = max(0.0, max(ys) + 12)
    bot = h * (1 - bottom_ignore)
    if top >= bot:
        return np.zeros((0, 2))
    n = 20
    border = ([(u, top) for u in np.linspace(0, w, n)] + [(w, v) for v in np.linspace(top, bot, n)] +
              [(u, bot) for u in np.linspace(w, 0, n)] + [(0, v) for v in np.linspace(bot, top, n)])
    g = cam.image_to_pitch(np.array(border))
    return clip_polygon(g, -pitch.in_goal - 3, pitch.length + pitch.in_goal + 3, -3, pitch.width + 3)


# ------------------------------------------------------------------ renderer

class Renderer:
    def __init__(self, pitch: RugbyPitch, analysis: dict, series: dict, cams: list[CameraModel], fps: float,
                 team_names: dict, episodes: list[dict], stats: list[dict], title: str, subtitle: str):
        self.pitch = pitch
        self.A = analysis
        self.series = series
        self.cams = cams
        self.fps = fps
        self.names = team_names
        self.episodes = episodes
        self.stats = stats
        self.title = title
        self.subtitle = subtitle
        # compact display ids, numbered by first appearance
        order = sorted(series.values(), key=lambda s: s.frames[0])
        self.disp = {s.tid: i + 1 for i, s in enumerate(order)}
        self.n_frames = len(cams)
        self.topspeed_running = self._running_top_speed()

    def _running_top_speed(self):
        best = [(0.0, None)] * self.n_frames
        cur = (0.0, None)
        for f in range(self.n_frames):
            fr = self.A["frames"][f]
            for tid, (team, xy, vel, sp, box) in fr["players"].items():
                if team in (DARK, LIGHT) and sp > cur[0]:
                    cur = (sp, tid)
            best[f] = cur
        return best

    # .......................................................... on-video overlays
    def overlay(self, frame: np.ndarray, f: int, tl: TextLayer, scale: float = 1.0) -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]
        cam = self.cams[f]
        fr = self.A["frames"][f]
        P = fr["players"]
        lw = max(1, int(round(2 * scale)))

        # gain line (under everything)
        if fr["gain_x"] is not None:
            ys = np.linspace(0, self.pitch.width, 141)
            uv, ok = ground_points(cam, np.column_stack([np.full_like(ys, fr["gain_x"]), ys]), w, h)
            uv = uv[ok]
            if len(uv) > 1:
                glow = img.copy()
                cv2.polylines(glow, [uv.astype(np.int32)], False, COL["gain"], lw * 5, cv2.LINE_AA)
                blend(img, glow, 0.25)
                dashed_polyline(img, uv, COL["gain"], lw + 1, dash=int(22 * scale), gap=int(12 * scale))
                # label at the far end of the visible part
                vis = uv[(uv[:, 0] > 60) & (uv[:, 0] < w - 60) & (uv[:, 1] > 60) & (uv[:, 1] < h - 60)]
                if len(vis):
                    p = vis[np.argmin(vis[:, 1])]
                    tl.pill((p[0], p[1] - 22 * scale), "LIGNE D'AVANTAGE", size=int(17 * scale), fg=(20, 20, 20),
                            bg=COL["gain"])

        # trails
        trail = img.copy()
        for tid, (team, xy, vel, sp, box) in P.items():
            if team not in (DARK, LIGHT) or sp < 7:
                continue
            s = self.series[tid]
            i = s.at(f)
            pts = s.xy[max(0, i - 36):i + 1]
            if len(pts) < 3:
                continue
            uv, ok = ground_points(cam, pts, w, h)
            if not ok.all():
                continue
            n = len(uv)
            for k in range(1, n):
                th = max(1, int(round((1 + 4 * k / n) * scale)))
                cv2.line(trail, tuple(uv[k - 1].astype(int)), tuple(uv[k].astype(int)), COL[team], th, cv2.LINE_AA)
        blend(img, trail, 0.7)

        # defensive line
        dl = fr.get("defline")
        if dl is not None:
            layer = img.copy()
            for a, b, d, kind in dl["segments"]:
                ab = np.array([a, b])
                seg = np.column_stack([np.linspace(ab[0, 0], ab[1, 0], 12), np.linspace(ab[0, 1], ab[1, 1], 12)])
                uv, ok = ground_points(cam, seg, w, h)
                if not ok.all():
                    continue
                if kind == "gap":
                    cv2.polylines(layer, [uv.astype(np.int32)], False, COL["gap"], lw * 4, cv2.LINE_AA)
                elif kind == "ok":
                    cv2.polylines(layer, [uv.astype(np.int32)], False, COL[dl["team"]], lw * 2, cv2.LINE_AA)
            blend(img, layer, 0.85)
            placed = []
            for g in sorted(dl["gaps"], key=lambda g: -g["width"])[:2]:
                m = (np.array(g["a"]) + np.array(g["b"])) / 2
                uv, ok = ground_points(cam, m[None], w, h, margin=0)
                if not (ok[0] and 0 < uv[0, 0] < w and 0 < uv[0, 1] < h):
                    continue
                p = (uv[0, 0], uv[0, 1] + 26 * scale)
                if any(abs(p[0] - q[0]) < 190 * scale and abs(p[1] - q[1]) < 34 * scale for q in placed):
                    continue
                placed.append(p)
                tl.pill(p, f"INTERVALLE {fmt(g['width'])} m", size=int(17 * scale), fg=(255, 255, 255), bg=COL["gap"])

        # ruck
        rk = fr["ruck"]
        if rk is not None and rk.center is not None:
            ring = ground_circle(cam, rk.center, 3.2, w, h)
            if ring is not None:
                layer = img.copy()
                cv2.fillPoly(layer, [ring.astype(np.int32)], (255, 255, 255))
                blend(img, layer, 0.12)
                dashed_polyline(img, np.vstack([ring, ring[:1]]), COL["ruck"], lw, dash=int(10 * scale), gap=int(7 * scale))
                top, z = cam.project(np.array([[rk.center[0], rk.center[1], 3.4]]))
                if z[0] > 0:
                    tl.pill((top[0, 0], top[0, 1]), f"{rk.kind.upper()} {rk.episode + 1} · {fmt(rk.duration)} s",
                            size=int(19 * scale), fg=(20, 20, 20), bg=(255, 255, 255))
                    g = fr.get("phase_gain")
                    if g is not None and abs(g) >= 0.5:
                        tl.pill((top[0, 0], top[0, 1] - 34 * scale), f"{'+' if g > 0 else '−'}{fmt(abs(g))} m",
                                size=int(18 * scale), fg=(20, 20, 20), bg=COL["gain"])

        # player ellipses (ground-projected discs) + tags
        layer = img.copy()
        tags = []
        for tid, (team, xy, vel, sp, box) in P.items():
            if team not in COL:
                continue
            ring = ground_circle(cam, xy, 0.75, w, h, n=36)
            if ring is None:
                continue
            col = COL[team]
            cv2.fillPoly(layer, [ring.astype(np.int32)], col)
            cv2.polylines(img, [ring.astype(np.int32)], True, col, lw + 1, cv2.LINE_AA)
            head, z = cam.project(np.array([[xy[0], xy[1], 2.15]]))
            if z[0] > 0:
                tags.append((head[0], team, tid, sp))
        blend(img, layer, 0.35)
        # declutter: players bound in the breakdown get no tag, and only the official nearest
        # to the action is labelled (assistant referees wear the same colour)
        members = set(rk.members) if rk is not None else set()
        refs = [t for t, (team, *_r) in P.items() if team == REFEREE]
        focus = rk.center if (rk is not None and rk.center is not None) else None
        main_ref = None
        if refs:
            main_ref = refs[0] if focus is None else min(refs, key=lambda t: np.linalg.norm(P[t][1] - focus))
        placed = []  # (x, y, half-width, half-height) of tags already drawn

        def free(x, y, hw, hh):
            if any(abs(x - a) < hw + b and abs(y - c) < hh + d for a, c, b, d in placed):
                return False
            placed.append((x, y, hw, hh))
            return True

        # nearest players first (lower in the image): they win the space when tags collide
        for (hx, hy), team, tid, sp in sorted(tags, key=lambda t: -t[0][1]):
            if not (0 <= hx < w and 0 <= hy < h):
                continue
            if team == REFEREE:
                if tid == main_ref and free(hx, hy, 34 * scale, 10 * scale):
                    tl.pill((hx, hy), "ARBITRE", size=int(13 * scale), fg=(255, 255, 255), bg=COL[REFEREE], pad=(6, 3))
                continue
            if tid in members:
                continue
            label = f"{self.disp.get(tid, tid)}"
            if not free(hx, hy, (5 * len(label) + 8) * scale, 10 * scale):
                continue
            tl.pill((hx, hy), label, size=int(15 * scale), fg=(15, 15, 15), bg=COL[team], pad=(7, 2))
            if sp >= 14:
                tl.pill((hx, hy - 24 * scale), f"{sp:.0f} km/h", size=int(13 * scale), fg=(255, 255, 255),
                        bg=(25, 25, 25), pad=(6, 2), alpha=210)
        return img

    # .......................................................... radar
    def radar(self, f: int, px_per_m: float = 4.0, voronoi: bool = True, fov: bool = True,
              canvas: RadarCanvas | None = None, labels: bool = True) -> np.ndarray:
        rc = canvas or RadarCanvas(self.pitch, px_per_m=px_per_m)
        img = rc.base()
        fr = self.A["frames"][f]
        P = fr["players"]
        s = rc.s
        if voronoi:
            from .analytics import control_map
            cm = control_map(P, rc.w, rc.h, rc.to_px, rc.from_px, step=max(2, int(s)))
            if cm is not None:
                nearest, near_d = cm
                step = max(2, int(s))
                lay = np.zeros_like(img)
                lay[:] = 0
                small = np.zeros(nearest.shape + (3,), np.uint8)
                small[nearest == DARK] = COL[DARK]
                small[nearest == LIGHT] = COL[LIGHT]
                mask_small = (near_d < 10).astype(np.uint8)
                big = cv2.resize(small, (nearest.shape[1] * step, nearest.shape[0] * step), interpolation=cv2.INTER_NEAREST)[:rc.h, :rc.w]
                mbig = cv2.resize(mask_small, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST)
                big = cv2.GaussianBlur(big, (0, 0), s * 0.6)
                hh, ww = big.shape[:2]
                sub = img[:hh, :ww]
                blend(sub, big, 0.33, mbig)
        if fov:
            fp = camera_footprint(self.cams[f], 1920, 1080, self.pitch, bottom_ignore=0.0)
            if len(fp) >= 3:
                poly = rc.to_px(fp).astype(np.int32)
                lay = img.copy()
                cv2.fillPoly(lay, [poly], (255, 255, 255))
                blend(img, lay, 0.10)
                cv2.polylines(img, [poly], True, (230, 230, 230), 1, cv2.LINE_AA)
                cam_px = rc.to_px(self.cams[f].C[None, :2])[0]
                cv2.circle(img, tuple(np.clip(cam_px, 0, [rc.w - 1, rc.h - 1]).astype(int)), max(3, int(s * 0.8)),
                           (255, 255, 255), -1, cv2.LINE_AA)
        if fr["gain_x"] is not None:
            a, b = rc.to_px([(fr["gain_x"], 0), (fr["gain_x"], self.pitch.width)]).astype(int)
            dashed_polyline(img, np.array([a, b]), COL["gain"], max(1, int(s / 3)), dash=int(s * 1.6), gap=int(s))
        dl = fr.get("defline")
        if dl is not None:
            for a, b, d, kind in dl["segments"]:
                if kind == "ruck":
                    continue
                pa, pb = rc.to_px([a, b]).astype(int)
                cv2.line(img, tuple(pa), tuple(pb), COL["gap"] if kind == "gap" else COL[dl["team"]],
                         max(1, int(s / (2.2 if kind == "gap" else 3.5))), cv2.LINE_AA)
        rk = fr["ruck"]
        if rk is not None and rk.center is not None:
            c = rc.to_px(rk.center[None])[0].astype(int)
            cv2.circle(img, tuple(c), int(3.2 * s), (255, 255, 255), max(1, int(s / 4)), cv2.LINE_AA)
        for tid, (team, xy, vel, sp, box) in P.items():
            if team not in COL:
                continue
            c = rc.to_px(xy[None])[0]
            r = max(3, int(s * 0.95))
            # velocity arrow
            if team in (DARK, LIGHT) and sp > 6:
                tip = rc.to_px((xy + vel * 0.6)[None])[0]
                cv2.line(img, tuple(c.astype(int)), tuple(tip.astype(int)), COL[team], max(1, int(s / 4)), cv2.LINE_AA)
            cv2.circle(img, tuple(c.astype(int)), r + 1, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(c.astype(int)), r, COL[team], -1, cv2.LINE_AA)
        return img

    # .......................................................... HUD / compositions
    def phase_label(self, f):
        fr = self.A["frames"][f]
        if fr["ruck"] is not None:
            return fr["ruck"].kind.upper(), (255, 255, 255)
        return "JEU OUVERT", _hex("#06D6A0")

    def broadcast(self, frame: np.ndarray, f: int) -> np.ndarray:
        h, w = frame.shape[:2]
        tl = TextLayer()
        img = self.overlay(frame, f, tl)
        fr = self.A["frames"][f]
        # top-left brand panel
        panel = img.copy()
        cv2.rectangle(panel, (24, 22), (560, 150), COL["panel"], -1)
        cv2.rectangle(panel, (w - 470, 22), (w - 24, 244), COL["panel"], -1)
        blend(img, panel, 0.72)
        cv2.rectangle(img, (24, 22), (30, 150), COL["gain"], -1)
        tl.text((48, 30), "GAINLINE", size=46, weight="heavy")
        tl.text((262, 46), "AI RUGBY ANALYTICS", size=20, color=COL["gain"], weight="demi")
        tl.text((48, 86), self.subtitle, size=20, color=COL["muted"], weight="medium")
        phase, pc = self.phase_label(f)
        tl.pill((48, 132), phase, size=20, fg=(15, 15, 15), bg=pc, anchor="lm", pad=(12, 5))
        tl.text((548, 132), f"{f / self.fps:05.1f} s".replace(".", ","), size=20, color=COL["text"], anchor="rm", weight="demi")
        # top-right stats
        x0, y = w - 450, 38
        att = fr.get("attack")
        if att is not None:
            de = LIGHT if att == DARK else DARK
            self._kv(tl, img, x0, y, "ATTAQUE", self.names[att], COL[att]); y += 34
            dl = fr.get("defline")
            dtxt = self.names[de]
            if dl is not None:
                dtxt += f" · {len(dl['nodes'])} alignés"
            self._kv(tl, img, x0, y, "DÉFENSE", dtxt, COL[de]); y += 34
            if dl is not None:
                ls = dl["line_speed"]
                self._kv(tl, img, x0, y, "MONTÉE DÉF.", f"{fmt(ls)} m/s", None)
            y += 34
            tg = fr.get("total_gain")
            if tg is not None:
                self._kv(tl, img, x0, y, "TERRAIN GAGNÉ", f"{'+' if tg >= 0 else '−'}{fmt(abs(tg))} m", None,
                         color=COL["gain"])
            y += 34
        else:
            y += 136
        sp, tid = self.topspeed_running[f]
        if tid is not None:
            team = self.series[tid].team
            self._kv(tl, img, x0, y, "VITESSE MAX", f"{fmt(sp)} km/h  · n°{self.disp[tid]}", COL[team]); y += 34
        n_vis = sum(1 for t in fr["players"].values() if t[0] in (DARK, LIGHT))
        self._kv(tl, img, x0, y, "JOUEURS SUIVIS", f"{n_vis}", None)
        # radar bottom-right
        rad = self.radar(f, px_per_m=4.0)
        rh, rw = rad.shape[:2]
        x1, y1 = w - rw - 24, h - rh - 24
        frame_box = img.copy()
        cv2.rectangle(frame_box, (x1 - 10, y1 - 44), (x1 + rw + 10, y1 + rh + 10), COL["panel"], -1)
        blend(img, frame_box, 0.78)
        img[y1:y1 + rh, x1:x1 + rw] = rad
        tl.text((x1, y1 - 36), "VUE TACTIQUE 2D", size=20, weight="demi")
        tl.legend(x1 + rw, y1 - 34, [(self.names[LIGHT], COL[LIGHT]), (self.names[DARK], COL[DARK])])
        # timeline bottom-left
        self._timeline(img, tl, 24, h - 58, x1 - 60, f)
        return tl.render(img)

    def _kv(self, tl, img, x, y, k, v, dot, color=COL["text"]):
        tl.text((x, y), k, size=18, color=COL["muted"], weight="demi")
        if dot is not None:
            tl.dot((x + 177, y + 12), 7, dot)
            tl.text((x + 192, y - 2), v, size=22, weight="bold", color=color)
        else:
            tl.text((x + 170, y - 2), v, size=22, weight="bold", color=color)

    def _timeline(self, img, tl, x0, y0, x1, f):
        n = self.n_frames
        bar = img.copy()
        cv2.rectangle(bar, (x0, y0 - 30), (x1, y0 + 34), COL["panel"], -1)
        blend(img, bar, 0.7)
        tl.text((x0 + 12, y0 - 26), "CHRONOLOGIE DES PHASES", size=15, color=COL["muted"], weight="demi")
        tl.legend(x1 - 12, y0 - 26, [("JEU OUVERT", _hex("#06D6A0")), ("REGROUPEMENT", (235, 235, 235))], size=15)
        bx0, bx1, by = x0 + 12, x1 - 12, y0 + 6
        cv2.rectangle(img, (bx0, by), (bx1, by + 14), _hex("#06D6A0"), -1)
        for ep in self.episodes:
            a = int(bx0 + (bx1 - bx0) * ep["start"] / n)
            b = int(bx0 + (bx1 - bx0) * (ep["end"] + 1) / n)
            cv2.rectangle(img, (a, by), (b, by + 14), (235, 235, 235), -1)
            cv2.line(img, (a, by - 2), (a, by + 16), COL["panel"], 3)
            g = ep.get("gain_m")
            lab = f"R{ep['id'] + 1}" + (f"  {'+' if g >= 0 else '−'}{fmt(abs(g))} m" if g is not None else "")
            if b - a > 70:
                tl.text(((a + b) / 2, by + 7), lab, size=12, color=(25, 25, 25), anchor="mm", weight="bold")
        px = int(bx0 + (bx1 - bx0) * f / max(1, n - 1))
        cv2.line(img, (px, by - 6), (px, by + 20), COL["gain"], 3, cv2.LINE_AA)

    def vertical(self, frame: np.ndarray, f: int, W: int = 1080, H: int = 1350) -> np.ndarray:
        """4:5 layout for LinkedIn: header, annotated video, big tactical radar."""
        out = np.zeros((H, W, 3), np.uint8)
        out[:] = (14, 12, 11)
        tl_top = TextLayer()
        vid = self.overlay(frame, f, tl_top, scale=1.6)  # read on a phone after downscaling
        vid = tl_top.render(vid)
        vh = int(W * frame.shape[0] / frame.shape[1])
        vid = cv2.resize(vid, (W, vh), interpolation=cv2.INTER_AREA)
        header = 96
        out[header:header + vh] = vid
        rc = RadarCanvas(self.pitch, px_per_m=(W - 16) / (self.pitch.length + 2 * self.pitch.in_goal + 8))
        rad = self.radar(f, canvas=rc)
        ry = header + vh + 8
        rh = min(rad.shape[0], H - ry - 8)
        rx = (W - rad.shape[1]) // 2
        out[ry:ry + rh, rx:rx + rad.shape[1]] = rad[:rh]
        tl = TextLayer()
        cv2.rectangle(out, (24, 22), (30, 74), COL["gain"], -1)
        tl.text((44, 18), "GAINLINE", size=44, weight="heavy")
        tl.text((262, 34), "AI RUGBY ANALYTICS", size=20, color=COL["gain"], weight="demi")
        tl.text((44, 66), self.subtitle, size=17, color=COL["muted"], weight="medium")
        phase, pc = self.phase_label(f)
        rk0 = self.A["frames"][f]["ruck"]
        if rk0 is not None:
            phase = f"{phase} {rk0.episode + 1}"
        tl.pill((W - 30, 34), phase, size=20, fg=(15, 15, 15), bg=pc, anchor="rm", pad=(12, 5))
        tl.text((W - 30, 62), f"{f / self.fps:05.1f} s".replace(".", ","), size=18, color=COL["muted"], anchor="ra")
        fr = self.A["frames"][f]
        # stat chips on the radar
        chips = []
        att = fr.get("attack")
        if att is not None:
            chips.append((f"ATTAQUE · {self.names[att]}", COL[att]))
        dl = fr.get("defline")
        if dl is not None:
            chips.append((f"MONTÉE DÉF. {fmt(dl['line_speed'])} m/s", (240, 240, 240)))
            if dl["gaps"]:
                chips.append((f"INTERVALLE {fmt(max(g['width'] for g in dl['gaps']))} m", COL["gap"]))
        tg = fr.get("total_gain")
        if tg is not None:
            chips.append((f"TERRAIN {'+' if tg >= 0 else '−'}{fmt(abs(tg))} m", COL["gain"]))
        sp, tid = self.topspeed_running[f]
        if tid is not None:
            chips.append((f"VMAX {fmt(sp)} km/h", COL[self.series[tid].team]))
        cx = 20
        for txt, col in chips:
            tl.pill((cx, ry + rh - 26), txt, size=17, fg=(15, 15, 15), bg=col, anchor="lm", pad=(10, 5))
            cx += 22 + int(FONTS.get(17).getlength(txt)) + 20
        tl.legend(W - 20, ry + 10, [(self.names[LIGHT], COL[LIGHT]), (self.names[DARK], COL[DARK])])
        return tl.render(out)
