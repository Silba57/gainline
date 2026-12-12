"""From raw tracks to rugby insight: kinematics, rucks, gain line, defensive line, control."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter
from sklearn.cluster import DBSCAN

from .teams import DARK, LIGHT

MAX_SPEED_KMH = 36.0


# ------------------------------------------------------------------ track smoothing

@dataclass
class TrackSeries:
    tid: int
    team: int
    frames: np.ndarray  # contiguous frame indices (gaps interpolated)
    xy: np.ndarray  # smoothed positions (T, 2)
    vel: np.ndarray  # m/s (T, 2)
    speed: np.ndarray  # km/h (T,), 0.3 s median and 0 where not reliable
    speed_raw: np.ndarray  # km/h (T,) straight from the smoothed derivative
    observed: np.ndarray  # bool (T,) detection present this frame
    boxes: dict[int, np.ndarray] = field(default_factory=dict)
    reliable: np.ndarray | None = None  # bool (T,) speed backed by dense observations

    def at(self, f: int):
        i = f - self.frames[0]
        if 0 <= i < len(self.frames):
            return i
        return None


def rts_smooth(frames: np.ndarray, z: np.ndarray, R: np.ndarray, fps: float, accel_std: float = 3.0,
               gate: float = 13.8, max_reject: int = 3):
    """Constant-velocity Kalman filter + Rauch-Tung-Striebel smoother on the pitch plane.

    frames: (N,) observed frame indices (sorted), z: (N,2) metres, R: (N,2,2) measurement
    covariance propagated from pixel noise. Isolated outliers are gated out; after
    `max_reject` consecutive rejections the filter stops (the tracker most likely swapped
    identities) and the caller restarts a new segment from the first rejected observation.

    Returns full (T,) frame span, smoothed state (T,4) [X, Y, vX, vY], covariance (T,4,4),
    used-observation mask (T,) and the number of observations consumed."""
    dt = 1.0 / fps
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    q = accel_std ** 2
    Q1 = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = Q1
    Q[np.ix_([1, 3], [1, 3])] = Q1
    Hm = np.zeros((2, 4))
    Hm[0, 0] = Hm[1, 1] = 1.0
    full = np.arange(frames[0], frames[-1] + 1)
    T = len(full)
    obs_at = {int(f): i for i, f in enumerate(frames)}
    xf, Pf = np.zeros((T, 4)), np.zeros((T, 4, 4))
    xp, Pp = np.zeros((T, 4)), np.zeros((T, 4, 4))
    used = np.zeros(T, bool)
    x = np.array([z[0, 0], z[0, 1], 0.0, 0.0])
    P = np.diag([R[0, 0, 0], R[0, 1, 1], 9.0, 9.0])
    consumed, rejected, first_rej, last_used = len(frames), 0, None, 0
    for k in range(T):
        if k > 0:
            x = F @ x
            P = F @ P @ F.T + Q
        xp[k], Pp[k] = x, P
        i = obs_at.get(int(full[k]))
        if i is not None:
            S = Hm @ P @ Hm.T + R[i]
            r = z[i] - Hm @ x
            if k == 0 or r @ np.linalg.solve(S, r) < gate:
                K = P @ Hm.T @ np.linalg.inv(S)
                x = x + K @ r
                P = (np.eye(4) - K @ Hm) @ P
                used[k] = True
                rejected, first_rej, last_used = 0, None, k
            else:
                rejected += 1
                first_rej = i if first_rej is None else first_rej
                if rejected >= max_reject:
                    consumed = first_rej
                    break
        xf[k], Pf[k] = x, P
    T = last_used + 1 if consumed < len(frames) else T
    full, xf, Pf, xp, Pp, used = full[:T], xf[:T], Pf[:T], xp[:T], Pp[:T], used[:T]
    xs, Ps = xf.copy(), Pf.copy()
    for k in range(T - 2, -1, -1):
        C = Pf[k] @ F.T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
    return full, xs, Ps, used, consumed


def build_series(records: list[dict], fps: float, min_len: int = 15, max_speed_std_kmh: float = 4.0
                 ) -> dict[int, TrackSeries]:
    """Smooth every track; tracks are split where the smoother detects an identity swap."""
    by_tid: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_tid[r["tid"]].append(r)
    out = {}
    for tid, rs_all in by_tid.items():
        rs_all.sort(key=lambda r: r["frame"])
        fr_all = np.array([r["frame"] for r in rs_all])
        z_all = np.array([[r["X"], r["Y"]] for r in rs_all])
        if "cov" in rs_all[0]:
            # a box whose implied height is not a standing player is cut by an occlusion
            # (typical in rucks and mauls): its feet point is much less trustworthy
            h = np.array([r.get("h", 1.85) for r in rs_all])
            k = np.where(np.abs(h - 1.85) > 0.3, 4.0, 1.5)
            R_all = np.array([r["cov"] for r in rs_all]) * (k ** 2)[:, None, None]
        else:
            R_all = np.tile(np.eye(2) * 0.25, (len(rs_all), 1, 1))
        i0, seg = 0, 0
        while len(rs_all) - i0 >= min_len:
            full, xs, Ps, used, n = rts_smooth(fr_all[i0:], z_all[i0:], R_all[i0:], fps)
            rs = [r for r in rs_all[i0:i0 + n] if r["frame"] <= full[-1]]
            i0 += n
            if len(rs) >= min_len:
                key = tid if seg == 0 else tid + 100000 * seg
                seg += 1
                out[key] = _series(key, rs, full, xs, Ps, fps, max_speed_std_kmh)
    return out


def _series(key, rs, full, xs, Ps, fps, max_speed_std_kmh) -> TrackSeries:
    team = Counter(r["team"] for r in rs).most_common(1)[0][0]
    V = xs[:, 2:]
    sp = np.minimum(np.linalg.norm(V, axis=1) * 3.6, MAX_SPEED_KMH)
    # the smoother knows how uncertain each velocity is: far-side players seen by a
    # 2 m high phone have metre-level depth noise, so their speed is often unknowable
    v_std = np.sqrt(np.maximum(Ps[:, 2, 2] + Ps[:, 3, 3], 0) / 2) * 3.6
    rel = v_std < max_speed_std_kmh
    obs = np.isin(full, [r["frame"] for r in rs])
    sp_r = np.where(rel, median_filter(sp, size=9, mode="nearest"), 0.0)
    boxes = {r["frame"]: np.asarray(r["box"]) for r in rs}
    return TrackSeries(key, int(team), full, xs[:, :2], V, sp_r, sp, obs, boxes, rel)


# ------------------------------------------------------------------ per-frame state

@dataclass
class RuckState:
    active: bool = False
    center: np.ndarray | None = None
    members: list[int] = field(default_factory=list)
    duration: float = 0.0
    kind: str = ""
    episode: int = -1


def frame_players(series: dict[int, TrackSeries], f: int, fps: float, max_unseen: int = 12):
    """Players present at frame f: tid -> (team, xy, vel, speed, box or None)."""
    out = {}
    for tid, s in series.items():
        i = s.at(f)
        if i is None:
            continue
        # skip long interpolated stretches (player hidden for a while)
        lo, hi = max(0, i - max_unseen), min(len(s.frames), i + max_unseen + 1)
        if not s.observed[lo:hi].any():
            continue
        out[tid] = (s.team, s.xy[i], s.vel[i], float(s.speed[i]), s.boxes.get(f))
    return out


def detect_ruck(players: dict, eps: float = 2.3, min_samples: int = 4):
    pts, tids, teams = [], [], []
    for tid, (team, xy, *_rest) in players.items():
        if team in (DARK, LIGHT):
            pts.append(xy)
            tids.append(tid)
            teams.append(team)
    if len(pts) < min_samples:
        return None
    pts = np.array(pts)
    lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(pts)
    best = None
    for c in set(lab) - {-1}:
        idx = np.where(lab == c)[0]
        tm = [teams[i] for i in idx]
        if tm.count(DARK) >= 1 and tm.count(LIGHT) >= 1 and len(idx) >= min_samples:
            if best is None or len(idx) > len(best):
                best = idx
    if best is None:
        return None
    return pts[best].mean(0), [tids[i] for i in best], [teams[i] for i in best]


def analyse(series: dict[int, TrackSeries], n_frames: int, fps: float, gap_threshold: float = 10.0,
            gap_zone: float = 25.0, pitch_width: float = 70.0, attack_override: int | None = None,
            jump_m: float = 3.5) -> dict:
    """Frame-by-frame tactical analysis."""
    frames = []
    ruck = RuckState()
    on_count, off_count = 0, 0
    episode = -1
    gain_x, gain_age = None, 1e9
    episodes: list[dict] = []
    # pass 1: rucks
    raw = []
    for f in range(n_frames):
        P = frame_players(series, f, fps)
        r = detect_ruck(P)
        raw.append((P, r))
    jump = 0
    ref = None
    for f, (P, r) in enumerate(raw):
        if r is not None:
            on_count += 1
            off_count = 0
        else:
            off_count += 1
            on_count = 0
        # a sustained jump of the cluster centre away from a slow reference (a rolling maul
        # drifts ~0.5 m/s, a new breakdown appears metres away) = the ball was recycled
        if ruck.active and r is not None and ref is not None and np.linalg.norm(r[0] - ref) > jump_m:
            jump += 1
        else:
            jump = 0
        if r is not None:
            ref = r[0].copy() if (ref is None or not ruck.active) else 0.97 * ref + 0.03 * r[0]
        if ruck.active and jump >= 6:
            ref = r[0].copy()
            episodes[-1]["end"] = f - jump
            episodes[-1]["centers"] = episodes[-1]["centers"][:-jump] or episodes[-1]["centers"]
            episode += 1
            ruck.episode = episode
            ruck.duration = jump / fps
            ruck.center = r[0].copy()
            episodes.append({"id": episode, "start": f - jump + 1, "end": f, "centers": []})
            jump = 0
        if not ruck.active and on_count >= 6:
            ruck.active = True
            episode += 1
            ruck.episode = episode
            ruck.duration = on_count / fps
            episodes.append({"id": episode, "start": f - on_count + 1, "end": f, "centers": []})
        elif ruck.active and off_count >= 12:
            ruck.active = False
            episodes[-1]["end"] = f - off_count
        if ruck.active:
            ruck.duration += 1 / fps
            if r is not None:
                c, members, teams = r
                ruck.center = c if ruck.center is None else 0.8 * ruck.center + 0.2 * c
                ruck.members = members
                ruck.kind = "Mêlée" if (len(members) >= 12 and teams.count(DARK) >= 5 and teams.count(LIGHT) >= 5) else "Regroupement"
                episodes[-1]["centers"].append(c.tolist())
            episodes[-1]["end"] = f
            gain_x, gain_age = float(ruck.center[0]), 0
        else:
            ruck.center = None
            gain_age += 1
        frames.append({"players": P, "ruck": RuckState(ruck.active, None if ruck.center is None else ruck.center.copy(),
                                                        list(ruck.members), ruck.duration, ruck.kind, ruck.episode)
                       if ruck.active else None,
                       "gain_x": gain_x if gain_age < 4 * fps else None})
    # merge breakdowns too short to be real into the previous one
    merged: list[dict] = []
    for ep in episodes:
        if merged and ep["start"] == merged[-1]["end"] + 1 and (ep["end"] - ep["start"] + 1) < fps:
            merged[-1]["end"] = ep["end"]
            merged[-1]["centers"] += ep["centers"]
            for fr in frames[ep["start"]:ep["end"] + 1]:
                if fr["ruck"] is not None:
                    fr["ruck"].episode = merged[-1]["id"]
        else:
            merged.append(ep)
    # isolated blips (e.g. players crossing at the very end of the clip) are not breakdowns
    kept = []
    for ep in merged:
        if (ep["end"] - ep["start"] + 1) < 0.8 * fps:
            for fr in frames[ep["start"]:ep["end"] + 1]:
                fr["ruck"] = None
        else:
            kept.append(ep)
    merged = kept
    for i, ep in enumerate(merged):
        for fr in frames[ep["start"]:ep["end"] + 1]:
            if fr["ruck"] is not None and fr["ruck"].episode == ep["id"]:
                fr["ruck"].episode = i
        ep["id"] = i
    episodes = merged
    k = max(1, int(fps))
    for ep in episodes:
        ep["duration"] = (ep["end"] - ep["start"] + 1) / fps
        cs = np.array(ep["centers"]) if ep["centers"] else None
        ep["center"] = cs.mean(0).tolist() if cs is not None else None
        # where the breakdown started and finished (1 s averages) -> ground gained
        ep["x_start"] = float(cs[:k, 0].mean()) if cs is not None else None
        ep["x_end"] = float(cs[-k:, 0].mean()) if cs is not None else None
        ep.pop("centers")

    # pass 2: who attacks? (per ruck episode: the attacking side is deeper behind the ruck)
    attack_by_episode = {}
    for ep in episodes:
        if ep["center"] is None:
            continue
        cx = ep["center"][0]
        depth = {DARK: [], LIGHT: []}
        side = {DARK: [], LIGHT: []}
        for f in range(ep["start"], ep["end"] + 1):
            fr = frames[f]
            members = set(fr["ruck"].members) if fr["ruck"] else set()
            for tid, (team, xy, *_r) in fr["players"].items():
                if team in depth and tid not in members and abs(xy[0] - cx) < 30:
                    side[team].append(np.sign(xy[0] - cx))
                    depth[team].append(abs(xy[0] - cx))
        if not depth[DARK] or not depth[LIGHT]:
            continue
        # robust depth: 75th percentile (backs) of each team
        d_dark, d_light = np.percentile(depth[DARK], 75), np.percentile(depth[LIGHT], 75)
        att = DARK if d_dark > d_light else LIGHT
        attack_by_episode[ep["id"]] = {"attack": att, "dir": {DARK: float(np.mean(side[DARK])), LIGHT: float(np.mean(side[LIGHT]))},
                                       "depth": {DARK: float(d_dark), LIGHT: float(d_light)}}
        ep["attack"] = att
        # attackers stand behind the breakdown, so they push towards -dir
        sgn = np.sign(attack_by_episode[ep["id"]]["dir"][att]) or 1.0
        ep["gain_m"] = float((ep["x_start"] - ep["x_end"]) * sgn) if ep["x_start"] is not None else None
    # pass 3: defensive line, gaps, ground gained, per frame
    episodes_by_id = {e["id"]: e for e in episodes}
    current_attack = attack_override
    team_dir = {DARK: -1.0, LIGHT: 1.0}
    for f, fr in enumerate(frames):
        ep = fr["ruck"].episode if fr["ruck"] else None
        if attack_override is None and ep is not None and ep in attack_by_episode:
            current_attack = attack_by_episode[ep]["attack"]
            team_dir = attack_by_episode[ep]["dir"]
        fr["attack"] = current_attack
        fr["defline"] = None
        fr["phase_gain"] = fr["total_gain"] = None
        if current_attack is not None and fr["ruck"] is not None and fr["ruck"].center is not None:
            sgn = np.sign(team_dir.get(current_attack, 1.0)) or 1.0
            x_now = fr["ruck"].center[0]
            ep_d = episodes_by_id.get(fr["ruck"].episode)
            if ep_d is not None and ep_d.get("x_start") is not None:
                fr["phase_gain"] = float((ep_d["x_start"] - x_now) * sgn)
            first = next((e for e in episodes if e.get("attack") == current_attack and e.get("x_start") is not None), None)
            if first is not None:
                fr["total_gain"] = float((first["x_start"] - x_now) * sgn)
        P = fr["players"]
        if current_attack is None or fr["gain_x"] is None:
            continue
        defense = LIGHT if current_attack == DARK else DARK
        gx = fr["gain_x"]
        s = np.sign(team_dir.get(defense, 1.0)) or 1.0  # side of the ruck the defence stands on
        members = set(fr["ruck"].members) if fr["ruck"] else set()
        nodes = []
        for tid, (team, xy, vel, sp, box) in P.items():
            if team != defense or tid in members:
                continue
            off = (xy[0] - gx) * s
            if -2.0 <= off <= 14.0:
                nodes.append((tid, xy))
        if len(nodes) < 2:
            continue
        nodes.sort(key=lambda n: n[1][1])
        pts = np.array([n[1] for n in nodes])
        segs, gaps = [], []
        for a, b, ta, tb in zip(pts[:-1], pts[1:], nodes[:-1], nodes[1:]):
            d = float(np.linalg.norm(b - a))
            # the ruck itself fills the space between the two closest defenders around it
            if fr["ruck"] is not None and fr["ruck"].center is not None:
                rc = fr["ruck"].center
                if min(a[1], b[1]) < rc[1] < max(a[1], b[1]) and abs(rc[0] - (a[0] + b[0]) / 2) < 6:
                    segs.append((a, b, d, "ruck"))
                    continue
            # only spaces close to the breakdown are exploitable by the next carry
            rc_y = fr["ruck"].center[1] if (fr["ruck"] is not None and fr["ruck"].center is not None) else None
            near = rc_y is None or abs((a[1] + b[1]) / 2 - rc_y) < gap_zone
            kind = "gap" if (d > gap_threshold and near) else "ok"
            segs.append((a, b, d, kind))
            if kind == "gap":
                gaps.append({"a": a.tolist(), "b": b.tolist(), "width": d, "between": [ta[0], tb[0]]})
        vx = [P[t][2][0] * s * -1 for t, _ in nodes]  # positive = moving up towards the attack
        fr["defline"] = {"team": defense, "nodes": [n[0] for n in nodes], "points": pts.tolist(),
                         "segments": [(a.tolist(), b.tolist(), d, k) for a, b, d, k in segs], "gaps": gaps,
                         "line_speed": float(np.median(vx)), "spread_x": float(np.std(pts[:, 0]))}
    return {"frames": frames, "episodes": episodes, "attack_by_episode": attack_by_episode}


# ------------------------------------------------------------------ summary statistics

def player_stats(series: dict[int, TrackSeries], fps: float, sprint_kmh: float = 18.0) -> list[dict]:
    out = []
    for tid, s in series.items():
        if s.team not in (DARK, LIGHT) or len(s.frames) < fps:
            continue
        # distance only where the position is trustworthy (depth noise would add fake metres)
        step = np.linalg.norm(np.diff(s.xy, axis=0), axis=1)
        ok = s.reliable[1:] & s.reliable[:-1] & (s.speed_raw[1:] > 1.0)
        dist = float(step[ok].sum())
        top_i = int(np.argmax(s.speed))  # s.speed is already robust (see build_series)
        fast = (s.speed > sprint_kmh).astype(int)
        out.append({"tid": tid, "team": s.team, "frames": [int(s.frames[0]), int(s.frames[-1])],
                    "seconds": len(s.frames) / fps, "seen_ratio": float(s.observed.mean()),
                    "distance_m": dist, "top_speed_kmh": float(s.speed[top_i]),
                    "avg_speed_kmh": float(s.speed_raw[s.reliable].mean()) if s.reliable.any() else 0.0,
                    "sprints": int(np.sum(np.diff(fast) == 1)), "top_speed_frame": int(s.frames[top_i])})
    return sorted(out, key=lambda d: -d["top_speed_kmh"])


def control_map(players: dict, canvas_w: int, canvas_h: int, to_px, from_px, step: int = 4):
    """Voronoi-style space control raster: team index of nearest player for each cell."""
    pts, teams = [], []
    for tid, (team, xy, *_r) in players.items():
        if team in (DARK, LIGHT):
            pts.append(xy)
            teams.append(team)
    if len(pts) < 2:
        return None
    pts = np.array(pts)
    teams = np.array(teams)
    gx, gy = np.meshgrid(np.arange(0, canvas_w, step) + step / 2, np.arange(0, canvas_h, step) + step / 2)
    world = from_px(np.column_stack([gx.ravel(), gy.ravel()]))
    d = np.linalg.norm(world[:, None, :] - pts[None], axis=2)
    nearest = teams[np.argmin(d, axis=1)].reshape(gx.shape)
    near_d = d.min(axis=1).reshape(gx.shape)
    return nearest, near_d
