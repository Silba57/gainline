"""Exports: analysis.json (dashboard data), heatmaps, summary statistics."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .pitch import RadarCanvas
from .render import COL, camera_footprint
from .teams import DARK, LIGHT, REFEREE

TEAM_KEY = {DARK: "dark", LIGHT: "light", REFEREE: "referee"}


def _r(v, nd=2):
    return None if v is None else round(float(v), nd)


def hexcol(bgr):
    return "#{:02X}{:02X}{:02X}".format(bgr[2], bgr[1], bgr[0])


def summarise(pipe, series, A, stats, disp) -> dict:
    fps = pipe.fps
    frames = A["frames"]
    n = len(frames)
    stats = [p for p in stats if p["seconds"] >= 2.0]  # ignore fragments
    teams = {}
    for t in (DARK, LIGHT):
        ps = [p for p in stats if p["team"] == t]
        att_frames = sum(1 for fr in frames if fr.get("attack") == t)
        dl = [fr["defline"] for fr in frames if fr.get("defline") and fr["defline"]["team"] == t]
        teams[TEAM_KEY[t]] = {
            "name": pipe.team_names[t],
            "color": hexcol(COL[t]),
            "players_tracked": len(ps),
            "distance_total_m": _r(sum(p["distance_m"] for p in ps), 0),
            "top_speed_kmh": _r(max([p["top_speed_kmh"] for p in ps], default=0), 1),
            "sprints": int(sum(p["sprints"] for p in ps)),
            "attack_share": _r(att_frames / max(1, sum(1 for fr in frames if fr.get("attack") is not None)), 3),
            "defence_line_speed_ms": _r(np.median([d["line_speed"] for d in dl]) if dl else None, 2),
            "defence_gap_share": _r(np.mean([bool(d["gaps"]) for d in dl]) if dl else None, 3),
            "defence_max_gap_m": _r(max([g["width"] for d in dl for g in d["gaps"]], default=0), 1),
            "defenders_in_line_avg": _r(np.mean([len(d["nodes"]) for d in dl]) if dl else None, 1),
        }
    eps = A["episodes"]
    bd_frames = sum(1 for fr in frames if fr["ruck"] is not None)
    tg = [fr.get("total_gain") for fr in frames if fr.get("total_gain") is not None]
    top = stats[0] if stats else None
    att = Counter(e.get("attack") for e in eps if e.get("attack") is not None).most_common(1)
    rel = np.concatenate([s.reliable for s in series.values()]) if series else np.zeros(1)
    cam = json.loads((pipe.out / "camera_ref.json").read_text())
    per_frame = [sum(1 for v in fr["players"].values() if v[0] in (DARK, LIGHT)) for fr in frames]
    return {
        "duration_s": _r(n / fps, 1),
        "attack_team": TEAM_KEY.get(att[0][0]) if att else None,
        "ground_gained_m": _r(tg[-1], 1) if tg else None,
        "breakdowns": len(eps),
        "breakdown_time_share": _r(bd_frames / n, 3),
        "phases": [{"id": e["id"] + 1, "start_s": _r(e["start"] / fps, 1), "end_s": _r((e["end"] + 1) / fps, 1),
                    "duration_s": _r(e["duration"], 1), "x_start_m": _r(e.get("x_start"), 1),
                    "x_end_m": _r(e.get("x_end"), 1), "gain_m": _r(e.get("gain_m"), 1),
                    "speed_ms": _r(e["gain_m"] / e["duration"], 2) if e.get("gain_m") is not None and e["duration"] > 0 else None,
                    "attack": TEAM_KEY.get(e.get("attack"))} for e in eps],
        "teams": teams,
        "fastest_player": None if top is None else {"id": disp[top["tid"]], "team": TEAM_KEY[top["team"]],
                                                    "speed_kmh": _r(top["top_speed_kmh"], 1),
                                                    "at_s": _r(top["top_speed_frame"] / fps, 1)},
        "tracking": {
            "tracks": len(series),
            "tracks_over_2s": len(stats),
            "players_per_frame_avg": _r(np.mean(per_frame), 1),
            "reliable_speed_share": _r(rel.mean(), 3),
            "camera_position_m": cam.get("camera_position_m"),
            "camera_focal_px": _r(cam["camera"]["f"], 0),
            "calibration_line_rms_px": {k: _r(v, 2) for k, v in cam.get("line_rms_px", {}).items()},
            "player_height_median_m": _r(cam.get("player_height_median_m"), 2),
        },
    }


def heatmap(pipe, series, team, px_per_m=6.0):
    rc = RadarCanvas(pipe.pitch, px_per_m=px_per_m)
    acc = np.zeros((rc.h, rc.w), np.float32)
    for s in series.values():
        if s.team != team:
            continue
        uv = rc.to_px(s.xy).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < rc.w) & (uv[:, 1] >= 0) & (uv[:, 1] < rc.h)
        np.add.at(acc, (uv[ok, 1], uv[ok, 0]), 1.0)
    acc = cv2.GaussianBlur(acc, (0, 0), px_per_m * 2.2)
    if acc.max() > 0:
        acc /= acc.max()
    base = rc.base()
    cmap = cv2.applyColorMap((acc * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = np.clip(acc * 1.4, 0, 0.85)[..., None]
    out = (cmap * a + base * (1 - a)).astype(np.uint8)
    return out


def export_all(pipe, series, A, stats, cams):
    out: Path = pipe.out
    order = sorted(series.values(), key=lambda s: s.frames[0])
    disp = {s.tid: i + 1 for i, s in enumerate(order)}
    frames_json = []
    for f, fr in enumerate(A["frames"]):
        players = [[disp[tid], int(team), _r(xy[0], 1), _r(xy[1], 1), _r(sp, 1)]
                   for tid, (team, xy, vel, sp, box) in fr["players"].items() if tid in disp]
        rk = fr["ruck"]
        dl = fr.get("defline")
        fp = camera_footprint(cams[f], pipe.W, pipe.H, pipe.pitch)
        frames_json.append({
            "p": players,
            "r": None if rk is None or rk.center is None else [_r(rk.center[0], 1), _r(rk.center[1], 1), rk.kind, _r(rk.duration, 1)],
            "g": _r(fr["gain_x"], 1),
            "a": fr.get("attack"),
            "e": None if rk is None else rk.episode + 1,
            "tg": _r(fr.get("total_gain"), 1),
            "pg": _r(fr.get("phase_gain"), 1),
            "d": None if dl is None else {"t": dl["team"], "pts": [[_r(x, 1), _r(y, 1)] for x, y in dl["points"]],
                                          "gaps": [{"a": [_r(v, 1) for v in g["a"]], "b": [_r(v, 1) for v in g["b"]],
                                                    "w": _r(g["width"], 1)} for g in dl["gaps"]],
                                          "ls": _r(dl["line_speed"], 2)},
            "fov": [[_r(x, 1), _r(y, 1)] for x, y in fp] if f % 3 == 0 else None,
        })
    summary = summarise(pipe, series, A, stats, disp)
    players = [{**{k: (_r(v, 2) if isinstance(v, float) else v) for k, v in s.items() if k != "tid"},
                "id": disp[s["tid"]], "team": TEAM_KEY[s["team"]]} for s in stats if s["seconds"] >= 2.0]
    data = {
        "meta": {"name": pipe.name, "fps": pipe.fps, "n_frames": len(A["frames"]), "width": pipe.W, "height": pipe.H,
                 "source": pipe.cfg.get("source", {}), "subtitle": pipe.cfg.get("subtitle", ""),
                 "teams": {TEAM_KEY[t]: {"name": pipe.team_names[t], "color": hexcol(COL[t])} for t in (DARK, LIGHT, REFEREE)},
                 "colors": {"gain": hexcol(COL["gain"]), "gap": hexcol(COL["gap"])},
                 "pitch": {"length": pipe.pitch.length, "width": pipe.pitch.width, "in_goal": pipe.pitch.in_goal},
                 "camera": json.loads((out / "camera_ref.json").read_text())},
        "summary": summary,
        "players": players,
        "frames": frames_json,
    }
    (out / "analysis.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    (out / "summary.json").write_text(json.dumps({"summary": summary, "players": players}, ensure_ascii=False, indent=2))
    for t in (DARK, LIGHT):
        cv2.imwrite(str(out / f"heatmap_{TEAM_KEY[t]}.png"), heatmap(pipe, series, t))
    return data
