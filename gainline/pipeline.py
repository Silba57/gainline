"""End-to-end pipeline: video -> detections -> camera -> tracks -> analysis -> renders/exports."""
from __future__ import annotations

import json
import pickle
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .analytics import analyse, build_series, player_stats
from .camera import (CameraModel, calibrate_from_config, draw_pitch_overlay, estimate_heights,
                     track_cameras)
from .detect import load_detections, run_detection
from .pitch import RugbyPitch
from .teams import DARK, LIGHT, REFEREE, TeamClassifier
from .tracker import PitchTracker, feet_covariance


class Pipeline:
    def __init__(self, config_path: str, root: str = "."):
        self.root = Path(root)
        self.cfg = json.loads(Path(config_path).read_text())
        self.name = Path(config_path).stem
        self.out = self.root / "outputs" / self.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.video = str(self.root / self.cfg["video"])
        cap = cv2.VideoCapture(self.video)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        pc = self.cfg.get("pitch", {})
        self.pitch = RugbyPitch(width=pc.get("width", 70.0))
        # people standing past this line (bench, ball boys, stewards on the far side) are not players
        self.max_y = pc.get("max_y", self.pitch.width + 1.0)
        names = self.cfg.get("teams", {})
        self.team_names = {DARK: names.get("dark", {}).get("name", "Sombres"),
                           LIGHT: names.get("light", {}).get("name", "Clairs"), REFEREE: "Arbitre"}

    # ------------------------------------------------------------------ stages
    def detections(self, force=False):
        p = self.out / "detections.pkl"
        if p.exists() and not force:
            return load_detections(p)
        return run_detection(self.video, str(self.root / "models" / self.cfg.get("model", "yolo26m.pt")), p)

    def read_frame(self, idx: int) -> np.ndarray:
        cap = cv2.VideoCapture(self.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        cap.release()
        return fr

    def calibration(self, dets, force=False) -> CameraModel:
        p = self.out / "camera_ref.json"
        if p.exists() and not force:
            return CameraModel.from_dict(json.loads(p.read_text())["camera"])
        c = self.cfg["calibration"]
        f0 = c.get("frame", 0)
        frame = self.read_frame(f0)
        cam, rep, obs, players = calibrate_from_config(frame, c, self.pitch, dets[f0].boxes)
        heights = estimate_heights(cam, players)
        info = {"camera": cam.to_dict(), "line_rms_px": rep, "player_height_median_m": float(np.median(heights)),
                "player_heights_m": [round(float(x), 2) for x in heights],
                "camera_position_m": [round(float(v), 2) for v in cam.C]}
        p.write_text(json.dumps(info, indent=2))
        vis = draw_pitch_overlay(frame, cam, self.pitch, color=(0, 230, 255), thickness=2)
        for pts in obs.values():
            for q in pts[::2]:
                cv2.circle(vis, tuple(q.astype(int)), 1, (255, 0, 255), -1)
        cv2.imwrite(str(self.out / "calibration_check.jpg"), vis)
        print("calibration:", json.dumps({k: v for k, v in info.items() if k != "player_heights_m"}, indent=1))
        return cam

    def cameras(self, dets, cam_ref, force=False) -> list[CameraModel]:
        p = self.out / "cameras.json"
        if p.exists() and not force:
            return [CameraModel.from_dict(d) for d in json.loads(p.read_text())]
        boxes = {i: d.boxes for i, d in enumerate(dets)}
        cc = self.cfg.get("camera", {})
        cams, inl = track_cameras(self.video, cam_ref, self.cfg["calibration"].get("frame", 0), boxes,
                                  zoom=cc.get("zoom", False), ignore_bottom=cc.get("ignore_bottom", 0.27))
        p.write_text(json.dumps([c.to_dict() for c in cams]))
        (self.out / "camera_inliers.json").write_text(json.dumps(inl))
        return cams

    def _candidates(self, det, cam):
        """On-pitch person detections with their pitch position, covariance and height."""
        if len(det.boxes) == 0:
            return None
        b = det.boxes
        feet = np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]])
        xy, cov = feet_covariance(cam, feet)
        hgt = estimate_heights(cam, b)
        keep = ((xy[:, 0] > -self.pitch.in_goal - 1) & (xy[:, 0] < self.pitch.length + self.pitch.in_goal + 1)
                & (xy[:, 1] > 0.4) & (xy[:, 1] < self.max_y) & (hgt > 0.8) & (hgt < 2.7)
                & (b[:, 3] < self.H - 4))  # feet cut off by the frame edge: no ground contact to place them
        return keep, xy, cov, hgt

    def tracks(self, dets, cams, force=False):
        p = self.out / "tracks.pkl"
        if p.exists() and not force:
            return pickle.loads(p.read_bytes())
        feats = []
        cands = []
        for det, cam in zip(dets, cams):
            c = self._candidates(det, cam)
            cands.append(c)
            if c is not None and c[0].any():
                feats.append(det.feats[c[0]])
        clf = TeamClassifier(referee=self.cfg.get("referee_colour", "pink")).fit(np.concatenate(feats))
        tracker = PitchTracker(fps=self.fps)
        records = []
        for f, (det, cam, c) in enumerate(tqdm(list(zip(dets, cams, cands)), desc="track")):
            if c is None:
                tracker.update(np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 4)))
                continue
            keep, xy, cov, hgt = c
            idx = np.where(keep)[0]
            tp = clf.predict_proba(det.feats[idx]) if len(idx) else np.zeros((0, 3))
            matches = tracker.update(xy[idx], cov[idx], det.conf[idx], tp, det.boxes[idx])
            tmap = {t.tid: t for t in tracker.tracks}
            for tid, j in matches:
                t = tmap[tid]
                k = idx[j]
                records.append({"frame": f, "tid": tid, "X": float(xy[k, 0]), "Y": float(xy[k, 1]),
                                "cov": cov[k].tolist(), "kf": [float(t.x[0]), float(t.x[1])], "h": float(hgt[k]),
                                "team": t.team, "box": det.boxes[k].tolist(), "conf": float(det.conf[k])})
        p.write_bytes(pickle.dumps(records))
        return records

    # ------------------------------------------------------------------ run
    def run(self, render=True, force: set[str] = frozenset(), max_frames: int | None = None,
            only: tuple[str, ...] = ("broadcast", "vertical")):
        dets = self.detections("detect" in force)
        cam_ref = self.calibration(dets, "calib" in force)
        cams = self.cameras(dets, cam_ref, "camera" in force or "calib" in force)
        records = self.tracks(dets, cams, bool(force & {"track", "camera", "calib"}))
        series = build_series(records, self.fps)
        n = len(cams) if max_frames is None else min(max_frames, len(cams))
        A = analyse(series, len(cams), self.fps, attack_override=self.cfg.get("attack_override"))
        stats = player_stats(series, self.fps)
        from .export import export_all
        export_all(self, series, A, stats, cams)
        if render:
            self.render(series, A, stats, cams, n, only)
        self.publish_dashboard()
        return series, A, stats, cams

    def publish_dashboard(self, dest: str = "dashboard/data"):
        """Copy what the static dashboard needs, with a light 720p video for the web."""
        import shutil
        d = self.root / dest
        d.mkdir(parents=True, exist_ok=True)
        for f in ["analysis.json", "heatmap_dark.png", "heatmap_light.png", "report.md"]:
            if (self.out / f).exists():
                shutil.copy(self.out / f, d / f)
        src = self.out / "gainline_broadcast.mp4"
        if src.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", "scale=1280:-2", "-c:v", "libx264",
                            "-preset", "slow", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                            str(d / "gainline_broadcast.mp4")], check=True)

    def renderer(self, series, A, stats, cams):
        from .render import Renderer
        src = self.cfg.get("source", {})
        return Renderer(self.pitch, A, series, cams, self.fps, self.team_names, A["episodes"], stats,
                        title="GAINLINE", subtitle=self.cfg.get("subtitle", src.get("title", "")))

    def render(self, series, A, stats, cams, n, only=("broadcast", "vertical")):
        R = self.renderer(series, A, stats, cams)
        outs = {
            "broadcast": (self.out / "gainline_broadcast.mp4", (self.W, self.H), R.broadcast),
            "vertical": (self.out / "gainline_linkedin_4x5.mp4", (1080, 1350), R.vertical),
        }
        outs = {k: v for k, v in outs.items() if k in only}
        procs = {}
        for k, (path, (w, h), _) in outs.items():
            procs[k] = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                 "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        cap = cv2.VideoCapture(self.video)
        snaps = set(self.cfg.get("snapshots", [0, n // 3, n // 2, 2 * n // 3]))
        for f in tqdm(range(n), desc="render"):
            ok, frame = cap.read()
            if not ok:
                break
            for k, (path, size, fn) in outs.items():
                img = fn(frame, f)
                procs[k].stdin.write(img.tobytes())
                if f in snaps:
                    cv2.imwrite(str(self.out / f"snap_{k}_{f:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cap.release()
        for p in procs.values():
            p.stdin.close()
            p.wait()
