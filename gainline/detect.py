"""Player detection (YOLO) + jersey colour features for every frame of a video."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PERSON, BALL = 0, 32
N_FEATS = 16


@dataclass
class FrameDetections:
    boxes: np.ndarray  # (N, 4) xyxy
    conf: np.ndarray  # (N,)
    feats: np.ndarray  # (N, D) jersey colour descriptor
    balls: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))  # (M, 5) xyxy + conf


def jersey_features(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Colour descriptor of the shirt area of a player box.

    [L, a, b medians, dark %, white %, pink/magenta %, red %] + 8-bin hue histogram
    + [neon %] (fluorescent yellow-green, a common referee kit).
    Grass pixels are ignored so the background does not leak into the descriptor
    (except for the neon test, which is brighter and more saturated than any grass).
    """
    x1, y1, x2, y2 = box.astype(int)
    w, h = x2 - x1, y2 - y1
    cx1, cx2 = x1 + int(0.25 * w), x2 - int(0.25 * w)
    cy1, cy2 = y1 + int(0.15 * h), y1 + int(0.50 * h)
    crop = frame[max(cy1, 0):max(cy2, 1), max(cx1, 0):max(cx2, 1)]
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return np.zeros(N_FEATS, np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    # fluorescent kits saturate the sensor under floodlights: very bright, pale yellow-green
    # (grass of the same hue never gets that bright)
    neon = np.mean((H >= 25) & (H <= 55) & (S > 30) & (V > 215))
    grass = (H > 30) & (H < 90) & (S > 50) & (V > 40)
    keep = ~grass
    if keep.sum() < 4:
        keep = np.ones_like(grass)
    H, S, V, lab = H[keep], S[keep], V[keep], lab[keep]
    dark = np.mean(V < 70)
    white = np.mean((S < 50) & (V > 150))
    pink = np.mean(((H > 140) | (H < 8)) & (S > 90) & (V > 90) & ~((H < 8) & (S > 150) & (V < 150)))
    red = np.mean(((H < 10) | (H > 170)) & (S > 120) & (V > 60) & (V < 200))
    colourful = (S > 60) & (V > 60)
    hist = np.histogram(H[colourful], bins=8, range=(0, 180))[0].astype(np.float32)
    hist = hist / max(1, len(H))
    med = np.median(lab, axis=0) / 255.0
    return np.concatenate([med, [dark, white, pink, red], hist, [neon]]).astype(np.float32)


def run_detection(video_path: str, model_path: str, out_path: str | Path, imgsz: int = 1920,
                  conf: float = 0.3, ball_conf: float = 0.15, device: str | None = None,
                  max_frames: int | None = None) -> list[FrameDetections]:
    import torch
    from ultralytics import YOLO

    if device is None:  # CUDA GPU, Apple Silicon GPU, or CPU
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        n = min(n, max_frames)
    out: list[FrameDetections] = []
    for _ in tqdm(range(n), desc="detect"):
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=imgsz, conf=min(conf, ball_conf), classes=[PERSON, BALL],
                          device=device, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy()
        c = r.boxes.conf.cpu().numpy()
        k = r.boxes.cls.cpu().numpy().astype(int)
        pm = (k == PERSON) & (c >= conf)
        bm = (k == BALL) & (c >= ball_conf)
        boxes, confs = b[pm], c[pm]
        feats = np.stack([jersey_features(frame, bb) for bb in boxes]) if len(boxes) else np.zeros((0, N_FEATS), np.float32)
        balls = np.column_stack([b[bm], c[bm]]) if bm.any() else np.zeros((0, 5))
        out.append(FrameDetections(boxes, confs, feats, balls))
    cap.release()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        pickle.dump(out, fh)
    return out


def load_detections(path: str | Path) -> list[FrameDetections]:
    with open(path, "rb") as fh:
        return pickle.load(fh)
