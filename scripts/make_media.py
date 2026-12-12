#!/usr/bin/env python3
"""Build the README media (animated WebP + stills) from a rendered clip.

    python scripts/make_media.py uru_chile --start 31 --duration 7 --stills 6 34 54
    python scripts/make_media.py top14_1 --start 12 --duration 7 --dest docs/v1
"""
import argparse
import shutil
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def frames(video: Path, start: float, duration: float, fps: float, width: int):
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * src_fps))
    out = []
    for i in range(int(duration * src_fps)):
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            h = round(f.shape[0] * width / f.shape[1])
            f = cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)
            out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out, 1000.0 * step / src_fps


def webp(video: Path, dst: Path, start, duration, fps=10, width=960, quality=65):
    fr, ms = frames(video, start, duration, fps, width)
    fr[0].save(dst, save_all=True, append_images=fr[1:], duration=round(ms), loop=0, quality=quality, method=6)
    print(f"{dst.relative_to(ROOT)}  {len(fr)} frames  {dst.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", default="uru_chile")
    ap.add_argument("--start", type=float, default=31.0)
    ap.add_argument("--duration", type=float, default=7.0)
    ap.add_argument("--stills", type=float, nargs="*", default=[6, 34, 54], help="seconds")
    ap.add_argument("--dest", default="docs")
    a = ap.parse_args()
    out, docs = ROOT / "outputs" / a.name, ROOT / a.dest
    docs.mkdir(parents=True, exist_ok=True)
    webp(out / "gainline_broadcast.mp4", docs / "hero.webp", a.start, a.duration, width=960)
    webp(out / "gainline_linkedin_4x5.mp4", docs / "linkedin_4x5.webp", a.start, a.duration, width=540)
    cap = cv2.VideoCapture(str(out / "gainline_broadcast.mp4"))
    for t in a.stills:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            cv2.imwrite(str(docs / f"frame_{t:g}s.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 85])
    for f in ("calibration_check.jpg", "heatmap_dark.png", "heatmap_light.png"):
        if (out / f).exists():
            shutil.copy(out / f, docs / f)


if __name__ == "__main__":
    main()
