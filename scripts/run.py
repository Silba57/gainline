#!/usr/bin/env python3
"""Run the GainLine pipeline on a clip.

    python scripts/run.py configs/uru_chile.json            # everything (cached stages are reused)
    python scripts/run.py configs/uru_chile.json --force track --no-render
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gainline.pipeline import Pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--force", nargs="*", default=[], choices=["detect", "calib", "camera", "track"],
                    help="recompute these stages instead of using the cache")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None, help="render only the first N frames")
    ap.add_argument("--only", nargs="+", default=["broadcast", "vertical"], choices=["broadcast", "vertical"],
                    help="which videos to render")
    a = ap.parse_args()
    Pipeline(a.config).run(render=not a.no_render, force=set(a.force), max_frames=a.max_frames, only=tuple(a.only))


if __name__ == "__main__":
    main()
