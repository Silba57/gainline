#!/usr/bin/env bash
# Download a demo clip from Wikimedia Commons, make the constant-30-fps working copy the
# configs expect, and fetch the YOLO26 weights.
#   bash scripts/get_data.sh             # v2: Uruguay – Chile 2023, NaBUru38, CC BY-SA 4.0 (257 MB)
#   bash scripts/get_data.sh top14_1     # v1: Lyon – Toulouse 2017-18, Benoît Prieur, CC0
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw data/clips models

CLIP=${1:-uru_chile}
case "$CLIP" in
  uru_chile)
    RAW=data/raw/uruguay_chile_4.webm
    URL="https://upload.wikimedia.org/wikipedia/commons/6/62/2023_Rugby_World_Cup_warm-up_matches_-_Uruguay_vs_Chile_-_Video_4.webm"
    SHA=d6a09ef90a4c6dcb87149dc8c469f798044fd38c
    # keep 2.0 s -> 83.3 s of the original: the end is a whip-pan the camera tracker cannot follow
    BEFORE="-ss 2"; AFTER="-frames:v 2440" ;;
  top14_1)
    RAW=data/raw/top14_lyon_toulouse_1.webm
    URL="https://upload.wikimedia.org/wikipedia/commons/a/ad/2017-18_Top_14_Lyon_vs_Toulouse_-_rugby_%C3%A0_15_-_video_1.webm"
    SHA=1c12b4b8136d765e9858581199c5e3eab877f09a
    BEFORE=""; AFTER="" ;;
  *) echo "unknown clip: $CLIP (uru_chile | top14_1)" >&2; exit 1 ;;
esac

[ -f "$RAW" ] || curl -fL -A "gainline-demo/1.0" -o "$RAW" "$URL"
echo "$SHA  $RAW" | shasum -a 1 -c -

# the sources are variable frame rate: resample to 30 fps so frame indices are stable
# shellcheck disable=SC2086
ffmpeg -v error -y $BEFORE -i "$RAW" $AFTER -vf fps=30 -c:v libx264 -crf 17 -preset fast -pix_fmt yuv420p -an \
  "data/clips/$CLIP.mp4"

# YOLO26 medium (Ultralytics downloads it on first use; pre-fetch it into models/)
[ -f models/yolo26m.pt ] || (cd models && python -c "from ultralytics import YOLO; YOLO('yolo26m.pt')")
echo "ok: data/clips/$CLIP.mp4"
