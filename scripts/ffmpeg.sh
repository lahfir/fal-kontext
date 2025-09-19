#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <frames_dir> [gif_fps=12] [mp4_fps=24]"
  exit 1
fi

FRAMES_DIR="$1"
GIF_FPS="${2:-12}"
MP4_FPS="${3:-24}"

echo "Frames: $FRAMES_DIR"
echo "GIF FPS: $GIF_FPS"
echo "MP4 FPS: $MP4_FPS"

echo "Generating MP4..."
ffmpeg -y -framerate "$MP4_FPS" -pattern_type glob -i "${FRAMES_DIR}/*.png" \
  -filter_complex "[0:v]split[a][b];[b]reverse[bR];[a][bR]concat=n=2:v=1:a=0,format=yuv420p" \
  loop.mp4

echo "Generating GIF..."
ffmpeg -y -framerate "$GIF_FPS" -pattern_type glob -i "${FRAMES_DIR}/*.png" \
  -filter_complex "[0:v]split[a][b];[b]reverse[bR];[a][bR]concat=n=2:v=1:a=0,fps=${GIF_FPS},split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" \
  loop.gif

echo "Done. Files: loop.mp4, loop.gif"
