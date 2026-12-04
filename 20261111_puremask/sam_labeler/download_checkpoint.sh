#!/usr/bin/env bash
set -eu

mkdir -p checkpoints
url="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
out="checkpoints/sam_vit_b_01ec64.pth"
if [ -f "$out" ]; then
  echo "Checkpoint already exists: $out"
  exit 0
fi
curl -L "$url" -o "$out"
echo "Downloaded $out"
