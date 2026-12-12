#!/bin/sh
# Usage: ./reconstruct.sh photos_folder work_folder   (dense step needs an NVIDIA GPU)
set -e
mkdir -p "$2"
colmap automatic_reconstructor --workspace_path "$2" --image_path "$1" --dense 1
echo "Result: $2/dense/0/fused.ply  (scale, level and crop it before volume.py)"
