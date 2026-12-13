#!/usr/bin/env bash
# Menyiapkan repo penulis, checkpoint, dan NYU Depth V2 di folder kerja.
# Pakai: bash scripts/setup_data.sh [folder_cache]
# folder_cache (opsional, mis. folder Google Drive) menyimpan salinan berkas besar
# supaya sesi Colab berikutnya tidak perlu mengunduh ulang.
set -euo pipefail
CACHE="${1:-}"
COMMIT=a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
CKPT=depth_anything_v2_metric_hypersim_vits.pth

if [ ! -d Depth-Anything-V2 ]; then
  git clone https://github.com/DepthAnything/Depth-Anything-V2
fi
git -C Depth-Anything-V2 checkout -q "$COMMIT"
echo "repo penulis pada commit $(git -C Depth-Anything-V2 rev-parse --short HEAD)"

fetch () {  # fetch <url> <tujuan>
  local url="$1" dst="$2" name
  name="$(basename "$dst")"
  if [ -s "$dst" ]; then echo "$name sudah ada"; return; fi
  mkdir -p "$(dirname "$dst")"
  if [ -n "$CACHE" ] && [ -s "$CACHE/$name" ]; then
    echo "menyalin $name dari cache"; cp "$CACHE/$name" "$dst"; return
  fi
  echo "mengunduh $name"
  rm -f "$dst.part"
  curl -L --fail --progress-bar -o "$dst.part" "$url"
  mv "$dst.part" "$dst"
  if [ -n "$CACHE" ]; then mkdir -p "$CACHE"; cp "$dst" "$CACHE/$name"; fi
}

fetch "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/$CKPT" "checkpoints/$CKPT"
fetch "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat" "data/nyu_depth_v2_labeled.mat"
fetch "http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat" "data/splits.mat"
ls -lh checkpoints data
