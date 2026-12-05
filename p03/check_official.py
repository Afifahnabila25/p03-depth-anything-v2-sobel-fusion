"""Pemeriksaan satu foto: keluaran skrip tim harus sama dengan run.py milik penulis.

python -m p03.check_official --mat data/nyu_depth_v2_labeled.mat \
    --split-file splits/p03_split.json --pred outputs/pred/val \
    --repo Depth-Anything-V2 --ckpt checkpoints/depth_anything_v2_metric_hypersim_vits.pth

Langkah: ambil citra validasi pertama, simpan sebagai PNG, jalankan run.py (--save-numpy)
pada ukuran 392 dan 518, lalu bandingkan peta mentahnya dengan hasil p03.infer.
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

from .nyu import NYULabeled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--pred", required=True, help="folder keluaran p03.infer untuk split val")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="outputs/sample")
    ap.add_argument("--scales", type=int, nargs="+", default=[392, 518])
    args = ap.parse_args()

    idx = json.load(open(args.split_file))["val"][0]
    data = NYULabeled(args.mat)
    rgb, gt = data.rgb(idx), data.depth(idx)
    data.close()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    img = os.path.join(out, f"nyu_{idx:04d}.png")
    cv2.imwrite(img, rgb[..., ::-1])  # cv2 menulis BGR
    print(f"citra validasi pertama: NYU #{idx}; foto {rgb.shape}, acuan {gt.shape}")

    ckpt = os.path.abspath(args.ckpt)
    for size in args.scales:
        run_out = os.path.join(out, f"run{size}")
        cmd = [sys.executable, "run.py", "--encoder", "vits", "--load-from", ckpt, "--max-depth", "20",
               "--img-path", img, "--input-size", str(size), "--outdir", run_out, "--save-numpy"]
        subprocess.run(cmd, cwd=os.path.join(args.repo, "metric_depth"), check=True)

    z = np.load(os.path.join(args.pred, f"{idx:04d}.npz"))
    for size in args.scales:
        a = np.load(os.path.join(out, f"run{size}", f"nyu_{idx:04d}_raw_depth_meter.npy"))
        b = z[f"d{size}"]
        print(f"masukan {size}: bentuk {a.shape}, min {a.min():.2f} m, maks {a.max():.2f} m, "
              f"beda maksimum dengan skrip tim {float(np.abs(a - b).max()):.6f} m")


if __name__ == "__main__":
    main()
