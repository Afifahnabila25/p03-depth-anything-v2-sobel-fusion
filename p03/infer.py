"""Menjalankan Depth Anything V2 (metric, Hypersim) pada beberapa ukuran masukan
dan menyimpan peta kedalaman mentah (meter) per citra.

python -m p03.infer --mat data/nyu_depth_v2_labeled.mat \
    --split-file splits/p03_split.json --split val \
    --repo Depth-Anything-V2 \
    --ckpt checkpoints/depth_anything_v2_metric_hypersim_vits.pth \
    --scales 392 518 --out outputs/pred/val
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

from .nyu import NYULabeled

MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def pick_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(repo, ckpt, encoder="vits", max_depth=20.0):
    """Memuat kelas DepthAnythingV2 dari folder metric_depth repo penulis."""
    import torch

    sys.path.insert(0, os.path.join(repo, "metric_depth"))
    from depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(**{**MODEL_CONFIGS[encoder], "max_depth": max_depth})
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    # infer_image di repo memilih perangkat sendiri dengan urutan yang sama.
    return model.to(pick_device()).eval()


def git_commit(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "tidak diketahui"


def timed_infer(model, bgr, size, device):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    d = model.infer_image(bgr, size)
    if device == "cuda":
        torch.cuda.synchronize()
    return d.astype(np.float32), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--repo", default="Depth-Anything-V2")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--encoder", default="vits", choices=list(MODEL_CONFIGS))
    ap.add_argument("--max-depth", type=float, default=20.0)
    ap.add_argument("--scales", type=int, nargs="+", default=[392, 518])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = semua citra")
    args = ap.parse_args()

    import torch

    with open(args.split_file) as f:
        ids = json.load(f)[args.split]
    if args.limit:
        ids = ids[: args.limit]

    os.makedirs(args.out, exist_ok=True)
    data = NYULabeled(args.mat)
    model = load_model(args.repo, args.ckpt, args.encoder, args.max_depth)
    device = pick_device()

    # Pemanasan: panggilan pertama di GPU lebih lambat dan tidak ikut diukur.
    warm = data.rgb(ids[0])[..., ::-1].copy()
    for s in args.scales:
        for _ in range(2):
            model.infer_image(warm, s)

    meta = {
        "split": args.split,
        "n_images": len(ids),
        "scales": args.scales,
        "checkpoint": os.path.basename(args.ckpt),
        "encoder": args.encoder,
        "max_depth": args.max_depth,
        "repo_commit": git_commit(args.repo),
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    rows = []
    for k, i in enumerate(ids):
        bgr = data.rgb(i)[..., ::-1].copy()  # infer_image mengharapkan BGR seperti cv2.imread
        maps, row = {}, {"idx": i}
        for s in args.scales:
            d, t = timed_infer(model, bgr, s, device)
            maps[f"d{s}"] = d
            row[f"t{s}"] = t
        np.savez_compressed(os.path.join(args.out, f"{i:04d}.npz"), **maps)
        rows.append(row)
        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            print(f"{k + 1}/{len(ids)} citra selesai")

    with open(os.path.join(args.out, "times.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    data.close()
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
