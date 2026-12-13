"""Model pembanding lain: Depth Pro (Bochkovskii dkk., 2025), metrik, zero-shot.

pip install git+https://github.com/apple/ml-depth-pro
wget -P checkpoints https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt
python -m p03.infer_depthpro --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --split test --ckpt checkpoints/depth_pro.pt --out outputs/pred/test_dpro

Panjang fokus NYU Depth V2 (fx = 518,8579 piksel untuk citra 640 piksel) diberikan
ke model agar skala metrik tidak bergantung pada estimasi fokus. Keluaran sudah
berukuran 480 x 640 dalam meter.
"""
import argparse
import csv
import dataclasses
import json
import os
import time

import numpy as np

from .nyu import NYULabeled

NYU_FX = 518.8579


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="checkpoints/depth_pro.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import torch
    import depth_pro
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dataclasses.replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=a.ckpt)
    prec = torch.half if (a.fp16 and dev.type == "cuda") else torch.float32
    model, transform = depth_pro.create_model_and_transforms(config=cfg, device=dev, precision=prec)
    model.eval()

    ids = json.load(open(a.split_file))[a.split]
    if a.limit:
        ids = ids[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    data = NYULabeled(a.mat)
    f_px = torch.tensor(NYU_FX, device=dev)

    def run(rgb):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            d = model.infer(transform(rgb), f_px=f_px)["depth"]
        d = d.float().cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return d, time.perf_counter() - t0

    warm = data.rgb(ids[0])
    for _ in range(2):
        run(warm)
    rows = []
    for k, i in enumerate(ids):
        d, t = run(data.rgb(i))
        np.savez_compressed(os.path.join(a.out, f"{i:04d}.npz"), dpro=d.astype(np.float32))
        rows.append({"idx": i, "t": t})
        if (k + 1) % 50 == 0 or k + 1 == len(ids):
            print(f"{k + 1}/{len(ids)} citra selesai", flush=True)
    with open(os.path.join(a.out, "times.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "t"])
        w.writeheader()
        w.writerows(rows)
    json.dump({"model": "Depth Pro", "ckpt": os.path.basename(a.ckpt), "device": str(dev),
               "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
               "precision": str(prec), "f_px": NYU_FX}, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    data.close()


if __name__ == "__main__":
    main()
