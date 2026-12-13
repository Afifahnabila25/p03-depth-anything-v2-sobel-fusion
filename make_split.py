"""Membuat pembagian data.

val  : n_val citra diambil acak (seed tetap) dari 795 citra latih resmi NYU.
test : 654 citra uji resmi NYU (dipakai untuk perbandingan akhir Tahap 3).
Pembagian resmi NYU dibuat per adegan, jadi val dan test tidak berbagi adegan.

python -m p03.make_split --splits data/splits.mat --n-val 200 --seed 0 \
    --out splits/p03_split.json
"""
import argparse
import json
import os

import numpy as np

from .nyu import load_official_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True, help="splits.mat resmi NYU")
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="splits/p03_split.json")
    args = ap.parse_args()

    train, test = load_official_split(args.splits)
    rng = np.random.default_rng(args.seed)
    val = np.sort(rng.choice(train, size=args.n_val, replace=False))

    split = {
        "seed": args.seed,
        "note": "indeks berbasis 0 pada nyu_depth_v2_labeled.mat",
        "val": val.tolist(),
        "test": np.sort(test).tolist(),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(split, f, indent=1)
    print(f"val={len(split['val'])} test={len(split['test'])} -> {args.out}")


if __name__ == "__main__":
    main()
