"""Gambar untuk naskah.

python -m p03.visualize --mat data/nyu_depth_v2_labeled.mat \
    --split-file splits/p03_split.json --split val \
    --pred outputs/pred/val --results results/val --out figures/val

Menulis:
  contoh_membaik.png  citra validasi dengan perbaikan AbsRel batas terbesar
                      (usulan dibanding rata-rata dua skala)
  contoh_memburuk.png citra validasi dengan penurunan terbesar
  cek_tau.png         area batas acuan untuk beberapa tau, untuk memilih tau
Bisa juga --idx 123 untuk satu citra tertentu.
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter

from .boundary import boundary_band
from .fusion import align_scale, fuse, luminance, rgb_edge_score, top_percent_mask
from .metrics import depth_metrics
from .nyu import EIGEN_CROP, NYULabeled, valid_mask

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.titlelocation": "left", "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
COMMA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
# Warna area: biru = batas acuan, jingga = tepi Sobel di luar batas (tepi tekstur).
C_BAND, C_HIT, C_TEX = "#9ecae1", "#08519c", "#e6550d"


def num(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def crop(a):
    t, b, l, r = EIGEN_CROP
    return a[t:b, l:r]


def overlay_edges(rgb, band, sobel, valid):
    """Foto abu-abu dengan batas acuan dan tepi Sobel di atasnya."""
    g = np.repeat(luminance(rgb)[..., None], 3, axis=2) * 0.6 + 0.4
    out = g.copy()
    for mask, hexc in ((band & valid, C_BAND), (sobel & band & valid, C_HIT), (sobel & ~band & valid, C_TEX)):
        out[mask] = matplotlib.colors.to_rgb(hexc)
    return out


def load_case(data, pred_dir, i, lo, hi, args):
    rgb, gt, raw = data.rgb(i), data.depth(i), data.raw_depth(i)
    V = valid_mask(gt, raw, args.valid_rule)
    z = np.load(os.path.join(pred_dir, f"{i:04d}.npz"))
    d_lo, d_hi = z[f"d{lo}"], z[f"d{hi}"]
    if getattr(args, "align", False):
        d_lo, _ = align_scale(d_lo, d_hi)
    S = top_percent_mask(rgb_edge_score(rgb), args.pct)
    B = boundary_band(gt, args.tau, args.radius)
    return {
        "rgb": rgb, "gt": gt, "V": V, "S": S, "B": B, "lo": d_lo, "hi": d_hi,
        "avg": 0.5 * (d_lo + d_hi), "prop": fuse(d_lo, d_hi, S, args.w_edge),
    }


def case_figure(c, i, lo, hi, args, path, heading):
    gt, V, B, S = c["gt"], c["V"], c["B"], c["S"]
    m = {k: depth_metrics(c[k], gt, V & B)["absrel"] for k in ("hi", "avg", "prop")}
    vmin, vmax = np.percentile(gt[V], [2, 98])

    fig = plt.figure(figsize=(7.2, 4.1), constrained_layout=True)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.06])
    ax = [fig.add_subplot(gs[r, k]) for r in range(2) for k in range(4)]
    cax_top, cax_bot = fig.add_subplot(gs[0, 4]), fig.add_subplot(gs[1, 4])

    ax[0].imshow(crop(c["rgb"]))
    ax[0].set_title(f"(a) Foto NYU #{i}\n")

    w = np.where(S, args.w_edge, 0.5)
    ax[1].imshow(crop(w), cmap=ListedColormap(["#d9d9d9", "#3f007d"]), vmin=0.5, vmax=args.w_edge)
    ax[1].set_title(f"(b) Bobot skala {hi}\nungu {num(args.w_edge, 1)}, abu-abu 0,5")

    ax[2].imshow(crop(overlay_edges(c["rgb"], B, S, V)))
    ax[2].set_title("(c) Tepi Sobel dan\nbatas acuan")

    rel = lambda p: np.abs(p - gt) / np.clip(gt, 1e-3, None)
    diff = np.where(V, rel(c["avg"]) - rel(c["prop"]), np.nan)
    lim = float(np.nanpercentile(np.abs(diff), 99)) or 1e-3
    im_e = ax[3].imshow(crop(diff), cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim))
    ax[3].set_title("(d) Galat rata-rata\n− galat campuran")
    cb = fig.colorbar(im_e, cax=cax_top, ticks=[-lim, 0, lim])
    cb.ax.set_yticklabels([num(-lim, 2), "0", num(lim, 2)])
    cb.set_label("galat relatif (biru: campuran lebih baik)", fontsize=7)

    im_d = ax[4].imshow(crop(np.where(V, gt, np.nan)), cmap="magma_r", vmin=vmin, vmax=vmax)
    ax[4].set_title("(e) Kedalaman acuan\n")
    panels = [("hi", f"(f) Skala {hi}"), ("avg", "(g) Rata-rata dua skala"), ("prop", "(h) Campuran Sobel")]
    for a, (k, t) in zip(ax[5:8], panels):
        a.imshow(crop(c[k]), cmap="magma_r", vmin=vmin, vmax=vmax)
        a.set_title(f"{t}\nAbsRel batas {num(m[k])}")
    cb = fig.colorbar(im_d, cax=cax_bot, label="Kedalaman (m)")
    cb.ax.yaxis.set_major_formatter(COMMA)

    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    handles = [matplotlib.patches.Patch(color=h, label=l) for h, l in
               ((C_BAND, "batas acuan"), (C_HIT, "tepi Sobel di batas"), (C_TEX, "tepi Sobel bukan batas"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(heading, x=0.01, ha="left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return m


def tau_figure(data, ids, args, path):
    taus = args.taus
    fig, axes = plt.subplots(len(ids), len(taus) + 1, figsize=(7.2, 0.95 * len(ids) + 0.45),
                             constrained_layout=True, squeeze=False)
    for r, i in enumerate(ids):
        rgb, gt, raw = data.rgb(i), data.depth(i), data.raw_depth(i)
        V = valid_mask(gt, raw, args.valid_rule)
        axes[r, 0].imshow(crop(rgb))
        axes[r, 0].set_title(f"NYU #{i}" if r else f"Foto (NYU #{i})")
        for c, t in enumerate(taus, start=1):
            B = boundary_band(gt, t, args.radius)
            g = np.repeat(luminance(rgb)[..., None], 3, axis=2) * 0.6 + 0.4
            g[B & V] = matplotlib.colors.to_rgb(C_HIT)
            axes[r, c].imshow(crop(g))
            if r == 0:
                axes[r, c].set_title(f"τ = {num(t, 2)}")
    for a in axes.ravel():
        a.set_xticks([]), a.set_yticks([])
    fig.suptitle("Area batas acuan (biru) untuk tiap ambang τ", x=0.01, ha="left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--results", required=True, help="folder keluaran evaluate.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--idx", type=int, nargs="*", default=None)
    ap.add_argument("--n-tau-examples", type=int, default=3)
    args_cli = ap.parse_args()

    with open(os.path.join(args_cli.results, "summary.json")) as f:
        rep = json.load(f)
    s = rep["settings"]

    class A:  # pengaturan dibaca dari hasil evaluate agar gambar = tabel
        pct, w_edge, tau, radius, valid_rule = s["pct"], s["w_edge"], s["tau"], s["radius"], s["valid_rule"]
        taus = [t["tau"] for t in rep["tau_sensitivity"]]
        align = bool(s.get("align", False))

    lo, hi = s["lo"], s["hi"]
    os.makedirs(args_cli.out, exist_ok=True)
    data = NYULabeled(args_cli.mat)

    rows = list(csv.DictReader(open(os.path.join(args_cli.results, "per_image.csv"))))
    bnd = lambda m: {int(r["idx"]): float(r["absrel"]) for r in rows
                     if r["method"] == m and r["region"] == "boundary" and r["absrel"] not in ("", "nan")}
    avg_b, prop_b = bnd("avg"), bnd("sobel_rgb")
    gain = {i: avg_b[i] - prop_b[i] for i in prop_b if i in avg_b}

    cases = []
    if args_cli.idx:
        cases = [(i, f"contoh_{i:04d}.png", f"Citra NYU #{i}") for i in args_cli.idx]
    elif gain:
        best, worst = max(gain, key=gain.get), min(gain, key=gain.get)
        cases = [(best, "contoh_membaik.png", "Perbaikan AbsRel batas terbesar (campuran Sobel dibanding rata-rata dua skala)")]
        if gain[worst] < 0:
            cases.append((worst, "contoh_memburuk.png", "Kenaikan AbsRel batas terbesar (campuran Sobel dibanding rata-rata dua skala)"))
        else:
            cases.append((worst, "contoh_perbaikan_terkecil.png", "Perbaikan AbsRel batas terkecil; tidak ada citra yang memburuk"))
        n_up = sum(g > 0 for g in gain.values())
        print(f"campuran Sobel lebih baik dari rata-rata di area batas pada {n_up} dari {len(gain)} citra")
    for i, name, heading in cases:
        c = load_case(data, args_cli.pred, i, lo, hi, A)
        m = case_figure(c, i, lo, hi, A, os.path.join(args_cli.out, name), heading)
        print(f"{name}: citra {i}, AbsRel batas skala {hi} {m['hi']:.4f}, "
              f"rata-rata {m['avg']:.4f}, campuran {m['prop']:.4f}")

    with open(args_cli.split_file) as f:
        ids = [i for i in json.load(f)[args_cli.split] if i in gain]
    pick = [ids[k] for k in np.linspace(0, len(ids) - 1, args_cli.n_tau_examples).astype(int)] if ids else []
    if pick:
        tau_figure(data, pick, A, os.path.join(args_cli.out, "cek_tau.png"))
        print("cek_tau.png:", pick)
    data.close()


if __name__ == "__main__":
    main()
