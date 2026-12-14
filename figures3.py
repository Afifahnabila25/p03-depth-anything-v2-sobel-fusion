"""Gambar Tahap 3: contoh berhasil dan gagal gerbang geometri, masing-masing
dengan pasangan potongan tepi objek dan tekstur datar.

python -m p03.figures3 --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --split test --pred outputs/pred/test --results results/test3 \
    --gate-config results/val3/chosen_gate.json --out figures/test3
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from scipy import ndimage

from .boundary import boundary_band
from .fusion import align_scale, fuse, luminance, rgb_edge_score, top_percent_mask
from .gate import GateCache, refine
from .metrics import depth_metrics
from .nyu import EIGEN_CROP, NYULabeled, eigen_crop_mask, valid_mask

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.titlelocation": "left",
                     "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
C_B, C_HIT, C_TEX, C_GATE = "#9ecae1", "#08519c", "#e6550d", "#31a354"
BOX = 72


def num(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def best_box(mask, roi):
    """Pojok kiri-atas jendela BOX x BOX dengan jumlah piksel mask terbanyak."""
    s = ndimage.uniform_filter(mask.astype(np.float32), size=BOX, mode="constant")
    s[~roi] = -1
    h = BOX // 2
    s[:h + 45, :] = -1
    s[-h - 10:, :] = -1
    s[:, :h + 41] = -1
    s[:, -h - 40:] = -1
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return int(y - h), int(x - h)


def load(data, pred, i, cfg, pct=80, w=0.8):
    rgb, gt, raw = data.rgb(i), data.depth(i), data.raw_depth(i)
    z = np.load(os.path.join(pred, f"{i:04d}.npz"))
    d518, d392 = z["d518"], z["d392"]
    sec = z[f"d{cfg['second']}"] if cfg["op"] == "blend" else None
    roi = eigen_crop_mask(gt.shape)
    gate, M = refine(GateCache(rgb, d518, roi), cfg, sec)
    S = top_percent_mask(rgb_edge_score(rgb), pct)
    V = valid_mask(gt, raw)
    B = boundary_band(gt)
    return {"rgb": rgb, "gt": gt, "V": V, "B": B, "S": S, "M": M, "roi": roi, "s518": d518, "gate": gate,
            "sobel": fuse(d392, d518, S, w)}


def figure(c, i, path, heading):
    gt, V, B, S, M, roi = c["gt"], c["V"], c["B"], c["S"], c["M"], c["roi"]
    eb = best_box(M & B, roi)
    tb = best_box(S & ~B & V & ~ndimage.binary_dilation(B, iterations=8), roi)
    m = {k: depth_metrics(c[k], gt, V & B)["absrel"] for k in ("s518", "sobel", "gate")}
    allv = np.concatenate([gt[V], c["s518"][V], c["gate"][V]])
    vmin, vmax = np.percentile(allv, [2, 98])

    fig = plt.figure(figsize=(7.2, 6.3), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.05])
    ax = [fig.add_subplot(gs[r, k]) for r in range(2) for k in range(4)]
    t, b, l, r = EIGEN_CROP
    cr = lambda a: a[t:b, l:r]

    ax[0].imshow(cr(c["rgb"]))
    for (y, x), col in ((eb, C_HIT), (tb, C_TEX)):
        ax[0].add_patch(Rectangle((x - l, y - t), BOX, BOX, fill=False, ec=col, lw=1.2))
    ax[0].set_title(f"(a) Foto NYU #{i}\nkotak: tepi (biru), tekstur (jingga)")
    g = np.repeat(luminance(c["rgb"])[..., None], 3, 2) * 0.6 + 0.4
    for mk, col in ((B & V, C_B), (S & B & V, C_HIT), (S & ~B & V, C_TEX)):
        g[mk] = matplotlib.colors.to_rgb(col)
    ax[1].imshow(cr(g))
    ax[1].set_title("(b) Sobel 20%: di batas\n(biru tua) / tekstur (jingga)")
    g2 = np.repeat(luminance(c["rgb"])[..., None], 3, 2) * 0.6 + 0.4
    g2[B & V] = matplotlib.colors.to_rgb(C_B)
    g2[M] = matplotlib.colors.to_rgb(C_GATE)
    ax[2].imshow(cr(g2))
    ax[2].set_title(f"(c) Mask gerbang (hijau, {100 * M.sum() / roi.sum():.1f}%)\natas batas acuan".replace(".", ","))
    dlt = c["gate"] - c["s518"]
    lim = float(np.percentile(np.abs(dlt[M]), 99)) if M.any() else 0.01
    lim = lim or 0.01
    im = ax[3].imshow(cr(dlt), cmap="PuOr", norm=TwoSlopeNorm(0, -lim, lim))
    ax[3].set_title("(d) Perubahan usulan − 518 (m)")
    fig.colorbar(im, ax=ax[3], fraction=0.046, pad=0.02)
    ax[4].imshow(cr(np.where(V, gt, np.nan)), cmap="magma_r", vmin=vmin, vmax=vmax)
    ax[4].set_title("(e) Kedalaman acuan")
    for a_, k, nm in ((ax[5], "s518", "(f) Skala 518"), (ax[6], "gate", "(g) Usulan gerbang")):
        a_.imshow(cr(c[k]), cmap="magma_r", vmin=vmin, vmax=vmax)
        a_.set_title(f"{nm}\nAbsRel batas {num(m[k])}")
    rel = lambda p: np.abs(p - gt) / np.clip(gt, 1e-3, None)
    diff = np.where(V, rel(c["s518"]) - rel(c["gate"]), np.nan)
    lim2 = float(np.nanpercentile(np.abs(diff), 99.5)) or 1e-3
    im2 = ax[7].imshow(cr(diff), cmap="RdBu", norm=TwoSlopeNorm(0, -lim2, lim2))
    ax[7].set_title("(h) Galat 518 − galat usulan\n(biru: usulan lebih baik)")
    fig.colorbar(im2, ax=ax[7], fraction=0.046, pad=0.02)

    sub = gs[2, :].subgridspec(1, 8, wspace=0.05)
    zooms = [("rgb", "Foto"), ("s518", "518"), ("sobel", "Sobel T2"), ("gate", "Usulan")]
    for j, ((y, x), lab) in enumerate(((eb, "tepi"), (tb, "tekstur"))):
        for q, (k, nm) in enumerate(zooms):
            a_ = fig.add_subplot(sub[0, 4 * j + q])
            patch = c[k][y:y + BOX, x:x + BOX]
            if k == "rgb":
                a_.imshow(patch)
            else:
                pv = np.concatenate([c[kk][y:y + BOX, x:x + BOX].ravel() for kk in ("s518", "sobel", "gate")])
                a_.imshow(patch, cmap="magma_r", vmin=np.percentile(pv, 2), vmax=np.percentile(pv, 98))
            a_.set_title(f"{lab}: {nm}", color=C_HIT if j == 0 else C_TEX)
            a_.set_xticks([]), a_.set_yticks([])
    for a_ in ax:
        a_.set_xticks([]), a_.set_yticks([])
    fig.suptitle(heading, x=0.01, ha="left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--gate-config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--idx-success", type=int, default=None)
    ap.add_argument("--idx-fail", type=int, default=None)
    a = ap.parse_args()
    cfg = json.load(open(a.gate_config))
    cfg = cfg.get("config", cfg)
    if a.idx_success is not None and a.idx_fail is not None:
        best, worst = a.idx_success, a.idx_fail
    else:
        rows = list(csv.DictReader(open(os.path.join(a.results, "per_image.csv"))))
        val = lambda m: {int(r["idx"]): float(r["absrel_B"]) for r in rows
                         if r["method"] == m and r["absrel_B"] not in ("", "nan")}
        base, prop = val("s518"), val("gate")
        gain = {i: base[i] - prop[i] for i in prop if i in base}
        # Contoh dipilih di antara citra "biasa": galat batas skala 518 tidak lebih dari median,
        # supaya contoh tidak didominasi citra yang skalanya meleset jauh.
        med = float(np.median(list(base.values())))
        typical = {i: v for i, v in gain.items() if base[i] <= med}
        best = a.idx_success if a.idx_success is not None else max(typical, key=typical.get)
        worst = a.idx_fail if a.idx_fail is not None else min(typical, key=typical.get)
    os.makedirs(a.out, exist_ok=True)
    data = NYULabeled(a.mat)
    info = {}
    for i, name, head in ((best, "gerbang_berhasil.png", "Perbaikan AbsRel batas terbesar pada citra bergalat 518 di bawah median"),
                          (worst, "gerbang_gagal.png", "Kenaikan AbsRel batas terbesar pada citra bergalat 518 di bawah median")):
        m = figure(load(data, a.pred, i, cfg), i, os.path.join(a.out, name), head)
        info[name] = {"idx": i, **m}
        print(name, i, {k: round(v, 4) for k, v in m.items()})
    json.dump(info, open(os.path.join(a.out, "figures_info.json"), "w"), indent=1)
    data.close()


if __name__ == "__main__":
    main()
