"""Gambar untuk naskah akhir, dari hasil evaluate_final.

python -m p03.figures_final --mat data/nyu_depth_v2_labeled.mat \
    --split-file splits/p03_split.json --split test \
    --pred outputs/pred/test --results results/test_final --out figures/test_final

Menulis
  usulan_berhasil.png / usulan_gagal.png   campuran Sobel (selaras) dibanding skala 518,
                                           citra dengan selisih AbsRel batas terbesar / terkecil
  gerbang_berhasil.png / gerbang_gagal.png sama, untuk pembaruan bergerbang geometri
  pasangan_tepi_tekstur.png                satu potongan tepi objek dan satu potongan tekstur
                                           datar dari citra yang sama
Pilih citra sendiri dengan --idx 12 34.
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
from scipy import ndimage

from .boundary import boundary_band
from .fusion import GateInputs, align_scale, fuse, gated_update, geometry_gate, luminance, rgb_edge_score, top_percent_mask
from .metrics import depth_metrics
from .nyu import EIGEN_CROP, NYULabeled, valid_mask

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.titlelocation": "left", "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
COMMA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
C_BAND, C_HIT, C_TEX = "#9ecae1", "#08519c", "#e6550d"
MIN_BOUNDARY_PIX = 500  # contoh hanya dari citra dengan area batas yang cukup


def num(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def crop(a):
    t, b, l, r = EIGEN_CROP
    return a[t:b, l:r]


def gray(rgb):
    return np.repeat(luminance(rgb)[..., None], 3, axis=2) * 0.6 + 0.4


def overlay(rgb, band, sel, valid):
    out = gray(rgb)
    for m, c in ((band & valid, C_BAND), (sel & band & valid, C_HIT), (sel & ~band & valid, C_TEX)):
        out[m] = matplotlib.colors.to_rgb(c)
    return out


class Setup:
    def __init__(self, rep):
        s = rep["settings"]
        self.lo, self.hi, self.tau, self.radius = s["lo"], s["hi"], s["tau"], s["radius"]
        self.valid_rule = s["valid_rule"]
        p, w = s["sobel"][0].split(":")
        self.pct, self.w = float(p), float(w)
        self.gate = rep["gate_chosen"]


def load(data, pred_dir, i, st):
    rgb, gt, raw = data.rgb(i), data.depth(i), data.raw_depth(i)
    V = valid_mask(gt, raw, st.valid_rule)
    z = np.load(os.path.join(pred_dir, f"{i:04d}.npz"))
    d_lo, d_hi = z[f"d{st.lo}"], z[f"d{st.hi}"]
    d_al, _ = align_scale(d_lo, d_hi)
    S = top_percent_mask(rgb_edge_score(rgb), st.pct)
    c = st.gate
    g = GateInputs(rgb, d_hi, d_al, need_snap=c["update"] == "snap")
    G = geometry_gate(g, c["pct_depth"], c["pct_rgb"], c["cos_min"])
    return {"rgb": rgb, "gt": gt, "V": V, "S": S, "G": G,
            "B": boundary_band(gt, st.tau, st.radius),
            "s518": d_hi, "avg_al": 0.5 * (d_al + d_hi),
            "prop": fuse(d_al, d_hi, S, st.w), "gate": gated_update(g, G, c["update"], c["cap"])}


def case_figure(c, i, st, focus, path, heading):
    gt, V, B = c["gt"], c["V"], c["B"]
    keys = ["s518", "avg_al", "prop", "gate"]
    m = {k: depth_metrics(c[k], gt, V & B)["absrel"] for k in keys}
    vmin, vmax = np.percentile(gt[V], [2, 98])

    fig = plt.figure(figsize=(7.2, 3.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.06])
    ax = [fig.add_subplot(gs[r, k]) for r in range(2) for k in range(5)]
    cax_top, cax_bot = fig.add_subplot(gs[0, 5]), fig.add_subplot(gs[1, 5])

    ax[0].imshow(crop(c["rgb"]))
    ax[0].set_title(f"(a) Foto NYU #{i}\n")
    w = np.where(c["S"], st.w, 0.5)
    ax[1].imshow(crop(w), cmap=ListedColormap(["#d9d9d9", "#3f007d"]), vmin=0.5, vmax=st.w)
    ax[1].set_title(f"(b) Topeng Sobel\nbobot 518: ungu {num(st.w, 1)}")
    ax[2].imshow(crop(overlay(c["rgb"], B, c["S"], V)))
    ax[2].set_title("(c) Tepi Sobel dan\nbatas acuan")
    ax[3].imshow(crop(overlay(c["rgb"], B, c["G"], V)))
    ax[3].set_title(f"(d) Gerbang geometri\n({num(100 * c['G'][V].mean(), 1)}% piksel)")

    rel = lambda p: np.abs(p - gt) / np.clip(gt, 1e-3, None)
    diff = np.where(V, rel(c["s518"]) - rel(c[focus]), np.nan)
    lim = float(np.nanpercentile(np.abs(diff), 99)) or 1e-3
    im_e = ax[4].imshow(crop(diff), cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim))
    ax[4].set_title("(e) Galat 518 −\ngalat " + ("campuran" if focus == "prop" else "gerbang"))
    cb = fig.colorbar(im_e, cax=cax_top, ticks=[-lim, 0, lim])
    cb.ax.set_yticklabels([num(-lim, 2), "0", num(lim, 2)])
    cb.set_label("biru: lebih baik dari 518", fontsize=7)

    im_d = ax[5].imshow(crop(np.where(V, gt, np.nan)), cmap="magma_r", vmin=vmin, vmax=vmax)
    ax[5].set_title("(f) Kedalaman acuan\n")
    names = [("s518", "(g) Skala 518"), ("avg_al", "(h) Rata-rata selaras"),
             ("prop", "(i) Campuran Sobel"), ("gate", "(j) Gerbang geometri")]
    for a, (k, t) in zip(ax[6:10], names):
        a.imshow(crop(c[k]), cmap="magma_r", vmin=vmin, vmax=vmax)
        a.set_title(f"{t}\nAbsRel batas {num(m[k])}")
    cb = fig.colorbar(im_d, cax=cax_bot, label="Kedalaman (m)")
    cb.ax.yaxis.set_major_formatter(COMMA)
    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    handles = [matplotlib.patches.Patch(color=h, label=l) for h, l in
               ((C_BAND, "batas acuan"), (C_HIT, "terpilih, di batas"), (C_TEX, "terpilih, bukan batas"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(heading, x=0.01, ha="left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return m


def window_scores(c, win):
    """Kepadatan piksel per jendela: tepi Sobel di batas, dan tepi Sobel di bidang
    tanpa batas (jendela harus bebas batas dan hampir seluruhnya valid)."""
    V, B, S = c["V"], c["B"], c["S"]
    box = lambda m: ndimage.uniform_filter(m.astype(np.float32), size=win, mode="constant")
    roi = np.zeros_like(V)
    t, b, l, r = EIGEN_CROP
    h = win // 2
    roi[t + h:b - h, l + h:r - h] = True
    obj = np.where(roi, box(S & B & V), 0)
    tex = np.where(roi & (box(B) == 0) & (box(V) > 0.95), box(S & ~B & V), 0)
    return obj, tex


def pair_figure(data, pred_dir, ids, st, path, win=96):
    best = None
    for i in ids:
        rgb, gt, raw = data.rgb(i), data.depth(i), data.raw_depth(i)
        c = {"V": valid_mask(gt, raw, st.valid_rule), "B": boundary_band(gt, st.tau, st.radius),
             "S": top_percent_mask(rgb_edge_score(rgb), st.pct)}
        obj, tex = window_scores(c, win)
        sc = min(obj.max(), tex.max())
        if best is None or sc > best[0]:
            best = (sc, i, np.unravel_index(obj.argmax(), obj.shape), np.unravel_index(tex.argmax(), tex.shape))
    if best is None or best[0] <= 0:
        print("pasangan_tepi_tekstur.png: tidak ada citra dengan kedua jenis potongan")
        return None
    _, i, p_obj, p_tex = best
    c = load(data, pred_dir, i, st)
    h = win // 2
    cols = [("rgb", "Foto"), ("S", "Topeng Sobel"), ("B", "Batas acuan"), ("G", "Topeng gerbang"),
            ("gt", "Acuan"), ("s518", "Skala 518"), ("prop", "Campuran Sobel"), ("gate", "Hasil gerbang")]
    fig, axes = plt.subplots(2, len(cols), figsize=(7.2, 2.3), constrained_layout=True)
    info = {"idx": i}
    for r, (name, (y, x)) in enumerate((("Tepi objek", p_obj), ("Tekstur datar", p_tex))):
        sl = (slice(y - h, y + h), slice(x - h, x + h))
        V = c["V"][sl]
        vmin, vmax = np.percentile(c["gt"][sl][V], [2, 98]) if V.any() else (0, 1)
        # Baris tekstur: tiap peta dipusatkan pada mediannya sendiri dengan lebar
        # yang sama, supaya pola tekstur yang ikut tercetak terlihat walaupun
        # tingkat kedalaman tiap metode sedikit berbeda.
        half = max(0.02, 0.5 * max(np.subtract(*np.percentile(c[k][sl], [98, 2]))
                                   for k in ("s518", "prop", "gate")))
        reg = V & (c["B"][sl] if r == 0 else ~c["B"][sl])
        info[name] = {"y": int(y), "x": int(x)}
        for k, (key, title) in enumerate(cols):
            a = axes[r, k]
            if key == "rgb":
                a.imshow(c["rgb"][sl])
            elif key in ("S", "G"):
                a.imshow(c[key][sl], cmap=ListedColormap(["#f0f0f0", "#3f007d"]), vmin=0, vmax=1)
            elif key == "B":
                a.imshow(c["B"][sl] & V, cmap=ListedColormap(["#f0f0f0", C_HIT]), vmin=0, vmax=1)
            else:
                img = np.where(V, c[key][sl], np.nan) if key == "gt" else c[key][sl]
                lo_, hi_ = vmin, vmax
                if r == 1:
                    med = float(np.nanmedian(img))
                    lo_, hi_ = med - half, med + half
                a.imshow(img, cmap="magma_r", vmin=lo_, vmax=hi_)
                if key != "gt":
                    v = depth_metrics(c[key][sl], c["gt"][sl], reg)["absrel"]
                    info[name][key] = v
                    title = f"{title}\n{num(v)}"
            if r == 0:
                a.set_title(title if "\n" in title else title + "\n", fontsize=7)
            elif "\n" in title:
                a.set_title("\n" + title.split("\n")[1], fontsize=7)
            a.set_xticks([]), a.set_yticks([])
        axes[r, 0].set_ylabel(name, fontsize=7)
    fig.suptitle(f"NYU #{i}: potongan {win} × {win} piksel. Angka = AbsRel; baris bawah dipusatkan "
                 f"pada median tiap peta (lebar ±{num(half, 3)} m)",
                 x=0.01, ha="left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--idx", type=int, nargs="*", default=None)
    args = ap.parse_args()

    with open(os.path.join(args.results, "summary.json"), encoding="utf-8") as f:
        rep = json.load(f)
    st = Setup(rep)
    os.makedirs(args.out, exist_ok=True)
    data = NYULabeled(args.mat)
    rows = list(csv.DictReader(open(os.path.join(args.results, "per_image.csv"), encoding="utf-8")))

    def bnd(m):
        return {int(r["idx"]): float(r["absrel_boundary"]) for r in rows
                if r["method"] == m and r["absrel_boundary"] not in ("", "nan")
                and int(r["npix_boundary"]) >= MIN_BOUNDARY_PIX}

    ref = bnd(f"s{st.hi}")
    P = f"{st.pct:g}"
    log = {}
    for focus, mkey, stem, label in (("prop", f"sobel{P}_al", "usulan", "Campuran Sobel (selaras)"),
                                     ("gate", "gate", "gerbang", "Gerbang geometri")):
        cand = bnd(mkey)
        gain = {i: ref[i] - cand[i] for i in cand if i in ref}
        if args.idx:
            picks = [(i, f"{stem}_{i:04d}.png", f"{label}: NYU #{i}") for i in args.idx]
        elif gain:
            b, w = max(gain, key=gain.get), min(gain, key=gain.get)
            n_up = sum(g > 0 for g in gain.values())
            print(f"{label}: AbsRel batas lebih rendah dari skala 518 pada {n_up} dari {len(gain)} citra")
            h_b = (f"{label}: penurunan AbsRel batas terbesar dibanding skala 518" if gain[b] > 0 else
                   f"{label}: selisih terkecil dengan skala 518 (tidak ada citra yang membaik)")
            h_w = (f"{label}: kenaikan AbsRel batas terbesar dibanding skala 518" if gain[w] < 0 else
                   f"{label}: perbaikan terkecil dibanding skala 518 (tidak ada citra yang memburuk)")
            picks = [(b, f"{stem}_berhasil.png", h_b), (w, f"{stem}_gagal.png", h_w)]
        else:
            picks = []
        for i, name, heading in picks:
            c = load(data, args.pred, i, st)
            m = case_figure(c, i, st, focus, os.path.join(args.out, name), heading)
            log[name] = {"idx": i, **{k: float(v) for k, v in m.items()}}
            print(f"{name}: NYU #{i}, AbsRel batas 518 {m['s518']:.4f}, rata-rata selaras {m['avg_al']:.4f}, "
                  f"campuran {m['prop']:.4f}, gerbang {m['gate']:.4f}")

    with open(args.split_file) as f:
        ids = [i for i in json.load(f)[args.split] if i in ref]
    info = pair_figure(data, args.pred, ids, st, os.path.join(args.out, "pasangan_tepi_tekstur.png"))
    if info:
        log["pasangan_tepi_tekstur.png"] = info
        print("pasangan_tepi_tekstur.png:", info)
    data.close()
    with open(os.path.join(args.out, "figures_log.json"), "w") as f:
        json.dump(log, f, indent=1, default=float)


if __name__ == "__main__":
    main()
