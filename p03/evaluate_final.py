"""Evaluasi akhir (Tahap 3).

Langkah 1, validasi: menghitung semua metode, kontrol lokasi bobot, dan sapuan
pembaruan bergerbang geometri, lalu memilih satu konfigurasi gerbang dengan
aturan yang ditulis di bawah (choose_gate). Hasilnya chosen_gate.json.

python -m p03.evaluate_final --mat data/nyu_depth_v2_labeled.mat \
    --split-file splits/p03_split.json --split val \
    --pred outputs/pred/val --out results/val_final

Langkah 2, uji (sekali, pengaturan sudah dikunci):

python -m p03.evaluate_final --mat data/nyu_depth_v2_labeled.mat \
    --split-file splits/p03_split.json --split test \
    --pred outputs/pred/test --out results/test_final \
    --gate-config results/val_final/chosen_gate.json

Metode (semua memakai checkpoint dan dua peta yang sama)
  s392, s518           satu ukuran masukan; s518 = metode asli
  avg                  rata-rata dua skala (tanpa komponen utama)
  sobelP               campuran berbobot Sobel, persentil P (usulan Tahap 2)
  avg_al, sobelP_al    sama, tetapi peta 392 diselaraskan ke 518 dulu
  constP_al            kontrol: bobot konstan = rerata bobot skema Sobel P
  randP_al             kontrol: mask acak seluas mask Sobel P
  gate                 pembaruan bergerbang geometri, mulai dari peta 518

Area penilaian: all (piksel valid), boundary (dekat batas acuan), texture
(dipilih Sobel 80 tetapi bukan batas), outside (piksel valid di luar batas).
"""
import argparse
import csv
import itertools
import json
import os
import time
from collections import defaultdict

import numpy as np
from scipy import ndimage, stats

from .boundary import boundary_band, depth_edges, edge_pr
from .fusion import (GateInputs, align_scale, fuse, gated_update, geometry_gate, mean_weight,
                     pred_edge_score, random_mask_like, rgb_edge_score, top_percent_mask)
from .metrics import depth_metrics
from .nyu import NYULabeled, eigen_crop_mask, valid_mask

REGIONS = ("all", "boundary", "texture", "outside")

# Sapuan gerbang di validasi. Ditetapkan sebelum melihat hasil.
GATE_GRID = {
    "pct_depth": [80, 90],
    "pct_rgb": [80],
    "cos_min": [0.5, 0.8],
    "update": ["snap", "blend"],
    "cap": [0.1, 0.3],
}


def num(x, nd=4):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",")


def pctf(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}%".replace(".", ",")


def nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def gate_id(c):
    return f"d{c['pct_depth']:g}_r{c['pct_rgb']:g}_c{c['cos_min']:g}_{c['update']}_cap{c['cap']:g}"


def method_table(cfgs):
    m = [("s392", "Satu skala 392"), ("s518", "Satu skala 518 (metode asli)"), ("avg", "Rata-rata dua skala")]
    for p, w in cfgs:
        m.append((f"sobel{p:g}", f"Campuran Sobel {p:g}/{num(w, 1)}"))
    m.append(("avg_al", "Rata-rata dua skala, selaras"))
    for p, w in cfgs:
        m += [(f"sobel{p:g}_al", f"Campuran Sobel {p:g}/{num(w, 1)}, selaras"),
              (f"const{p:g}_al", f"Kontrol bobot konstan (setara Sobel {p:g}/{num(w, 1)}), selaras"),
              (f"rand{p:g}_al", f"Kontrol mask acak (seluas Sobel {p:g}/{num(w, 1)}), selaras")]
    m.append(("gate", "Pembaruan bergerbang geometri"))
    return m


def scene_bootstrap(values, scenes, n_boot, seed=0):
    """Rerata dan interval 95% dengan mengambil ulang adegan (bukan citra),
    karena citra dari satu adegan berbagi struktur."""
    v = np.asarray(values, float)
    s = np.asarray(scenes, object)
    ok = np.isfinite(v)
    v, s = v[ok], s[ok]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    uniq, inv = np.unique(s.astype(str), return_inverse=True)
    sums = np.bincount(inv, weights=v)
    cnts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    est = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.percentile(est, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi), int(len(uniq))


def choose_gate(rows, ref_all, ref_tex):
    """Aturan memilih gerbang: AbsRel dekat batas terendah di antara konfigurasi
    yang AbsRel semua piksel dan AbsRel tepi teksturnya tidak lebih buruk daripada
    metode asli. Bila tidak ada yang lolos, ambil AbsRel dekat batas terendah dan
    tandai. Seri dipecah dengan luas perubahan terkecil."""
    ok = [r for r in rows if r["absrel_all"] <= ref_all and r["absrel_texture"] <= ref_tex]
    pool = ok or rows
    best = min(pool, key=lambda r: (round(r["absrel_boundary"], 6), r["changed"]))
    return {**best, "lolos_syarat": bool(ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=int, default=392)
    ap.add_argument("--hi", type=int, default=518)
    ap.add_argument("--sobel", nargs="+", default=["80:0.8", "70:0.9"],
                    help="konfigurasi Sobel persentil:bobot; yang pertama = pengaturan awal")
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--radius", type=int, default=3)
    ap.add_argument("--tol", type=int, default=3, help="toleransi F-score batas (piksel)")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.25])
    ap.add_argument("--valid-rule", default="measured", choices=["measured", "standard"])
    ap.add_argument("--gate-config", default=None, help="chosen_gate.json dari validasi (wajib untuk test)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    lo, hi = args.lo, args.hi
    cfgs = [(float(a), float(b)) for a, b in (s.split(":") for s in args.sobel)]
    methods = method_table(cfgs)
    labels = dict(methods)
    keys = [k for k, _ in methods]

    if args.gate_config:
        with open(args.gate_config) as f:
            gc = json.load(f)
        grid = [{k: gc[k] for k in GATE_GRID}]
    elif args.split == "test":
        raise SystemExit("Untuk data uji, berikan --gate-config dari hasil validasi.")
    else:
        grid = [dict(zip(GATE_GRID, v)) for v in itertools.product(*GATE_GRID.values())]
    need_snap = any(c["update"] == "snap" for c in grid)

    with open(args.split_file) as f:
        ids = json.load(f)[args.split]
    with open(os.path.join(args.pred, "times.csv")) as f:
        times = {int(r["idx"]): {k: float(v) for k, v in r.items() if k != "idx"} for r in csv.DictReader(f)}
    ids = [i for i in ids if i in times]
    if args.limit:
        ids = ids[: args.limit]
    os.makedirs(args.out, exist_ok=True)
    data = NYULabeled(args.mat)

    per_image, gate_rows, edge_rows, tau_rows = [], [], [], []
    scene_of, fuse_t = {}, defaultdict(list)
    align_k = []
    st_tol = np.ones((2 * args.tol + 1,) * 2, bool)

    for n, i in enumerate(ids):
        rgb, gt, raw = data.rgb(i), data.depth(i), data.raw_depth(i)
        scene_of[i] = data.scene(i) or f"img{i}"
        V = valid_mask(gt, raw, args.valid_rule)
        roi = eigen_crop_mask(gt.shape)
        z = np.load(os.path.join(args.pred, f"{i:04d}.npz"))
        d_lo, d_hi = z[f"d{lo}"], z[f"d{hi}"]
        rng = np.random.default_rng(args.seed * 100003 + i)

        outs, tt = {f"s{lo}": d_lo, f"s{hi}": d_hi}, {f"s{lo}": 0.0, f"s{hi}": 0.0}
        t0 = time.perf_counter()
        d_al, kk = align_scale(d_lo, d_hi)
        t_align = time.perf_counter() - t0
        align_k.append(kk)

        t0 = time.perf_counter()
        outs["avg"] = 0.5 * (d_lo + d_hi)
        tt["avg"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        outs["avg_al"] = 0.5 * (d_al + d_hi)
        tt["avg_al"] = t_align + time.perf_counter() - t0

        t0 = time.perf_counter()
        score = rgb_edge_score(rgb)
        t_score = time.perf_counter() - t0
        masks = {}
        for p, w in cfgs:
            t0 = time.perf_counter()
            S = top_percent_mask(score, p)
            t_mask = time.perf_counter() - t0
            masks[p] = S
            t0 = time.perf_counter()
            outs[f"sobel{p:g}"] = fuse(d_lo, d_hi, S, w)
            tt[f"sobel{p:g}"] = t_score + t_mask + time.perf_counter() - t0
            t0 = time.perf_counter()
            outs[f"sobel{p:g}_al"] = fuse(d_al, d_hi, S, w)
            tt[f"sobel{p:g}_al"] = t_align + t_score + t_mask + time.perf_counter() - t0
            wbar = mean_weight(S, w, roi=roi)
            t0 = time.perf_counter()
            outs[f"const{p:g}_al"] = wbar * d_hi + (1.0 - wbar) * d_al
            tt[f"const{p:g}_al"] = t_align + time.perf_counter() - t0
            t0 = time.perf_counter()
            R = random_mask_like(S, rng, roi)
            outs[f"rand{p:g}_al"] = fuse(d_al, d_hi, R, w)
            tt[f"rand{p:g}_al"] = t_align + time.perf_counter() - t0
        S80 = masks.get(80.0)
        if S80 is None:
            S80 = top_percent_mask(score, 80)

        # Area penilaian dari peta acuan (tidak dipakai oleh metode mana pun).
        B = boundary_band(gt, args.tau, args.radius)
        regions = {"all": V, "boundary": V & B, "texture": V & S80 & ~B, "outside": V & ~B}
        eg = depth_edges(gt, args.tau) & V
        eg_dil = ndimage.binary_dilation(eg, structure=st_tol)

        def score_map(pred):
            row = {}
            for r, m in regions.items():
                mm = depth_metrics(pred, gt, m)
                row[f"absrel_{r}"] = mm["absrel"]
                row[f"delta1_{r}"] = mm["delta1"]
                row[f"npix_{r}"] = mm["n_pix"]
            bp, br, bf = edge_pr(depth_edges(pred, args.tau) & V, eg, eg_dil, args.tol)
            row.update(bf_precision=bp, bf_recall=br, bf_f1=bf)
            row["changed"] = float((np.abs(pred - d_hi) > 1e-6 * d_hi)[roi].mean())
            return row

        for m, pred in outs.items():
            per_image.append({"idx": i, "scene": scene_of[i], "method": m, **score_map(pred),
                              "fuse_ms": tt[m] * 1e3})

        # Gerbang geometri: besaran bersama dihitung sekali, lalu tiap konfigurasi.
        t0 = time.perf_counter()
        g = GateInputs(rgb, d_hi, d_al, roi, need_snap=need_snap)
        t_pre = time.perf_counter() - t0 + t_align
        for c in grid:
            t0 = time.perf_counter()
            G = geometry_gate(g, c["pct_depth"], c["pct_rgb"], c["cos_min"])
            pred = gated_update(g, G, c["update"], c["cap"])
            t_c = time.perf_counter() - t0
            nG, nGV = int((G & V).sum()), int((G & V & B).sum())
            gate_rows.append({"idx": i, "scene": scene_of[i], "gate": gate_id(c), **c, **score_map(pred),
                              "gate_frac": float(G[roi].mean()),
                              "gate_precision": nGV / nG if nG else np.nan,
                              "gate_recall": nGV / int((V & B).sum()) if (V & B).any() else np.nan,
                              "fuse_ms": (t_pre + t_c) * 1e3, "_pred": pred if len(grid) == 1 else None})

        # Ketepatan pemilih tepi (Sobel 80 dan tepi prediksi 80).
        nV, nBV = int(V.sum()), int((V & B).sum())
        S_pred = top_percent_mask(pred_edge_score(d_hi), 80)
        for name, S in (("sobel_rgb", S80), ("tepi_prediksi", S_pred)):
            nS = int((S & V).sum())
            hit = int((S & V & B).sum())
            edge_rows.append({"idx": i, "selector": name,
                              "precision": hit / nS if nS else np.nan,
                              "recall": hit / nBV if nBV else np.nan,
                              "boundary_share": nBV / nV if nV else np.nan})

        if len(grid) == 1:  # kepekaan tau hanya saat konfigurasi sudah dikunci
            outs_t = {**outs, "gate": gate_rows[-1]["_pred"]}
            for t in args.taus:
                Bt = boundary_band(gt, t, args.radius) & V
                row = {"idx": i, "tau": t, "coverage": Bt.sum() / nV if nV else np.nan}
                for m, pred in outs_t.items():
                    row[m] = depth_metrics(pred, gt, Bt)["absrel"]
                tau_rows.append(row)
        for r in gate_rows[-len(grid):]:
            r.pop("_pred")

        if (n + 1) % 20 == 0 or n + 1 == len(ids):
            print(f"{n + 1}/{len(ids)} citra dinilai")
    data.close()

    # ---------------- ringkasan gerbang dan pilihan ----------------
    ref = {r: nanmean([x[f"absrel_{r}"] for x in per_image if x["method"] == f"s{hi}"]) for r in REGIONS}
    by_gate = defaultdict(list)
    for r in gate_rows:
        by_gate[r["gate"]].append(r)
    gate_summary = []
    for gid, rows in by_gate.items():
        c = {k: rows[0][k] for k in GATE_GRID}
        gate_summary.append({"gate": gid, **c,
                             **{f"absrel_{r}": nanmean([x[f"absrel_{r}"] for x in rows]) for r in REGIONS},
                             "bf_f1": nanmean([x["bf_f1"] for x in rows]),
                             "changed": nanmean([x["changed"] for x in rows]),
                             "gate_precision": nanmean([x["gate_precision"] for x in rows]),
                             "gate_recall": nanmean([x["gate_recall"] for x in rows])})
    write_csv(os.path.join(args.out, "gate_sweep.csv"), gate_summary)
    if args.gate_config:
        chosen = {**gate_summary[0], "lolos_syarat": None, "dikunci_dari": args.gate_config}
    else:
        chosen = choose_gate(gate_summary, ref["all"], ref["texture"])
    with open(os.path.join(args.out, "chosen_gate.json"), "w") as f:
        json.dump(chosen, f, indent=1)
    for r in by_gate[chosen["gate"]]:
        per_image.append({k: r[k] for k in ("idx", "scene")} | {"method": "gate"}
                         | {k: v for k, v in r.items() if k.startswith(("absrel_", "delta1_", "npix_", "bf_"))}
                         | {"changed": r["changed"], "fuse_ms": r["fuse_ms"]})
    gate_img = by_gate[chosen["gate"]]

    write_csv(os.path.join(args.out, "per_image.csv"), per_image)
    write_csv(os.path.join(args.out, "gate_per_image.csv"), gate_img)
    write_csv(os.path.join(args.out, "edge_check_per_image.csv"), edge_rows)

    # ---------------- ringkasan metode ----------------
    t_lo = float(np.mean([times[i][f"t{lo}"] for i in ids]))
    t_hi = float(np.mean([times[i][f"t{hi}"] for i in ids]))
    pm = defaultdict(list)
    for r in per_image:
        pm[r["method"]].append(r)
    summary = []
    for m in keys:
        rows = pm[m]
        sc = [r["scene"] for r in rows]
        fuse_ms = nanmean([r["fuse_ms"] for r in rows])
        if m == f"s{lo}":
            total = t_lo * 1e3
        elif m == f"s{hi}":
            total = t_hi * 1e3
        else:
            total = (t_lo + t_hi) * 1e3 + fuse_ms
        row = {"method": m, "label": labels[m]}
        for r in REGIONS:
            mean, cl, ch, ns = scene_bootstrap([x[f"absrel_{r}"] for x in rows], sc, args.n_boot, args.seed)
            row.update({f"absrel_{r}": mean, f"absrel_{r}_lo": cl, f"absrel_{r}_hi": ch})
        row.update({"delta1_all": nanmean([x["delta1_all"] for x in rows]),
                    "delta1_boundary": nanmean([x["delta1_boundary"] for x in rows]),
                    "bf_precision": nanmean([x["bf_precision"] for x in rows]),
                    "bf_recall": nanmean([x["bf_recall"] for x in rows]),
                    "bf_f1": nanmean([x["bf_f1"] for x in rows]),
                    "changed": nanmean([x["changed"] for x in rows]),
                    "fuse_ms": fuse_ms, "time_ms": total})
        summary.append(row)
    write_csv(os.path.join(args.out, "summary.csv"), summary)

    # ---------------- perbandingan berpasangan ----------------
    def per_img(m, key):
        return {r["idx"]: r[key] for r in pm[m]}

    pairs = []
    for p, _ in cfgs:
        P = f"{p:g}"
        pairs += [(f"sobel{P}", "avg"), (f"sobel{P}", f"s{hi}"),
                  (f"sobel{P}_al", "avg_al"), (f"sobel{P}_al", f"s{hi}"),
                  (f"sobel{P}_al", f"const{P}_al"), (f"sobel{P}_al", f"rand{P}_al")]
    pairs += [("gate", f"s{hi}"), ("gate", f"sobel{cfgs[0][0]:g}_al"), ("avg_al", f"s{hi}")]
    paired = []
    for m, refm in pairs:
        for key in ("absrel_boundary", "absrel_all", "absrel_texture", "bf_f1"):
            a, b = per_img(m, key), per_img(refm, key)
            common = [i for i in a if np.isfinite(a[i]) and np.isfinite(b.get(i, np.nan))]
            # AbsRel: positif = metode lebih baik (galat turun). F1: positif = lebih baik (naik).
            sign = -1.0 if key == "bf_f1" else 1.0
            diff = np.array([sign * (b[i] - a[i]) for i in common])
            mean, cl, ch, ns = scene_bootstrap(diff, [scene_of[i] for i in common], args.n_boot, args.seed)
            nz = diff[diff != 0]
            pval = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 10 else float("nan")
            paired.append({"method": m, "ref": refm, "metric": key, "n": len(diff), "n_scenes": ns,
                           "mean_gain": mean, "ci_lo": cl, "ci_hi": ch,
                           "median_gain": float(np.median(diff)) if len(diff) else float("nan"),
                           "membaik": int((diff > 0).sum()), "memburuk": int((diff < 0).sum()),
                           "wilcoxon_p": pval})
    write_csv(os.path.join(args.out, "paired.csv"), paired)

    edge = {}
    for sel in ("sobel_rgb", "tepi_prediksi"):
        rows = [r for r in edge_rows if r["selector"] == sel]
        edge[sel] = {"precision": nanmean([r["precision"] for r in rows]),
                     "recall": nanmean([r["recall"] for r in rows])}
    edge["gerbang"] = {"precision": nanmean([r["gate_precision"] for r in gate_img]),
                       "recall": nanmean([r["gate_recall"] for r in gate_img]),
                       "luas": nanmean([r["gate_frac"] for r in gate_img])}
    edge["boundary_share"] = nanmean([r["boundary_share"] for r in edge_rows if r["selector"] == "sobel_rgb"])

    tau_summary = []
    if tau_rows:
        for t in args.taus:
            rows = [r for r in tau_rows if r["tau"] == t]
            tau_summary.append({"tau": t, "coverage": nanmean([r["coverage"] for r in rows]),
                                **{m: nanmean([r[m] for r in rows]) for m in keys}})
        write_csv(os.path.join(args.out, "tau_sensitivity.csv"), tau_summary)

    # Jawaban hipotesis: (1) AbsRel batas < rata-rata dua skala yang sepadan,
    # (2) AbsRel semua piksel tidak lebih buruk daripada metode asli.
    S_ = {r["method"]: r for r in summary}
    hyp = {}
    for p, w in cfgs:
        for suf, base in (("", "avg"), ("_al", "avg_al")):
            m = f"sobel{p:g}{suf}"
            c1 = S_[m]["absrel_boundary"] < S_[base]["absrel_boundary"]
            c2 = S_[m]["absrel_all"] <= S_[f"s{hi}"]["absrel_all"]
            hyp[m] = {"syarat1_batas_lebih_baik_dari_ratarata": bool(c1),
                      "syarat2_semua_tidak_lebih_buruk_dari_518": bool(c2), "didukung": bool(c1 and c2)}

    n_scenes = len(set(scene_of.values()))
    report = {
        "split": args.split, "n_images": len(ids), "n_scenes": n_scenes,
        "n_images_with_boundary": sum(1 for r in pm["avg"] if r["npix_boundary"] > 0),
        "settings": {"lo": lo, "hi": hi, "sobel": args.sobel, "tau": args.tau, "radius": args.radius,
                     "tol": args.tol, "valid_rule": args.valid_rule, "n_boot": args.n_boot, "seed": args.seed},
        "time_infer_ms": {f"s{lo}": t_lo * 1e3, f"s{hi}": t_hi * 1e3},
        "align_factor_mean": float(np.mean(align_k)),
        "align_factor_range": [float(np.min(align_k)), float(np.max(align_k))],
        "summary": summary, "paired": paired, "edge_check": edge, "gate_chosen": chosen,
        "gate_grid_size": len(grid), "tau_sensitivity": tau_summary, "hipotesis": hyp,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(report, f, indent=1)
    write_markdown(os.path.join(args.out, "summary.md"), report, labels)
    text = open(os.path.join(args.out, "summary.md"), encoding="utf-8").read()
    try:
        print(text)
    except UnicodeEncodeError:  # konsol Windows lama
        print(text.encode("ascii", "replace").decode())


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_markdown(path, rep, labels):
    s = rep["settings"]
    L = [f"## Hasil {rep['split']}: {rep['n_images']} citra dari {rep['n_scenes']} adegan", "",
         f"tau {num(s['tau'], 2)}, radius {s['radius']} px, toleransi F-score {s['tol']} px, piksel valid "
         f"'{s['valid_rule']}'. Rata-rata faktor penyelarasan 392 ke 518: {num(rep['align_factor_mean'], 3)}. "
         f"Interval 95% dari {s['n_boot']} pengambilan ulang adegan.", "",
         "| Metode | AbsRel semua [95%] | AbsRel dekat batas [95%] | AbsRel tepi tekstur | AbsRel luar batas | "
         "delta1 semua | F1 batas | Piksel diubah dari 518 | Waktu total (ms) | Waktu gabung (ms) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["summary"]:
        L.append(f"| {r['label']} | {num(r['absrel_all'])} [{num(r['absrel_all_lo'])}–{num(r['absrel_all_hi'])}] | "
                 f"{num(r['absrel_boundary'])} [{num(r['absrel_boundary_lo'])}–{num(r['absrel_boundary_hi'])}] | "
                 f"{num(r['absrel_texture'])} | {num(r['absrel_outside'])} | {num(r['delta1_all'], 3)} | "
                 f"{num(r['bf_f1'], 3)} | {pctf(r['changed'])} | {num(r['time_ms'], 1)} | {num(r['fuse_ms'], 1)} |")
    L += ["", "### Selisih berpasangan (positif = metode lebih baik daripada pembanding)", "",
          "| Metode | Pembanding | Ukuran | Rerata selisih [95% adegan] | Median | Membaik/memburuk | p Wilcoxon |",
          "|---|---|---|---|---|---|---|"]
    for r in rep["paired"]:
        L.append(f"| {r['method']} | {r['ref']} | {r['metric']} | {num(r['mean_gain'])} "
                 f"[{num(r['ci_lo'])}; {num(r['ci_hi'])}] | {num(r['median_gain'])} | "
                 f"{r['membaik']}/{r['memburuk']} | {num(r['wilcoxon_p'], 3)} |")
    e = rep["edge_check"]
    L += ["", "### Ketepatan pemilih tepi terhadap area dekat batas", "",
          f"Cakupan area batas: {pctf(e['boundary_share'])} piksel valid.", "",
          "| Pemilih | Presisi | Kali acak | Recall |", "|---|---|---|---|"]
    for sel in ("sobel_rgb", "tepi_prediksi", "gerbang"):
        lift = e[sel]["precision"] / e["boundary_share"] if e["boundary_share"] else float("nan")
        L.append(f"| {sel} | {pctf(e[sel]['precision'])} | {num(lift, 1)} | {pctf(e[sel]['recall'])} |")
    L.append(f"\nLuas gerbang rata-rata: {pctf(e['gerbang']['luas'], 2)} piksel area potong.")
    c = rep["gate_chosen"]
    L += ["", f"### Gerbang terpilih: {c['gate']}", "",
          f"Persentil tepi kedalaman {c['pct_depth']:g}, persentil tepi RGB {c['pct_rgb']:g}, cos minimum "
          f"{num(c['cos_min'], 1)}, pembaruan '{c['update']}', batas perubahan {num(100 * c['cap'], 0)}%. "
          f"Lolos syarat: {c['lolos_syarat']}."]
    if rep["tau_sensitivity"]:
        ms = ["s518", "avg_al", "sobel80_al", "gate"]
        L += ["", "### Kepekaan tau (AbsRel dekat batas)", "",
              "| tau | Cakupan | " + " | ".join(ms) + " |", "|---" * (len(ms) + 2) + "|"]
        for r in rep["tau_sensitivity"]:
            L.append(f"| {num(r['tau'], 2)} | {pctf(r['coverage'])} | " + " | ".join(num(r.get(m)) for m in ms) + " |")
    L += ["", "### Hipotesis", ""]
    for m, h in rep["hipotesis"].items():
        L.append(f"- {labels[m]}: batas < rata-rata = {h['syarat1_batas_lebih_baik_dari_ratarata']}; "
                 f"semua <= 518 = {h['syarat2_semua_tidak_lebih_buruk_dari_518']}; didukung = {h['didukung']}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
