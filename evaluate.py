"""Menghitung semua metode pada citra yang sama dan menulis tabel hasil.

python -m p03.evaluate --mat data/nyu_depth_v2_labeled.mat \
    --split-file splits/p03_split.json --split val \
    --pred outputs/pred/val --out results/val

Metode yang dibandingkan
  s392, s518  : satu ukuran masukan (s518 = metode asli)
  avg         : rata-rata dua skala, bobot 0,5 / 0,5 (tanpa komponen utama)
  sobel_rgb   : usulan, bobot w_edge untuk skala besar di piksel tepi Sobel RGB
  sobel_pred  : eksplorasi, tepi diambil dari peta prediksi skala besar

Area penilaian
  all      : semua piksel valid
  boundary : piksel valid di sekitar batas kedalaman acuan (boundary.py)
  texture  : piksel valid yang terpilih oleh Sobel RGB tetapi bukan batas
             kedalaman acuan, yaitu garis tajam di foto tanpa lompatan jarak
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict

import numpy as np
from scipy import stats

from .boundary import boundary_band
from .fusion import align_scale, fuse, pred_edge_score, rgb_edge_score, top_percent_mask
from .metrics import depth_metrics
from .nyu import NYULabeled, valid_mask

LABELS = {
    "s{lo}": "Satu skala {lo}",
    "s{hi}": "Satu skala {hi} (metode asli)",
    "avg": "Rata-rata dua skala",
    "sobel_rgb": "Campuran berbobot Sobel RGB (usulan)",
    "sobel_pred": "Campuran berbobot tepi prediksi (eksplorasi)",
}


def read_times(pred_dir):
    with open(os.path.join(pred_dir, "times.csv")) as f:
        return {int(r["idx"]): {k: float(v) for k, v in r.items() if k != "idx"} for r in csv.DictReader(f)}


def nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=int, default=392)
    ap.add_argument("--hi", type=int, default=518)
    ap.add_argument("--pct", type=float, default=80, help="persentil skor tepi")
    ap.add_argument("--w-edge", type=float, default=0.8, help="bobot skala besar di piksel tepi")
    ap.add_argument("--tau", type=float, default=0.10, help="ambang rasio batas acuan")
    ap.add_argument("--radius", type=int, default=3, help="pelebaran area batas (piksel)")
    ap.add_argument("--valid-rule", default="measured", choices=["measured", "standard"])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.25])
    ap.add_argument("--sweep-pcts", type=float, nargs="+", default=[70, 80, 90])
    ap.add_argument("--sweep-ws", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--align", action="store_true",
                    help="percobaan tambahan: skala kecil diselaraskan ke skala besar (median, tanpa acuan) "
                         "sebelum digabung; baris satu-skala tetap apa adanya")
    args = ap.parse_args()

    lo, hi = args.lo, args.hi
    methods = [f"s{lo}", f"s{hi}", "avg", "sobel_rgb", "sobel_pred"]
    labels = {m: LABELS[k].format(lo=lo, hi=hi) for k, m in zip(LABELS, methods)}

    with open(args.split_file) as f:
        ids = json.load(f)[args.split]
    times = read_times(args.pred)
    ids = [i for i in ids if i in times]
    if args.limit:
        ids = ids[: args.limit]
    os.makedirs(args.out, exist_ok=True)
    data = NYULabeled(args.mat)

    per_image = []
    edge_rows = []
    tau_rows = []
    sweep_acc = defaultdict(lambda: defaultdict(list))
    fuse_t = defaultdict(list)
    align_k = []

    for k, i in enumerate(ids):
        rgb, gt, raw = data.rgb(i), data.depth(i), data.raw_depth(i)
        V = valid_mask(gt, raw, args.valid_rule)
        z = np.load(os.path.join(args.pred, f"{i:04d}.npz"))
        d_lo_raw, d_hi = z[f"d{lo}"], z[f"d{hi}"]
        d_lo = d_lo_raw
        if args.align:
            d_lo, kk = align_scale(d_lo_raw, d_hi)
            align_k.append(kk)

        t0 = time.perf_counter()
        avg = 0.5 * (d_lo + d_hi)
        fuse_t["avg"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        score_rgb = rgb_edge_score(rgb)
        S_rgb = top_percent_mask(score_rgb, args.pct)
        f_rgb = fuse(d_lo, d_hi, S_rgb, args.w_edge)
        fuse_t["sobel_rgb"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        score_pred = pred_edge_score(d_hi)
        S_pred = top_percent_mask(score_pred, args.pct)
        f_pred = fuse(d_lo, d_hi, S_pred, args.w_edge)
        fuse_t["sobel_pred"].append(time.perf_counter() - t0)

        outs = {f"s{lo}": d_lo_raw, f"s{hi}": d_hi, "avg": avg, "sobel_rgb": f_rgb, "sobel_pred": f_pred}

        B = boundary_band(gt, args.tau, args.radius)
        regions = {"all": V, "boundary": V & B, "texture": V & S_rgb & ~B}
        for m, pred in outs.items():
            for r, mask in regions.items():
                per_image.append({"idx": i, "method": m, "region": r, **depth_metrics(pred, gt, mask)})

        # Apakah piksel bertepi tajam memang berada di batas kedalaman?
        nV, nBV = V.sum(), (V & B).sum()
        for name, S in (("sobel_rgb", S_rgb), ("tepi_prediksi", S_pred)):
            nS = (S & V).sum()
            hit = (S & V & B).sum()
            edge_rows.append({
                "idx": i, "selector": name,
                "precision": hit / nS if nS else np.nan,
                "recall": hit / nBV if nBV else np.nan,
                "boundary_share": nBV / nV if nV else np.nan,
            })

        for t in args.taus:
            Bt = boundary_band(gt, t, args.radius) & V
            row = {"idx": i, "tau": t, "coverage": Bt.sum() / V.sum() if V.sum() else np.nan}
            for m, pred in outs.items():
                row[m] = depth_metrics(pred, gt, Bt)["absrel"]
            tau_rows.append(row)

        if not args.no_sweep:
            for var, score in (("sobel_rgb", score_rgb), ("tepi_prediksi", score_pred)):
                for p in args.sweep_pcts:
                    S = top_percent_mask(score, p)
                    for w in args.sweep_ws:
                        f = fuse(d_lo, d_hi, S, w)
                        sweep_acc[(var, p, w)]["all"].append(depth_metrics(f, gt, V)["absrel"])
                        sweep_acc[(var, p, w)]["boundary"].append(depth_metrics(f, gt, V & B)["absrel"])

        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            print(f"{k + 1}/{len(ids)} citra dinilai")
    data.close()

    # ---------- tabel per citra ----------
    write_csv(os.path.join(args.out, "per_image.csv"), per_image)
    write_csv(os.path.join(args.out, "edge_check_per_image.csv"), edge_rows)
    write_csv(os.path.join(args.out, "tau_per_image.csv"), tau_rows)

    # ---------- ringkasan ----------
    def agg(method, region, key="absrel"):
        return nanmean([r[key] for r in per_image if r["method"] == method and r["region"] == region])

    t_lo = np.mean([times[i][f"t{lo}"] for i in ids])
    t_hi = np.mean([times[i][f"t{hi}"] for i in ids])
    time_ms = {
        f"s{lo}": t_lo * 1e3,
        f"s{hi}": t_hi * 1e3,
        **{m: (t_lo + t_hi + np.mean(fuse_t[m])) * 1e3 for m in ("avg", "sobel_rgb", "sobel_pred")},
    }
    n_boundary = sum(1 for r in per_image if r["method"] == "avg" and r["region"] == "boundary" and r["n_pix"] > 0)
    n_texture = sum(1 for r in per_image if r["method"] == "avg" and r["region"] == "texture" and r["n_pix"] > 0)

    summary = []
    for m in methods:
        summary.append({
            "method": m, "label": labels[m],
            "absrel_all": agg(m, "all"), "absrel_boundary": agg(m, "boundary"),
            "absrel_texture": agg(m, "texture"),
            "rmse_all": agg(m, "all", "rmse"), "delta1_all": agg(m, "all", "delta1"),
            "time_ms": time_ms[m],
            "fuse_ms": float(np.mean(fuse_t[m]) * 1e3) if m in fuse_t else 0.0,
        })
    write_csv(os.path.join(args.out, "summary.csv"), summary)

    # Perbandingan berpasangan per citra di area batas.
    def per_img(m, region):
        return {r["idx"]: r["absrel"] for r in per_image if r["method"] == m and r["region"] == region}

    paired = {}
    prop = per_img("sobel_rgb", "boundary")
    for ref in ("avg", f"s{hi}"):
        refd = per_img(ref, "boundary")
        common = [i for i in prop if np.isfinite(prop[i]) and np.isfinite(refd[i])]
        diff = np.array([refd[i] - prop[i] for i in common])  # positif = usulan lebih baik
        p = float(stats.wilcoxon(diff).pvalue) if len(diff) >= 10 and np.any(diff != 0) else float("nan")
        paired[ref] = {
            "n": len(diff),
            "membaik": int((diff > 0).sum()),
            "memburuk": int((diff < 0).sum()),
            "median_selisih": float(np.median(diff)) if len(diff) else float("nan"),
            "wilcoxon_p": p,
        }

    edge_summary = {}
    for sel in ("sobel_rgb", "tepi_prediksi"):
        rows = [r for r in edge_rows if r["selector"] == sel]
        edge_summary[sel] = {
            "precision": nanmean([r["precision"] for r in rows]),
            "recall": nanmean([r["recall"] for r in rows]),
        }
    edge_summary["boundary_share"] = nanmean([r["boundary_share"] for r in edge_rows if r["selector"] == "sobel_rgb"])

    tau_summary = []
    for t in args.taus:
        rows = [r for r in tau_rows if r["tau"] == t]
        tau_summary.append({"tau": t, "coverage": nanmean([r["coverage"] for r in rows]),
                            **{m: nanmean([r[m] for r in rows]) for m in methods}})
    write_csv(os.path.join(args.out, "tau_sensitivity.csv"), tau_summary)

    sweep_summary, chosen = [], None
    if not args.no_sweep:
        ref_all = agg(f"s{hi}", "all")
        for (var, p, w), v in sweep_acc.items():
            sweep_summary.append({"variant": var, "pct": p, "w_edge": w,
                                  "absrel_all": nanmean(v["all"]), "absrel_boundary": nanmean(v["boundary"])})
        write_csv(os.path.join(args.out, "sweep.csv"), sweep_summary)
        # Aturan memilih di validasi: AbsRel batas terendah, dengan syarat AbsRel
        # semua piksel tidak lebih buruk dari metode asli.
        ok = [r for r in sweep_summary if r["variant"] == "sobel_rgb" and r["absrel_all"] <= ref_all]
        pool = ok or [r for r in sweep_summary if r["variant"] == "sobel_rgb"]
        chosen = min(pool, key=lambda r: r["absrel_boundary"])
        chosen = {**chosen, "memenuhi_syarat_semua_piksel": bool(ok)}
        with open(os.path.join(args.out, "chosen_config.json"), "w") as f:
            json.dump(chosen, f, indent=1)

    report = {
        "split": args.split, "n_images": len(ids),
        "n_images_with_boundary": n_boundary, "n_images_with_texture": n_texture,
        "settings": {k: getattr(args, k) for k in ("lo", "hi", "pct", "w_edge", "tau", "radius", "valid_rule", "align")},
        "align_factor_mean": float(np.mean(align_k)) if align_k else None,
        "summary": summary, "paired_boundary": paired, "edge_check": edge_summary,
        "tau_sensitivity": tau_summary, "chosen_config": chosen,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(report, f, indent=1)
    write_markdown(os.path.join(args.out, "summary.md"), report, methods)
    print(open(os.path.join(args.out, "summary.md")).read())


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(x, nd=4):
    # Desimal koma agar bisa langsung disalin ke naskah berbahasa Indonesia.
    return "-" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",")


def pct(x):
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%".replace(".", ",")


def write_markdown(path, rep, methods):
    s = rep["settings"]
    L = [f"## Hasil {rep['split']} ({rep['n_images']} citra)", "",
         f"Pengaturan: skala {s['lo']} dan {s['hi']}, persentil {fmt(s['pct'], 0)}, bobot tepi {fmt(s['w_edge'], 2)}, "
         f"tau {fmt(s['tau'], 2)}, radius {s['radius']} px, piksel valid '{s['valid_rule']}'."
         + (f" Skala {s['lo']} diselaraskan ke skala {s['hi']} (rasio median per citra, tanpa acuan; "
            f"rata-rata faktor {fmt(rep['align_factor_mean'], 3)}) sebelum digabung; baris satu skala tidak diselaraskan."
            if s.get("align") else ""), "",
         "| Metode | AbsRel semua | AbsRel dekat batas | AbsRel tepi tekstur | delta1 semua | Waktu total (ms/citra) | Waktu gabung (ms/citra) |",
         "|---|---|---|---|---|---|---|"]
    for r in rep["summary"]:
        L.append(f"| {r['label']} | {fmt(r['absrel_all'])} | {fmt(r['absrel_boundary'])} | "
                 f"{fmt(r['absrel_texture'])} | {fmt(r['delta1_all'], 3)} | {fmt(r['time_ms'], 1)} | {fmt(r['fuse_ms'], 1)} |")
    L += ["", f"Citra dengan piksel batas: {rep['n_images_with_boundary']}; "
              f"dengan piksel tepi tekstur: {rep['n_images_with_texture']}.", "",
          "### Per citra, area batas (usulan dibanding pembanding)", "",
          "| Pembanding | n | Membaik | Memburuk | Median selisih AbsRel | p Wilcoxon |", "|---|---|---|---|---|---|"]
    for ref, v in rep["paired_boundary"].items():
        L.append(f"| {ref} | {v['n']} | {v['membaik']} | {v['memburuk']} | {fmt(v['median_selisih'])} | {fmt(v['wilcoxon_p'], 3)} |")
    e = rep["edge_check"]
    L += ["", "### Apakah tepi tajam = batas kedalaman?", "",
          f"Area batas acuan mencakup rata-rata {pct(e['boundary_share'])} piksel valid. Jika piksel tepi dipilih "
          "acak, presisinya sekitar angka itu; kolom 'kali acak' = presisi / cakupan batas.", "",
          "| Pemilih tepi | Presisi (tepi yang jatuh di batas) | Kali acak | Recall (batas yang tertangkap) |",
          "|---|---|---|---|"]
    for sel in ("sobel_rgb", "tepi_prediksi"):
        lift = e[sel]["precision"] / e["boundary_share"] if e["boundary_share"] else float("nan")
        L.append(f"| {sel} | {pct(e[sel]['precision'])} | {fmt(lift, 1)} | {pct(e[sel]['recall'])} |")
    L += ["", "### Kepekaan terhadap tau (AbsRel dekat batas)", "",
          "| tau | Cakupan batas | " + " | ".join(methods) + " |", "|---" * (len(methods) + 2) + "|"]
    for r in rep["tau_sensitivity"]:
        L.append(f"| {fmt(r['tau'], 2)} | {pct(r['coverage'])} | " + " | ".join(fmt(r[m]) for m in methods) + " |")
    if rep["chosen_config"]:
        c = rep["chosen_config"]
        L += ["", f"Konfigurasi terpilih di validasi: persentil {fmt(c['pct'], 0)}, bobot {fmt(c['w_edge'], 2)} "
                  f"(AbsRel semua {fmt(c['absrel_all'])}, dekat batas {fmt(c['absrel_boundary'])}; "
                  f"syarat semua piksel {'terpenuhi' if c['memenuhi_syarat_semua_piksel'] else 'TIDAK terpenuhi'})."]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
