"""Eksperimen Tahap 3: kontrol lokasi bobot, usulan gerbang geometri,
pembanding multiskala, model lain, BF-score, dan interval per adegan.

Validasi (kalibrasi gerbang + kontrol):
python -m p03.experiment --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --split val --pred outputs/pred/val --out results/val3 --calibrate

Uji (sekali, pengaturan dikunci dari validasi):
python -m p03.experiment --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --split test --pred outputs/pred/test --extra dpro=outputs/pred/test_dpro \
    --gate-config results/val3/chosen_gate.json --out results/test3

Peta kedalaman acuan hanya dipakai di bagian penilaian (area, metrik, BF).
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict

import numpy as np

from .bfscore import bf_score
from .boundary import boundary_band, depth_edges
from .fusion import align_scale, fuse, pred_edge_score, rgb_edge_score, top_percent_mask
from .gate import GateCache, cfg_name, config_grid, refine
from .metrics import depth_metrics
from .nyu import NYULabeled, eigen_crop_mask, scene_names, valid_mask
from .stats import paired_counts, scene_bootstrap

LABEL = {
    "s392": "Satu skala 392",
    "s518": "Satu skala 518 (metode asli)",
    "s644": "Satu skala 644 (resolusi uji lebih tinggi)",
    "avg": "Rata-rata 392+518 (tanpa penyelarasan)",
    "sobel": "Campuran Sobel 392+518 (Tahap 2, tanpa penyelarasan)",
    "avg_al": "Rata-rata dua skala diselaraskan (tanpa komponen utama)",
    "const_al": "Kontrol bobot konstan (rerata sama), diselaraskan",
    "rand_al": "Kontrol mask acak (luas sama), diselaraskan",
    "sobel_al": "Campuran Sobel diselaraskan",
    "pred_al": "Campuran tepi prediksi diselaraskan",
    "gate": "Gerbang kesepakatan geometri (usulan)",
    "dpro": "Depth Pro (model lain)",
}
REGIONS = ("V", "B", "T", "F")
TAUS = (0.05, 0.10, 0.15, 0.20, 0.25)
KEY_METHODS = ("s518", "s644", "avg_al", "sobel_al", "gate", "dpro")


def read_times(d):
    p = os.path.join(d, "times.csv")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return {int(r["idx"]): {k: float(v) for k, v in r.items() if k != "idx"} for r in csv.DictReader(f)}


def nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def eval_map(pred, gt, regions, gt_edges, extra_bf=False):
    row = {}
    for r, m in regions.items():
        mm = depth_metrics(pred, gt, m)
        row[f"absrel_{r}"] = mm["absrel"]
        row[f"delta1_{r}"] = mm["delta1"]
        if r == "V":
            row["rmse_V"] = mm["rmse"]
    b = bf_score(pred, gt, 0.10, 2, gt_edges=gt_edges[0.10])
    row["bf"], row["bp"], row["br"] = b["bf"], b["bp"], b["br"]
    if extra_bf:
        for rr in (1, 3):
            row[f"bf_r{rr}"] = bf_score(pred, gt, 0.10, rr, gt_edges=gt_edges[0.10])["bf"]
        row["bf_tau_mean"] = float(np.nanmean([bf_score(pred, gt, t, 2, gt_edges=gt_edges[t])["bf"] for t in TAUS]))
    return row


def selector_stats(S, V, B):
    nS, nB = (S & V).sum(), (V & B).sum()
    hit = (S & V & B).sum()
    return (hit / nS if nS else np.nan, hit / nB if nB else np.nan)


def choose(sweep, base):
    """Aturan pilih (ditulis sebelum melihat hasil): AbsRel batas terendah di antara
    konfigurasi yang tidak lebih buruk dari 518 pada semua piksel, bidang datar, dan
    tepi tekstur. Seri dipecah dengan BF lebih tinggi."""
    ok = [r for r in sweep if r["absrel_V"] <= base["absrel_V"] and r["absrel_F"] <= base["absrel_F"]
          and r["absrel_T"] <= base["absrel_T"]]
    rule = "semua syarat"
    if not ok:
        ok = [r for r in sweep if r["absrel_V"] <= base["absrel_V"]]
        rule = "hanya syarat semua piksel"
    if not ok:
        ok, rule = sweep, "tidak ada yang memenuhi syarat"
    best = min(ok, key=lambda r: (r["absrel_B"], -r["bf"]))
    return best, rule


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="nama=folder, mis. dpro=outputs/pred/test_dpro")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibrate", action="store_true", help="sapu kisi gerbang (validasi)")
    ap.add_argument("--gate-config", default=None)
    ap.add_argument("--pct", type=float, default=80)
    ap.add_argument("--w-edge", type=float, default=0.8)
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--radius", type=int, default=3)
    ap.add_argument("--valid-rule", default="measured", choices=["measured", "standard"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    ids = json.load(open(a.split_file))[a.split]
    times = read_times(a.pred)
    ids = [i for i in ids if i in times]
    if a.limit:
        ids = ids[: a.limit]
    extras = dict(e.split("=", 1) for e in a.extra)
    extra_times = {k: read_times(v) for k, v in extras.items()}
    gate_cfg = json.load(open(a.gate_config)) if a.gate_config else None
    if gate_cfg and "config" in gate_cfg:
        gate_cfg = gate_cfg["config"]
    grid = config_grid() if a.calibrate else []
    os.makedirs(a.out, exist_ok=True)

    data = NYULabeled(a.mat)
    scenes_all = scene_names(a.mat)
    roi = eigen_crop_mask((480, 640))
    rows, sel_rows, sweep_img = [], [], defaultdict(list)
    has644 = None

    for k, i in enumerate(ids):
        rgb, gt, raw = data.rgb(i), data.depth(i), data.raw_depth(i)
        V = valid_mask(gt, raw, a.valid_rule)
        B = boundary_band(gt, a.tau, a.radius)
        S = top_percent_mask(rgb_edge_score(rgb), 80)  # area evaluasi tekstur: selalu persentil 80
        regions = {"V": V, "B": V & B, "T": V & S & ~B, "F": V & ~B & ~S}
        gt_edges = {t: depth_edges(gt, t) for t in TAUS}
        z = np.load(os.path.join(a.pred, f"{i:04d}.npz"))
        d392, d518 = z["d392"], z["d518"]
        d644 = z["d644"] if "d644" in z.files else None
        has644 = d644 is not None if has644 is None else has644
        t = times[i]
        tms = {s: t.get(f"t{s}", np.nan) * 1e3 for s in (392, 518, 644)}

        outs = {}  # nama -> (peta, waktu pascaproses ms, skala yang dipakai)

        def put(name, fn, scales):
            t0 = time.perf_counter()
            m = fn()
            outs[name] = (m, (time.perf_counter() - t0) * 1e3, scales)

        put("s392", lambda: d392, (392,))
        put("s518", lambda: d518, (518,))
        if d644 is not None:
            put("s644", lambda: d644, (644,))
        put("avg", lambda: 0.5 * (d392 + d518), (392, 518))
        put("sobel", lambda: fuse(d392, d518, top_percent_mask(rgb_edge_score(rgb), a.pct), a.w_edge), (392, 518))
        put("avg_al", lambda: 0.5 * (align_scale(d392, d518)[0] + d518), (392, 518))

        def sobel_al():
            Sm = top_percent_mask(rgb_edge_score(rgb), a.pct)
            return fuse(align_scale(d392, d518)[0], d518, Sm, a.w_edge)

        put("sobel_al", sobel_al, (392, 518))
        Sm = top_percent_mask(rgb_edge_score(rgb), a.pct)
        w_mean = float(np.where(Sm, a.w_edge, 0.5)[roi].mean())
        put("const_al", lambda: fuse(align_scale(d392, d518)[0], d518, np.zeros_like(Sm), 0.0, w_mean), (392, 518))

        def rand_al():
            rng = np.random.default_rng(1000 + i)
            idx = np.flatnonzero(roi.ravel())
            R = np.zeros(roi.size, bool)
            R[rng.choice(idx, size=int(Sm.sum()), replace=False)] = True
            return fuse(align_scale(d392, d518)[0], d518, R.reshape(roi.shape), a.w_edge)

        put("rand_al", rand_al, (392, 518))
        put("pred_al", lambda: fuse(align_scale(d392, d518)[0], d518,
                                     top_percent_mask(pred_edge_score(d518), a.pct), a.w_edge), (392, 518))
        if gate_cfg:
            def gate():
                c = GateCache(rgb, d518, roi)
                sec = {392: d392, 644: d644}.get(gate_cfg.get("second"))
                return refine(c, gate_cfg, sec)[0]
            sec_scales = (518,) if gate_cfg["op"] == "snap" else (518, gate_cfg["second"])
            put("gate", gate, sec_scales)
        for name, folder in extras.items():
            zz = np.load(os.path.join(folder, f"{i:04d}.npz"))
            outs[name] = (zz[zz.files[0]], 0.0, ())

        for name, (m, post, scales) in outs.items():
            r = {"idx": i, "scene": scenes_all[i], "method": name}
            r.update(eval_map(m, gt, regions, gt_edges, extra_bf=(a.split == "test" and name in KEY_METHODS)))
            changed = (np.abs(m - d518) > 1e-6) & roi
            r["area_changed"] = float(changed.mean() / roi.mean())
            r["changed_in_B"] = float((changed & B).sum() / changed.sum()) if changed.sum() else np.nan
            if name in extras:
                r["time_ms"] = extra_times[name].get(i, {}).get("t", np.nan) * 1e3
            else:
                r["time_ms"] = sum(tms[s] for s in scales) + post
            r["post_ms"] = post
            rows.append(r)

        # Ketepatan pemilih: Sobel 20%, tepi prediksi 20%, dan mask gerbang
        for nm, Ssel in (("sobel_rgb", Sm), ("tepi_prediksi", top_percent_mask(pred_edge_score(d518), a.pct))):
            p, rc = selector_stats(Ssel, V, B)
            sel_rows.append({"idx": i, "selector": nm, "precision": p, "recall": rc,
                             "area": float(Ssel.sum() / roi.sum()), "b_share": (V & B).sum() / max(V.sum(), 1)})

        if grid:
            cache = GateCache(rgb, d518, roi)
            for cfg in grid:
                sec = {392: d392, 644: d644}.get(cfg.get("second"))
                if cfg["op"] == "blend" and sec is None:
                    continue
                m, M = refine(cache, cfg, sec)
                rr = {f"absrel_{r}": depth_metrics(m, gt, regions[r])["absrel"] for r in REGIONS}
                rr["bf"] = bf_score(m, gt, 0.10, 2, gt_edges=gt_edges[0.10])["bf"]
                rr["area"] = float(M.sum() / roi.sum())
                p, rc = selector_stats(M, V, B)
                rr["mask_precision"] = p
                sweep_img[cfg_name(cfg)].append((i, rr))
        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            print(f"{k + 1}/{len(ids)} citra dinilai", flush=True)

    # ----- kalibrasi: pilih konfigurasi lalu jadikan baris 'gate' -----
    chosen = None
    if grid:
        base = {m: nanmean([r[m] for r in rows if r["method"] == "s518"]) for m in
                ("absrel_V", "absrel_B", "absrel_T", "absrel_F", "bf")}
        cfg_by_name = {cfg_name(c): c for c in grid}
        sweep = []
        for nm, lst in sweep_img.items():
            agg = {kk: nanmean([x[1][kk] for x in lst]) for kk in lst[0][1]}
            sweep.append({"name": nm, **cfg_by_name[nm], **agg})
        best, rule = choose(sweep, base)
        chosen = {"config": cfg_by_name[best["name"]], "name": best["name"], "rule": rule,
                  "val": {kk: best[kk] for kk in ("absrel_V", "absrel_B", "absrel_T", "absrel_F", "bf", "area", "mask_precision")},
                  "val_s518": base}
        json.dump(chosen, open(os.path.join(a.out, "chosen_gate.json"), "w"), indent=1)
        write_csv(os.path.join(a.out, "gate_sweep.csv"), sweep)
        for i_, _rr in sweep_img[best["name"]]:
            gt, raw, rgb = data.depth(i_), data.raw_depth(i_), data.rgb(i_)
            z = np.load(os.path.join(a.pred, f"{i_:04d}.npz"))
            sec_map = z[f"d{chosen['config']['second']}"] if chosen["config"]["op"] == "blend" else None
            m, M = refine(GateCache(rgb, z["d518"], roi), chosen["config"], sec_map)
            V = valid_mask(gt, raw, a.valid_rule)
            B = boundary_band(gt, a.tau, a.radius)
            S = top_percent_mask(rgb_edge_score(rgb), 80)
            regions = {"V": V, "B": V & B, "T": V & S & ~B, "F": V & ~B & ~S}
            r = {"idx": i_, "scene": scenes_all[i_], "method": "gate"}
            r.update(eval_map(m, gt, regions, {0.10: depth_edges(gt, 0.10)}))
            r["area_changed"] = float(M.sum() / roi.sum())
            r["changed_in_B"] = float((M & B).sum() / M.sum()) if M.sum() else np.nan
            sec = chosen["config"].get("second")
            r["time_ms"] = times[i_]["t518"] * 1e3 + (times[i_].get(f"t{sec}", 0) * 1e3 if sec else 0)
            r["post_ms"] = np.nan
            rows.append(r)
        print("Gerbang terpilih:", best["name"], "|", rule)
    data.close()

    write_csv(os.path.join(a.out, "per_image.csv"), rows)
    write_csv(os.path.join(a.out, "selectors_per_image.csv"), sel_rows)
    summarize(rows, sel_rows, a, chosen)


def summarize(rows, sel_rows, a, chosen):
    methods = [m for m in LABEL if any(r["method"] == m for r in rows)]
    cols = sorted({k for r in rows for k in r if k not in ("idx", "scene", "method")})
    summ = []
    for m in methods:
        rr = [r for r in rows if r["method"] == m]
        summ.append({"method": m, "label": LABEL[m], **{c: nanmean([r.get(c, np.nan) for r in rr]) for c in cols}})
    # Selisih terhadap 518 per citra, interval per adegan
    by = {m: {r["idx"]: r for r in rows if r["method"] == m} for m in methods}
    base = by["s518"]
    diffs = {}
    for m in methods:
        if m == "s518":
            continue
        common = sorted(set(by[m]) & set(base))
        sc = [base[i]["scene"] for i in common]
        diffs[m] = {}
        for c in ("absrel_V", "absrel_B", "absrel_T", "absrel_F", "delta1_V", "bf"):
            d = [by[m][i].get(c, np.nan) - base[i].get(c, np.nan) for i in common]
            diffs[m][c] = scene_bootstrap(d, sc, a.n_boot)
        diffs[m]["paired_B"] = paired_counts([base[i]["absrel_B"] for i in common], [by[m][i]["absrel_B"] for i in common])
    # Selisih antar-kontrol (eksperimen isolasi lokasi bobot)
    contrasts = {}
    for x, y in (("sobel_al", "const_al"), ("sobel_al", "rand_al"), ("sobel_al", "avg_al"), ("gate", "sobel_al"),
                 ("sobel", "avg"), ("pred_al", "sobel_al")):
        if x in by and y in by:
            common = sorted(set(by[x]) & set(by[y]))
            sc = [by[x][i]["scene"] for i in common]
            contrasts[f"{x}-{y}"] = {c: scene_bootstrap([by[x][i][c] - by[y][i][c] for i in common], sc, a.n_boot)
                                     for c in ("absrel_V", "absrel_B", "absrel_T", "absrel_F", "bf")}
            contrasts[f"{x}-{y}"]["paired_B"] = paired_counts([by[y][i]["absrel_B"] for i in common],
                                                              [by[x][i]["absrel_B"] for i in common])
    sel = {}
    for nm in ("sobel_rgb", "tepi_prediksi"):
        rr = [r for r in sel_rows if r["selector"] == nm]
        sel[nm] = {k: nanmean([r[k] for r in rr]) for k in ("precision", "recall", "area")}
    sel["b_share"] = nanmean([r["b_share"] for r in sel_rows if r["selector"] == "sobel_rgb"])
    rep = {"split": a.split, "n_images": len({r["idx"] for r in rows}),
           "n_scenes": len({r["scene"] for r in rows}), "summary": summ, "diff_vs_s518": diffs,
           "contrasts": contrasts, "selectors": sel, "chosen_gate": chosen,
           "settings": {"pct": a.pct, "w_edge": a.w_edge, "tau": a.tau, "radius": a.radius, "valid_rule": a.valid_rule,
                        "n_boot": a.n_boot}}
    json.dump(rep, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    write_csv(os.path.join(a.out, "summary.csv"), summ)
    md = [f"## {a.split}: {rep['n_images']} citra, {rep['n_scenes']} adegan", "",
          "| Metode | AbsRel semua | batas | tekstur | datar | δ1 | BF (τ0,10 r2) | luas berubah | ms/citra |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in summ:
        md.append(f"| {s['label']} | {s['absrel_V']:.4f} | {s['absrel_B']:.4f} | {s['absrel_T']:.4f} | {s['absrel_F']:.4f} | "
                  f"{s['delta1_V']:.3f} | {s['bf']:.3f} | {100 * s['area_changed']:.1f}% | {s['time_ms']:.1f} |")
    md += ["", "### Selisih terhadap 518 (rerata [interval 95% per adegan]); negatif AbsRel = lebih baik", "",
           "| Metode | ΔAbsRel batas | ΔAbsRel datar | ΔAbsRel tekstur | ΔBF |", "|---|---|---|---|---|"]
    for m, d in diffs.items():
        md.append(f"| {LABEL[m]} | " + " | ".join(
            f"{d[c]['mean']:+.4f} [{d[c]['lo']:+.4f}, {d[c]['hi']:+.4f}]" for c in ("absrel_B", "absrel_F", "absrel_T", "bf")) + " |")
    md += ["", "### Kontras", ""]
    for k_, d in contrasts.items():
        md.append(f"- {k_}: ΔAbsRel batas {d['absrel_B']['mean']:+.4f} [{d['absrel_B']['lo']:+.4f}, {d['absrel_B']['hi']:+.4f}], "
                  f"semua {d['absrel_V']['mean']:+.4f}")
    if chosen:
        md += ["", f"Gerbang terpilih: {chosen['name']} ({chosen['rule']})"]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


if __name__ == "__main__":
    main()
