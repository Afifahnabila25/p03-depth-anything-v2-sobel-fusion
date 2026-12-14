"""Semua angka naskah Tahap 3 sebagai kunci, plus kalimat jawaban hipotesis.

python -m p03.report3 --val results/val3 --test results/test3 --meta outputs/pred/test/meta.json \
    --dpro-meta outputs/pred/test_dpro/meta.json --figinfo figures/test3/figures_info.json \
    --out results/angka_tahap3.md

Aturan hipotesis (ditulis sebelum data uji dijalankan, lihat naskah Bagian 1.5):
 H1 (Tahap 1): AbsRel batas Sobel < rata-rata dua skala DAN AbsRel semua Sobel <= skala 518.
 H2 (lokasi bobot): campuran Sobel diselaraskan lebih baik di batas daripada kontrol bobot
    konstan DAN kontrol mask acak; batas atas interval 95% per adegan kedua selisih < 0.
 H3 (gerbang): ΔAbsRel batas gerbang − 518 < 0 dengan batas atas interval < 0, serta rerata
    ΔAbsRel bidang datar dan tepi tekstur <= 0,001.
"""
import argparse
import json
import os

import numpy as np

SH = {"V": "semua", "B": "batas", "T": "tekstur", "F": "datar"}
TOL = 0.001


def f(x, nd=4, sign=False):
    if x is None or not np.isfinite(x):
        return "-"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def pc(x, nd=1):
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}%".replace(".", ",")


def fp(p):
    if p is None or not np.isfinite(p):
        return "-"
    return "< 0,001" if p < 0.001 else f(p, 3)


def ci(d, nd=4):
    return f"{f(d['mean'], nd, True)} [{f(d['lo'], nd, True)}; {f(d['hi'], nd, True)}]"


def block(tag, rep, K):
    K[f"{tag}.n"] = str(rep["n_images"])
    K[f"{tag}.nadegan"] = str(rep["n_scenes"])
    for s in rep["summary"]:
        m = s["method"]
        for r, nm in SH.items():
            K[f"{tag}.{m}.{nm}"] = f(s.get(f"absrel_{r}"))
        K[f"{tag}.{m}.d1"] = f(s.get("delta1_V"), 3)
        K[f"{tag}.{m}.d1batas"] = f(s.get("delta1_B"), 3)
        K[f"{tag}.{m}.rmse"] = f(s.get("rmse_V"), 3)
        for k in ("bf", "bp", "br", "bf_r1", "bf_r3", "bf_tau_mean"):
            K[f"{tag}.{m}.{k.replace('_', '')}"] = f(s.get(k), 3)
        K[f"{tag}.{m}.luas"] = pc(s.get("area_changed"))
        K[f"{tag}.{m}.dibatas"] = pc(s.get("changed_in_B"))
        K[f"{tag}.{m}.ms"] = f(s.get("time_ms"), 1)
        K[f"{tag}.{m}.postms"] = f(s.get("post_ms"), 1)
    for m, d in rep["diff_vs_s518"].items():
        for c, nm in (("absrel_V", "semua"), ("absrel_B", "batas"), ("absrel_T", "tekstur"), ("absrel_F", "datar"),
                      ("bf", "bf"), ("delta1_V", "d1")):
            nd = 3 if c in ("bf", "delta1_V") else 4
            K[f"{tag}.d.{m}.{nm}"] = ci(d[c], nd)
        pb = d["paired_B"]
        K[f"{tag}.p.{m}.n"], K[f"{tag}.p.{m}.membaik"], K[f"{tag}.p.{m}.memburuk"] = str(pb["n"]), str(pb["b_lebih_baik"]), str(pb["b_lebih_buruk"])
        K[f"{tag}.p.{m}.p"] = fp(pb["p"])
    for k, d in rep["contrasts"].items():
        for c, nm in (("absrel_V", "semua"), ("absrel_B", "batas"), ("absrel_T", "tekstur"), ("absrel_F", "datar"), ("bf", "bf")):
            K[f"{tag}.k.{k}.{nm}"] = ci(d[c], 3 if c == "bf" else 4)
        pb = d["paired_B"]
        K[f"{tag}.k.{k}.membaik"], K[f"{tag}.k.{k}.memburuk"], K[f"{tag}.k.{k}.p"] = str(pb["b_lebih_baik"]), str(pb["b_lebih_buruk"]), fp(pb["p"])
    sel = rep["selectors"]
    K[f"{tag}.sel.cakupan"] = pc(sel["b_share"])
    for nm, key in (("sobel", "sobel_rgb"), ("tepipred", "tepi_prediksi")):
        K[f"{tag}.sel.{nm}.presisi"] = pc(sel[key]["precision"])
        K[f"{tag}.sel.{nm}.recall"] = pc(sel[key]["recall"])
        K[f"{tag}.sel.{nm}.kaliacak"] = f(sel[key]["precision"] / sel["b_share"], 1) if sel["b_share"] else "-"


def verdicts(rep):
    s = {x["method"]: x for x in rep["summary"]}
    d, k = rep["diff_vs_s518"], rep["contrasts"]
    out = {}
    # H1
    c1 = s["sobel"]["absrel_B"] < s["avg"]["absrel_B"]
    c2 = s["sobel"]["absrel_V"] <= s["s518"]["absrel_V"]
    ok1 = c1 and c2
    out["H1"] = (ok1, (
        f"H1 (hipotesis Tahap 1) {'didukung' if ok1 else 'tidak didukung'}. Pada {rep['n_images']} foto uji, campuran Sobel "
        f"tanpa penyelarasan memberi AbsRel dekat batas {f(s['sobel']['absrel_B'])}, "
        f"{'lebih rendah' if c1 else 'tidak lebih rendah'} daripada rata-rata dua skala ({f(s['avg']['absrel_B'])}), "
        f"sedangkan AbsRel seluruh pikselnya {f(s['sobel']['absrel_V'])} dibanding {f(s['s518']['absrel_V'])} pada skala 518, "
        f"sehingga syarat tidak lebih buruk dari metode asli {'terpenuhi' if c2 else 'tidak terpenuhi'}."))
    # H2
    kc, kr = k["sobel_al-const_al"]["absrel_B"], k["sobel_al-rand_al"]["absrel_B"]
    ok2 = kc["hi"] < 0 and kr["hi"] < 0
    out["H2"] = (ok2, (
        f"H2 (lokasi bobot) {'didukung' if ok2 else 'tidak didukung'}. Dibanding kontrol bobot konstan, campuran Sobel "
        f"diselaraskan mengubah AbsRel dekat batas sebesar {ci(kc)}, dan dibanding mask acak seluas sama sebesar {ci(kr)} "
        f"(rerata [interval 95% per adegan]; negatif berarti Sobel lebih baik). "
        + ("Kedua interval berada di bawah nol, sehingga lokasi tepi Sobel memberi manfaat di luar efek bobot rata-rata."
           if ok2 else "Setidaknya satu interval mencakup nol atau berada di atas nol, sehingga manfaat Sobel tidak dapat "
                       "dipisahkan dari efek memberi bobot lebih besar ke peta 518.")))
    # H3
    g = d.get("gate")
    if g:
        okb = g["absrel_B"]["hi"] < 0
        okf = g["absrel_F"]["mean"] <= TOL and g["absrel_T"]["mean"] <= TOL
        ok3 = okb and okf
        out["H3"] = (ok3, (
            f"H3 (gerbang kesepakatan geometri) {'didukung' if ok3 else 'tidak didukung'}. Dibanding skala 518, usulan mengubah "
            f"AbsRel dekat batas sebesar {ci(g['absrel_B'])}, bidang datar {ci(g['absrel_F'])}, dan tepi tekstur "
            f"{ci(g['absrel_T'])}, sedangkan BF-score berubah {ci(g['bf'], 3)}. "
            + ("Interval di area batas seluruhnya di bawah nol dan bidang datar serta tekstur tidak memburuk lebih dari 0,001."
               if ok3 else
               ("Bidang datar atau tepi tekstur memburuk lebih dari 0,001." if okb else
                "Batas atas interval di area batas tidak berada di bawah nol, sehingga perbaikan batas belum terbukti."))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--dpro-meta", default=None)
    ap.add_argument("--figinfo", default=None)
    ap.add_argument("--out", default="results/angka_tahap3.md")
    a = ap.parse_args()
    vrep = json.load(open(os.path.join(a.val, "summary.json")))
    trep = json.load(open(os.path.join(a.test, "summary.json")))
    K = {}
    block("V", vrep, K)
    block("T", trep, K)
    ch = vrep.get("chosen_gate")
    if ch:
        c = ch["config"]
        K["G.op"] = {"blend": f"tambah detail dari peta {c.get('second')} diselaraskan", "snap": "tarik ke dataran lokal (snap)"}[c["op"]]
        K["G.q"], K["G.c"], K["G.rho"] = f(c["q"], 0), f(c["cos_min"], 1), f(c["rho"], 2)
        K["G.aturan"] = ch["rule"]
        K["G.nama"] = ch["name"]
        K["G.val.batas"], K["G.val.semua"] = f(ch["val"]["absrel_B"]), f(ch["val"]["absrel_V"])
        K["G.val.luas"], K["G.val.presisi"] = pc(ch["val"]["area"]), pc(ch["val"]["mask_precision"])
    for path, tag in ((a.meta, "meta"), (a.dpro_meta, "dmeta")):
        if path and os.path.exists(path):
            m = json.load(open(path))
            K[f"{tag}.gpu"] = m.get("gpu") or m.get("device", "-")
            if tag == "meta":
                K["meta.torch"], K["meta.python"] = m.get("torch", "-"), m.get("python", "-")
                K["meta.commit"] = (m.get("repo_commit") or "-")[:7]
                sk = [str(x) for x in m.get("scales", [])]
                K["meta.skala"] = (", ".join(sk[:-1]) + ", dan " + sk[-1]) if len(sk) > 1 else "".join(sk)
            else:
                K["dmeta.presisi"] = m.get("precision", "-").replace("torch.", "")
    if a.figinfo and os.path.exists(a.figinfo):
        fi = json.load(open(a.figinfo))
        for nm, tag in (("gerbang_berhasil.png", "berhasil"), ("gerbang_gagal.png", "gagal")):
            if nm in fi:
                K[f"F.{tag}.idx"] = str(fi[nm]["idx"])
                for k in ("s518", "sobel", "gate"):
                    K[f"F.{tag}.{k}"] = f(fi[nm][k])
    v = verdicts(trep)
    for h, (ok, txt) in v.items():
        K[f"{h}.status"] = "didukung" if ok else "tidak didukung"
        K[f"{h}.kalimat"] = txt
    vv = verdicts(vrep)
    for h, (ok, txt) in vv.items():
        K[f"V{h}.status"] = "didukung" if ok else "tidak didukung"

    L = ["# Angka naskah Tahap 3", "", "## Jawaban hipotesis (data uji)", ""]
    L += [K[f"{h}.kalimat"] for h in v] + ["", "## Semua kunci", "", "| Kunci | Nilai |", "|---|---|"]
    L += [f"| [{k}] | {x} |" for k, x in K.items()]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    json.dump(K, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1, ensure_ascii=False)
    print("\n".join(L[:8]))
    print(f"{len(K)} kunci -> {a.out}")


if __name__ == "__main__":
    main()
