# P03 · Texture Edges versus Depth Boundaries: Evaluating Multi-Scale Fusion for Monocular Depth Estimation

> **Angka dan gambar paper akhir (Tahap 3)** dihasilkan oleh `P03_Tahap3_Colab.ipynb`
> (`p03/experiment.py`, `p03/gate.py`, `p03/figures3.py`, `p03/report3.py`); lihat bagian
> "Tahap 3: paper akhir" di bawah. Gambar contoh pada paper dibuat dengan
> `python -m p03.figures3 ... --idx-success 512 --idx-fail 1247`.
> Bagian "Tahap 3: uji akhir pada 654 citra" (`scripts/run_tahap3.sh`, `p03/evaluate_final.py`)
> adalah jalur evaluasi alternatif tim.

Kode proyek akhir Deep Learning Kelas A, kode paket P03.

Tim: Afifah Nabila Devi (235150207111041), Silvana Arayunda Marbun (235150201111076),
Shinta Oktavia Ramadhani (235150207111036).

Depth Anything V2 Small versi metrik dalam ruangan (Hypersim) dijalankan dua kali,
dengan ukuran masukan 392 dan 518. Di piksel yang tepinya paling tajam menurut Sobel
(20% teratas), hasil 518 diberi bobot 0,8; di piksel lain kedua hasil dirata-ratakan.
Tidak ada pelatihan ulang dan bobot model tidak diubah.

## Cara tercepat: Google Colab

1. Unggah `p03-sobel-fusion.zip` ke Google Drive, folder `MyDrive/P03_DL/`.
2. Buka `P03_Tahap2_Colab.ipynb` di Colab, pilih Runtime > Change runtime type > T4 GPU.
3. Jalankan sel dari atas ke bawah. Unduhan NYU Depth V2 (2,8 GB) hanya terjadi sekali;
   setelah itu disalin dari Drive.
4. Hasil tersimpan di `MyDrive/P03_DL/hasil_tahap2/`. Kirim `summary.md` dan isi folder
   `figures/val/` untuk dimasukkan ke naskah.

## Lewat terminal

```bash
pip install -r requirements.txt
bash scripts/setup_data.sh            # repo penulis, checkpoint, NYU, splits.mat

# 1. pembagian data: 200 citra validasi dari 795 citra latih resmi, seed 0
python -m p03.make_split --splits data/splits.mat --n-val 200 --seed 0 --out splits/p03_split.json

# 2. inferensi dua skala (menyimpan peta kedalaman mentah dalam meter + waktu)
python -m p03.infer --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --split val --repo Depth-Anything-V2 \
    --ckpt checkpoints/depth_anything_v2_metric_hypersim_vits.pth \
    --scales 392 518 --out outputs/pred/val

# 3. penilaian semua metode + sapuan persentil/bobot + kepekaan tau
python -m p03.evaluate --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --split val --pred outputs/pred/val --out results/val

# 4. gambar contoh
python -m p03.visualize --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --split val --pred outputs/pred/val --results results/val --out figures/val
```

Data uji (654 citra resmi NYU) baru dipakai di Tahap 3, dengan konfigurasi yang
sudah dipilih dari validasi (`results/val/chosen_config.json`):

```bash
python -m p03.infer ... --split test --out outputs/pred/test
python -m p03.evaluate ... --split test --pred outputs/pred/test --out results/test --pct <P> --w-edge <W> --no-sweep
```

## Pemeriksaan contoh resmi (satu foto)

```bash
python -m p03.check_official --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --pred outputs/pred/val --repo Depth-Anything-V2 --ckpt checkpoints/depth_anything_v2_metric_hypersim_vits.pth
```

Menjalankan `run.py` penulis pada citra validasi pertama (392 dan 518) dan mencetak nomor
citra, bentuk peta, rentang kedalaman, dan beda maksimum dengan hasil `p03.infer` (harus 0).

## Percobaan tambahan: skala kecil diselaraskan sebelum digabung

Skala 392 punya tingkat kedalaman yang bergeser dari skala 518. Opsi `--align` mengalikan
peta 392 dengan rasio median kedua peta per citra (tanpa peta acuan), baru kemudian digabung.
Baris satu-skala tidak diselaraskan. Tidak perlu inferensi ulang; hasil masuk folder lain:

```bash
python -m p03.evaluate --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --split val --pred outputs/pred/val --out results/val_align --align
python -m p03.visualize --mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json \
    --split val --pred outputs/pred/val --results results/val_align --out figures/val_align
```

## Tahap 3: uji akhir pada 654 citra

Satu perintah menjalankan semuanya. Inferensi uji dilewati bila `outputs/pred/test/times.csv`
sudah ada.

```bash
bash scripts/run_tahap3.sh
```

Langkah di dalamnya:

1. `p03.infer --split test`: peta 392 dan 518 untuk 654 citra uji resmi (sekitar 1 jam di CPU).
2. `p03.evaluate_final --split val`: semua metode pada 200 citra validasi, termasuk dua kontrol
   lokasi bobot (bobot konstan dengan rerata yang sama dengan skema Sobel, dan mask acak seluas
   mask Sobel) serta sapuan 16 konfigurasi pembaruan bergerbang geometri. Gerbang dipilih
   dengan aturan tetap: AbsRel dekat batas terendah di antara konfigurasi yang AbsRel semua
   piksel dan AbsRel tepi teksturnya tidak lebih buruk dari skala 518. Hasil: `chosen_gate.json`.
3. `p03.evaluate_final --split test --gate-config ...`: dijalankan sekali pada data uji dengan
   pengaturan yang sudah dikunci. Melaporkan AbsRel (semua, dekat batas, tepi tekstur, luar
   batas), delta1, F1 batas dengan toleransi 3 piksel, persentase piksel yang diubah dari peta
   518, waktu, selisih berpasangan dengan interval 95% dari pengambilan ulang adegan, dan
   uji Wilcoxon.
4. `p03.figures_final`: contoh berhasil dan gagal, serta pasangan potongan tepi objek dan
   tekstur datar.

Pembaruan bergerbang geometri (`fusion.geometry_gate`, `fusion.gated_update`) mulai dari peta
518 dan hanya mengubah piksel yang tepinya tampak di peta kedalaman 518, juga tampak di foto
dengan arah gradien yang sejalan, dan tampak pula di peta 392 yang sudah diselaraskan. Di
piksel itu nilainya diganti dengan kedalaman tetangga (5 x 5) yang warnanya paling mirip
(`snap`) atau dengan rata-rata dua skala (`blend`), dan besar perubahannya dibatasi. Peta
kedalaman acuan tidak dipakai oleh metode mana pun; acuan hanya dipakai untuk menilai.

## Isi folder

| Berkas | Fungsi |
|---|---|
| `p03/nyu.py` | membaca `nyu_depth_v2_labeled.mat`, area potong Eigen, aturan piksel valid |
| `p03/make_split.py` | pembagian validasi dan uji |
| `p03/infer.py` | menjalankan model penulis pada beberapa ukuran masukan |
| `p03/fusion.py` | skor Sobel, pemilihan 20% piksel tepi, penggabungan berbobot (tanpa acuan) |
| `p03/boundary.py` | area batas kedalaman dari peta acuan (khusus penilaian) |
| `p03/metrics.py` | AbsRel, RMSE, delta1 tanpa penyesuaian skala |
| `p03/evaluate.py` | semua metode, tabel ringkasan, uji per citra, sapuan, kepekaan tau |
| `p03/visualize.py` | gambar contoh membaik/memburuk dan pemeriksaan tau |
| `p03/evaluate_final.py` | Tahap 3: kontrol lokasi bobot, gerbang geometri, F1 batas, interval per adegan |
| `p03/figures_final.py` | Tahap 3: contoh berhasil/gagal dan pasangan tepi objek/tekstur datar |
| `scripts/run_tahap3.sh` | menjalankan seluruh Tahap 3 dan membungkus hasil |

## Keluaran `evaluate.py`

- `summary.md`: tabel siap salin (desimal koma).
- `summary.json`: semua angka ringkasan.
- `per_image.csv`: AbsRel, RMSE, delta1 per citra, metode, dan area.
- `edge_check_per_image.csv`: presisi dan recall tepi Sobel terhadap batas acuan.
- `tau_sensitivity.csv`, `sweep.csv`, `chosen_config.json`.

## Catatan

- Repo penulis dikunci pada commit `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf`.
- `infer.py` memanggil `infer_image` milik penulis dengan citra BGR, sama seperti
  `run.py`. Untuk satu foto, hasilnya identik dengan `run.py --save-numpy`.
- Piksel yang dinilai: area potong Eigen, kedalaman 0,001–10 m, dan terukur langsung oleh
  sensor (`rawDepths > 0`). Pakai `--valid-rule standard` untuk protokol tanpa syarat terakhir.
- Waktu inferensi mencakup praproses, forward, dan interpolasi ke 480 × 640; panggilan
  pemanasan tidak dihitung.


## Tahap 3: paper akhir (mengulang semua eksperimen)

**Cara tercepat:** buka `P03_Tahap3_Colab.ipynb` di Google Colab, pilih GPU T4, lalu *Run all*
(±60–90 menit). Semua angka dan gambar paper keluar di `results/` dan `figures/test3/`,
termasuk `results/angka_tahap3.md` yang memuat setiap angka di naskah dan jawaban hipotesis.

**Lewat terminal** (setelah `bash scripts/setup_data.sh`; `M` = `--mat data/nyu_depth_v2_labeled.mat --split-file splits/p03_split.json`):

```bash
# 1. inferensi tiga skala
python -m p03.infer $M --split val  --repo Depth-Anything-V2 --ckpt checkpoints/depth_anything_v2_metric_hypersim_vits.pth --scales 392 518 644 --out outputs/pred/val
python -m p03.infer $M --split test --repo Depth-Anything-V2 --ckpt checkpoints/depth_anything_v2_metric_hypersim_vits.pth --scales 392 518 644 --out outputs/pred/test
# 2. validasi: kontrol lokasi bobot + kalibrasi gerbang -> results/val3/chosen_gate.json
python -m p03.experiment $M --split val --pred outputs/pred/val --out results/val3 --calibrate
# 3. model lain (opsional): Depth Pro
pip install git+https://github.com/apple/ml-depth-pro
wget -P checkpoints https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt
python -m p03.infer_depthpro $M --split test --ckpt checkpoints/depth_pro.pt --out outputs/pred/test_dpro --fp16
# 4. uji sekali dengan pengaturan terkunci
python -m p03.experiment $M --split test --pred outputs/pred/test --extra dpro=outputs/pred/test_dpro \
    --gate-config results/val3/chosen_gate.json --out results/test3
# 5. gambar dan angka naskah
python -m p03.figures3 $M --split test --pred outputs/pred/test --results results/test3 \
    --gate-config results/val3/chosen_gate.json --out figures/test3
python -m p03.report3 --val results/val3 --test results/test3 --meta outputs/pred/test/meta.json \
    --dpro-meta outputs/pred/test_dpro/meta.json --figinfo figures/test3/figures_info.json --out results/angka_tahap3.md
```

| Berkas baru | Fungsi |
|---|---|
| `p03/gate.py` | usulan: gerbang kesepakatan geometri (gradien kedalaman 518 ∧ gradien foto ∧ arah sejajar), perubahan dibatasi |
| `p03/experiment.py` | semua metode, kontrol bobot konstan dan mask acak, area semua/batas/tekstur/datar, BF-score, luas mask, waktu, kalibrasi |
| `p03/bfscore.py` | boundary F-score kedalaman dengan toleransi piksel |
| `p03/stats.py` | interval 95% bootstrap per adegan, uji Wilcoxon per citra |
| `p03/infer_depthpro.py` | Depth Pro sebagai model pembanding lain |
| `p03/figures3.py` | contoh berhasil/gagal dengan potongan tepi objek dan tekstur datar |
| `p03/report3.py`, `p03/fill_docx.py` | angka naskah, jawaban hipotesis, pengisian naskah otomatis |
