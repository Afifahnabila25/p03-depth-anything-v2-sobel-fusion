#!/usr/bin/env bash
# Tahap 3 dalam satu perintah (dari folder repo, venv aktif):
#   bash scripts/run_tahap3.sh
# 1. inferensi 654 citra uji, dilewati bila sudah ada
# 2. validasi: kontrol lokasi bobot + sapuan gerbang geometri, memilih satu gerbang
# 3. uji sekali dengan pengaturan yang sudah dikunci
# 4. gambar contoh, lalu semua hasil dibungkus menjadi tahap3_hasil.zip
set -euo pipefail
export PYTHONUTF8=1
MAT=data/nyu_depth_v2_labeled.mat
SPLIT=splits/p03_split.json
CKPT=checkpoints/depth_anything_v2_metric_hypersim_vits.pth

if [ ! -f outputs/pred/test/times.csv ]; then
  echo "== inferensi 654 citra uji (sekitar 1 jam di CPU) =="
  python -m p03.infer --mat "$MAT" --split-file "$SPLIT" --split test --repo Depth-Anything-V2 \
    --ckpt "$CKPT" --scales 392 518 --out outputs/pred/test
else
  echo "== prediksi uji sudah ada, inferensi dilewati =="
fi

echo "== validasi: kontrol + sapuan gerbang =="
python -m p03.evaluate_final --mat "$MAT" --split-file "$SPLIT" --split val \
  --pred outputs/pred/val --out results/val_final

echo "== uji: pengaturan terkunci dari validasi =="
python -m p03.evaluate_final --mat "$MAT" --split-file "$SPLIT" --split test \
  --pred outputs/pred/test --out results/test_final --gate-config results/val_final/chosen_gate.json

echo "== gambar =="
python -m p03.figures_final --mat "$MAT" --split-file "$SPLIT" --split test \
  --pred outputs/pred/test --results results/test_final --out figures/test_final

python - <<'PY'
import glob, os, zipfile
files = (glob.glob("results/val_final/*") + glob.glob("results/test_final/*") + glob.glob("figures/test_final/*")
         + ["outputs/pred/test/meta.json", "outputs/pred/test/times.csv", "outputs/pred/val/times.csv"])
with zipfile.ZipFile("tahap3_hasil.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if os.path.isfile(f):
            z.write(f)
print(f"tahap3_hasil.zip: {len(files)} berkas, {os.path.getsize('tahap3_hasil.zip') / 1e6:.1f} MB")
PY
echo "Selesai. Kirim tahap3_hasil.zip."
