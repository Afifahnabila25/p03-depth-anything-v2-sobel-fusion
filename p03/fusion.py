"""Penggabungan dua skala. Bagian ini hanya memakai foto dan keluaran model,
tidak pernah memakai peta kedalaman acuan."""
import numpy as np
from scipy import ndimage

from .nyu import eigen_crop_mask


def luminance(rgb):
    """Tingkat terang 0-1 dari RGB uint8 (bobot Rec. 601)."""
    rgb = rgb.astype(np.float32) / 255.0
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def sobel_magnitude(img):
    gx = ndimage.sobel(img, axis=1, mode="reflect")
    gy = ndimage.sobel(img, axis=0, mode="reflect")
    return np.hypot(gx, gy)


def rgb_edge_score(rgb):
    return sobel_magnitude(luminance(rgb))


def pred_edge_score(depth_pred):
    """Skor tepi dari peta kedalaman prediksi. Log membuat lompatan 2->4 m
    dan 4->8 m bernilai sama, karena yang dihitung perubahan relatif."""
    return sobel_magnitude(np.log(np.clip(depth_pred, 1e-3, None)))


def top_percent_mask(score, pct, roi=None):
    """Piksel dengan skor di atas persentil ke-pct. Persentil dihitung di dalam
    roi (bawaan: area potong Eigen) agar bingkai putih di tepi foto NYU tidak
    ikut menggeser ambang."""
    if roi is None:
        roi = eigen_crop_mask(score.shape)
    thr = np.percentile(score[roi], pct)
    return (score > thr) & roi


def fuse(d_lo, d_hi, edge_mask, w_edge=0.8, w_other=0.5):
    """w adalah bobot untuk skala besar (d_hi); skala kecil mendapat 1 - w."""
    w = np.where(edge_mask, w_edge, w_other).astype(np.float32)
    return w * d_hi + (1.0 - w) * d_lo


def align_scale(d_lo, d_hi, roi=None):
    """Menyelaraskan tingkat kedalaman skala kecil ke skala besar dengan satu
    faktor per citra: rasio median kedua peta di dalam roi. Hanya memakai dua
    keluaran model; peta kedalaman acuan tidak dipakai sama sekali.
    Mengembalikan (peta skala kecil yang sudah diselaraskan, faktor)."""
    if roi is None:
        roi = eigen_crop_mask(d_lo.shape)
    k = float(np.median(d_hi[roi]) / max(float(np.median(d_lo[roi])), 1e-6))
    return d_lo * k, k
