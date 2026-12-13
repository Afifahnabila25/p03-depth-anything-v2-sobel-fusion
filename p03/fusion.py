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


# ---------------------------------------------------------------------------
# Tahap 3: kontrol untuk memisahkan pengaruh lokasi bobot, dan pembaruan
# bergerbang geometri. Semuanya tetap tanpa peta kedalaman acuan.
# ---------------------------------------------------------------------------

def sobel_xy(img):
    gx = ndimage.sobel(img, axis=1, mode="reflect")
    gy = ndimage.sobel(img, axis=0, mode="reflect")
    return gx, gy


def mean_weight(edge_mask, w_edge, w_other=0.5, roi=None):
    """Rerata bobot skala besar di dalam roi untuk skema Sobel. Kontrol bobot
    konstan memakai angka ini di semua piksel, sehingga rata-rata bobotnya sama
    dengan skema Sobel tetapi letaknya tidak bergantung pada tepi."""
    if roi is None:
        roi = eigen_crop_mask(edge_mask.shape)
    return float(np.where(edge_mask, w_edge, w_other)[roi].mean())


def random_mask_like(mask, rng, roi=None):
    """Mask acak dengan jumlah piksel yang sama dengan mask di dalam roi."""
    if roi is None:
        roi = eigen_crop_mask(mask.shape)
    n = int((mask & roi).sum())
    pick = rng.choice(np.flatnonzero(roi), size=n, replace=False)
    out = np.zeros(mask.shape, bool)
    out.flat[pick] = True
    return out


def rgb_guided_snap(depth, lum, k=5):
    """Untuk tiap piksel, cari tetangga terdekat (k x k) dengan kedalaman
    terkecil dan terbesar, lalu ambil kedalaman tetangga yang tingkat terangnya
    lebih mirip dengan piksel itu. Di tepi yang melunak, piksel jarak-antara
    dipindahkan ke salah satu sisi sesuai warna fotonya."""
    r = k // 2
    H, W = depth.shape
    dp = np.pad(depth, r, mode="edge")
    lp = np.pad(lum, r, mode="edge")
    dmin = depth.copy()
    dmax = depth.copy()
    lmin = lum.copy()
    lmax = lum.copy()
    for dy in range(k):
        for dx in range(k):
            ds = dp[dy:dy + H, dx:dx + W]
            ls = lp[dy:dy + H, dx:dx + W]
            m = ds < dmin
            dmin[m] = ds[m]
            lmin[m] = ls[m]
            m = ds > dmax
            dmax[m] = ds[m]
            lmax[m] = ls[m]
    near = np.abs(lum - lmin) <= np.abs(lum - lmax)
    return np.where(near, dmin, dmax).astype(depth.dtype)


class GateInputs:
    """Besaran yang dipakai semua konfigurasi gerbang pada satu citra."""

    def __init__(self, rgb, d_hi, d_lo_aligned, roi=None, snap_k=5, need_snap=True):
        self.roi = eigen_crop_mask(d_hi.shape) if roi is None else roi
        lum = luminance(rgb)
        self.gxi, self.gyi = sobel_xy(lum)
        self.mi = np.hypot(self.gxi, self.gyi)
        ld = np.log(np.clip(d_hi, 1e-3, None))
        self.gxd, self.gyd = sobel_xy(ld)
        self.md = np.hypot(self.gxd, self.gyd)
        l2 = np.log(np.clip(d_lo_aligned, 1e-3, None))
        gx2, gy2 = sobel_xy(l2)
        m2 = np.hypot(gx2, gy2)
        eps = 1e-12
        # |cos| karena arah terang dan arah kedalaman tidak punya tanda yang tetap.
        self.cos_rgb = np.abs(self.gxd * self.gxi + self.gyd * self.gyi) / (self.md * self.mi + eps)
        # Dua peta kedalaman harus berubah ke arah yang sama (tanda ikut dihitung).
        self.cos_lo = (self.gxd * gx2 + self.gyd * gy2) / (self.md * m2 + eps)
        self.ratio_lo = m2 / (self.md + eps)
        self.d_hi, self.d_lo = d_hi, d_lo_aligned
        self.snap = rgb_guided_snap(d_hi, ndimage.gaussian_filter(lum, 1.0), snap_k) if need_snap else None
        self._top = {}

    def top(self, which, pct):
        key = (which, pct)
        if key not in self._top:
            self._top[key] = top_percent_mask(self.md if which == "depth" else self.mi, pct, self.roi)
        return self._top[key]


def geometry_gate(g, pct_depth, pct_rgb, cos_min, lo_ratio=0.5):
    """Piksel yang tepinya tampak pada peta kedalaman 518 (persentil pct_depth),
    juga tampak pada foto (persentil pct_rgb), arah kedua gradien sejalan
    (|cos| >= cos_min), dan peta kedua yang sudah diselaraskan memperlihatkan
    tepi yang sama (arah sejalan, besar >= lo_ratio kali besar tepi 518)."""
    return (g.top("depth", pct_depth) & g.top("rgb", pct_rgb) & (g.cos_rgb >= cos_min)
            & (g.cos_lo >= cos_min) & (g.ratio_lo >= lo_ratio))


def gated_update(g, gate, update, cap):
    """Mulai dari peta 518 dan ubah hanya di dalam gerbang. update='snap'
    memakai rgb_guided_snap; update='blend' memakai rata-rata dengan peta
    kedua yang sudah diselaraskan. Besar perubahan dibatasi cap x D518."""
    if update == "snap":
        target = g.snap
    elif update == "blend":
        target = 0.5 * (g.d_hi + g.d_lo)
    else:
        raise ValueError(update)
    delta = np.clip(target - g.d_hi, -cap * g.d_hi, cap * g.d_hi)
    return np.where(gate, g.d_hi + delta, g.d_hi).astype(np.float32)
