"""Usulan Tahap 3: perbaikan batas berbasis kesepakatan geometri.

Keluaran bawaan adalah peta 518. Sebuah piksel boleh diubah hanya bila
  (1) peta 518 sendiri memiliki gradien log-kedalaman kuat di sana,
  (2) foto juga memiliki gradien terang kuat, dan
  (3) arah kedua gradien sejajar (|cos| >= cos_min).
Gerbang ini menolak tepi tekstur (ada gradien foto, tidak ada gradien
kedalaman) dan menolak gradien kedalaman yang tidak didukung foto.

Dua operator pembaruan diuji pada validasi:
  blend : tambahkan detail dari peta skala kedua yang sudah diselaraskan,
          hanya di piksel yang gradien peta keduanya juga searah (konsisten).
  snap  : tarik nilai antara di tepi ke dataran terdekat (min/maks lokal peta
          518), untuk mengurangi flying pixels tanpa inferensi tambahan.
Besar perubahan dibatasi |delta| <= rho * D518 agar bidang datar terlindungi.
Peta kedalaman acuan tidak dipakai sama sekali.
"""
import numpy as np
from scipy import ndimage

from .fusion import align_scale, luminance
from .nyu import eigen_crop_mask


def grad(img):
    return ndimage.sobel(img, axis=1, mode="reflect"), ndimage.sobel(img, axis=0, mode="reflect")


class GateCache:
    """Gradien per citra dihitung sekali lalu dipakai ulang untuk semua konfigurasi."""

    def __init__(self, rgb, d518, roi=None):
        self.roi = eigen_crop_mask(d518.shape) if roi is None else roi
        self.d = d518
        self.dgx, self.dgy = grad(np.log(np.clip(d518, 1e-3, None)))
        self.dm = np.hypot(self.dgx, self.dgy)
        self.rgx, self.rgy = grad(luminance(rgb))
        self.rm = np.hypot(self.rgx, self.rgy)
        self.cos = np.abs(self.dgx * self.rgx + self.dgy * self.rgy) / (self.dm * self.rm + 1e-12)
        self._pct = {}
        self._snap = {}

    def pct(self, name, q):
        k = (name, q)
        if k not in self._pct:
            a = self.dm if name == "d" else self.rm
            self._pct[k] = float(np.percentile(a[self.roi], q))
        return self._pct[k]

    def gate(self, q, cos_min):
        return (self.dm > self.pct("d", q)) & (self.rm > self.pct("r", q)) & (self.cos >= cos_min) & self.roi

    def snap_target(self, win=5):
        if win not in self._snap:
            lo = ndimage.minimum_filter(self.d, size=win, mode="nearest")
            hi = ndimage.maximum_filter(self.d, size=win, mode="nearest")
            self._snap[win] = np.where(np.abs(self.d - lo) <= np.abs(hi - self.d), lo, hi)
        return self._snap[win]


def refine(cache, cfg, d_second=None):
    """Mengembalikan (peta hasil, mask piksel yang berubah).

    cfg: dict dengan op ('blend'|'snap'), q, cos_min, rho, dan untuk blend: second, alpha.
    """
    d = cache.d
    G = cache.gate(cfg["q"], cfg["cos_min"])
    if cfg["op"] == "blend":
        d2, _ = align_scale(d_second, d)
        g2x, g2y = grad(np.log(np.clip(d2, 1e-3, None)))
        m2 = np.hypot(g2x, g2y)
        cos2 = (g2x * cache.dgx + g2y * cache.dgy) / (m2 * cache.dm + 1e-12)  # bertanda: arah sama
        consistent = (cos2 >= cfg["cos_min"]) & (m2 > 0.5 * cache.pct("d", cfg["q"]))
        M = G & consistent
        delta = cfg.get("alpha", 1.0) * (d2 - d)
    elif cfg["op"] == "snap":
        M = G
        delta = cache.snap_target(cfg.get("win", 5)) - d
    else:
        raise ValueError(cfg["op"])
    lim = cfg["rho"] * d
    delta = np.clip(delta, -lim, lim)
    out = np.where(M, d + delta, d).astype(np.float32)
    return out, M & (delta != 0)


def config_grid():
    """Kisi kalibrasi pada validasi (ditetapkan sebelum melihat hasil)."""
    grid = []
    for q in (85, 90, 95):
        for c in (0.7, 0.9):
            for rho in (0.05, 0.15):
                for sec in (392, 644):
                    grid.append({"op": "blend", "second": sec, "alpha": 1.0, "q": q, "cos_min": c, "rho": rho})
                grid.append({"op": "snap", "win": 5, "q": q, "cos_min": c, "rho": rho})
    return grid


def cfg_name(c):
    s = f"{c['op']}{c.get('second', '')}_q{c['q']}_c{c['cos_min']}_r{c['rho']}"
    return s.replace(".", ",")
