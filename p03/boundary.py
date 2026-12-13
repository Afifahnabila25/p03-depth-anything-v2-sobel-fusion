"""Area batas kedalaman untuk penilaian. Dibuat dari peta kedalaman acuan,
terpisah dari Sobel yang dipakai metode saat inferensi.

Mengikuti gagasan Bochkovskii dkk. (2025): ada batas oklusi bila rasio
kedalaman piksel-piksel yang berdekatan melebihi 1 + tau.
"""
import numpy as np
from scipy import ndimage


def depth_edges(depth, tau, win=3):
    """True bila max/min kedalaman dalam jendela win x win melebihi 1 + tau.
    Jendela 3 x 3 dipakai supaya lompatan yang tersebar dua piksel tetap
    tertangkap."""
    d = np.clip(depth, 1e-3, None)
    dmax = ndimage.maximum_filter(d, size=win, mode="nearest")
    dmin = ndimage.minimum_filter(d, size=win, mode="nearest")
    return dmax / dmin > 1.0 + tau


def boundary_band(depth, tau=0.10, radius=3):
    """Tepi kedalaman acuan yang dilebarkan radius piksel ke segala arah."""
    e = depth_edges(depth, tau)
    if radius > 0:
        e = ndimage.binary_dilation(e, structure=np.ones((2 * radius + 1,) * 2, bool))
    return e


def edge_pr(pred_edges, gt_edges, gt_dilated, tol):
    """Presisi, recall, dan F1 tepi kedalaman dengan toleransi tol piksel.
    pred_edges dan gt_edges sudah dibatasi pada area penilaian."""
    ng, npred = int(gt_edges.sum()), int(pred_edges.sum())
    if ng == 0:
        return np.nan, np.nan, np.nan
    if npred == 0:
        return 0.0, 0.0, 0.0
    st = np.ones((2 * tol + 1,) * 2, bool)
    p = float((pred_edges & gt_dilated).sum() / npred)
    r = float((gt_edges & ndimage.binary_dilation(pred_edges, structure=st)).sum() / ng)
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f
