"""Boundary F-score kedalaman dengan toleransi piksel.

Tepi kedalaman ditandai pada peta prediksi dan peta acuan dengan aturan yang
sama (rasio maks/min jendela 3 x 3 > 1 + tau, gagasan Bochkovskii dkk., 2025).
Kecocokan dihitung dengan toleransi r piksel (Csurka dkk., 2013):
presisi = tepi prediksi yang berada <= r piksel dari tepi acuan,
recall  = tepi acuan yang berada <= r piksel dari tepi prediksi.
Hanya piksel di dalam area potong Eigen yang dihitung.
"""
import numpy as np
from scipy import ndimage

from .boundary import depth_edges
from .nyu import eigen_crop_mask

_ROI = {}


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def bf_score(pred, gt, tau=0.10, r=2, roi=None, gt_edges=None):
    if roi is None:
        roi = _ROI.setdefault(pred.shape, eigen_crop_mask(pred.shape))
    P = depth_edges(pred, tau) & roi
    G = (depth_edges(gt, tau) if gt_edges is None else gt_edges) & roi
    nG, nP = int(G.sum()), int(P.sum())
    if nG == 0:
        return {"bf": np.nan, "bp": np.nan, "br": np.nan}
    if nP == 0:
        return {"bf": 0.0, "bp": 0.0, "br": 0.0}
    k = _disk(r) if r > 0 else np.ones((1, 1), bool)
    prec = float((P & ndimage.binary_dilation(G, structure=k)).sum() / nP)
    rec = float((G & ndimage.binary_dilation(P, structure=k)).sum() / nG)
    f = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {"bf": f, "bp": prec, "br": rec}
