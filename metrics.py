import numpy as np


def depth_metrics(pred, gt, mask):
    """AbsRel, RMSE (meter), dan delta1 pada piksel mask. Tanpa penyesuaian
    skala per gambar: prediksi dipakai apa adanya dalam meter."""
    n = int(mask.sum())
    if n == 0:
        return {"absrel": np.nan, "rmse": np.nan, "delta1": np.nan, "n_pix": 0}
    p = pred[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)
    p = np.clip(p, 1e-3, None)
    ratio = np.maximum(p / g, g / p)
    return {
        "absrel": float(np.mean(np.abs(p - g) / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "n_pix": n,
    }
