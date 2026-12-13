"""Interval kepercayaan per adegan (bootstrap klaster) dan uji per citra."""
import numpy as np
from scipy import stats


def scene_bootstrap(diff, scenes, n_boot=2000, seed=0, alpha=0.05):
    """Rerata selisih per citra beserta interval 95% dengan mengambil ulang
    ADEGAN (bukan citra) dengan pengembalian, karena citra dari satu adegan
    berbagi struktur."""
    diff = np.asarray(diff, float)
    scenes = np.asarray(scenes)
    ok = np.isfinite(diff)
    diff, scenes = diff[ok], scenes[ok]
    if len(diff) == 0:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n_img": 0, "n_scene": 0}
    uniq, inv = np.unique(scenes, return_inverse=True)
    sums = np.bincount(inv, weights=diff)
    cnts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boots = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi),
            "n_img": int(len(diff)), "n_scene": int(len(uniq))}


def paired_counts(a, b):
    """a - b per citra: positif berarti b lebih baik (galat lebih kecil)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    p = float(stats.wilcoxon(d).pvalue) if len(d) >= 10 and np.any(d != 0) else np.nan
    return {"n": int(len(d)), "b_lebih_baik": int((d > 0).sum()), "b_lebih_buruk": int((d < 0).sum()),
            "median": float(np.median(d)) if len(d) else np.nan, "p": p}
