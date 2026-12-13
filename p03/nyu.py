"""Pembaca NYU Depth V2 (labeled, 1449 citra) dan aturan piksel valid.

Berkas nyu_depth_v2_labeled.mat berformat MATLAB v7.3 (HDF5), sehingga dibaca
dengan h5py. Larik di dalamnya tersimpan dengan sumbu terbalik:
images (N, 3, 640, 480), depths dan rawDepths (N, 640, 480).
"""
import h5py
import numpy as np
import scipy.io

# Area potong Eigen pada citra 480 x 640: baris 45..470, kolom 41..600.
EIGEN_CROP = (45, 471, 41, 601)
MIN_DEPTH = 1e-3
MAX_DEPTH = 10.0


def eigen_crop_mask(shape=(480, 640)):
    top, bottom, left, right = EIGEN_CROP
    m = np.zeros(shape, dtype=bool)
    m[top:bottom, left:right] = True
    return m


class NYULabeled:
    def __init__(self, mat_path):
        self.f = h5py.File(mat_path, "r")
        self.images = self.f["images"]
        self.depths = self.f["depths"]
        self.raw_depths = self.f["rawDepths"]
        self._scene_refs = None

    def __len__(self):
        return self.images.shape[0]

    def rgb(self, i):
        """Citra RGB uint8, bentuk (480, 640, 3)."""
        return np.ascontiguousarray(np.asarray(self.images[i]).transpose(2, 1, 0))

    def depth(self, i):
        """Kedalaman acuan (sudah diisi/inpainting) dalam meter, (480, 640)."""
        return np.ascontiguousarray(np.asarray(self.depths[i]).T).astype(np.float32)

    def raw_depth(self, i):
        """Kedalaman mentah Kinect; nilai 0 berarti sensor tidak mengukur."""
        return np.ascontiguousarray(np.asarray(self.raw_depths[i]).T).astype(np.float32)

    def scene(self, i):
        """Nama adegan, mis. 'kitchen_0028b'. Dipakai untuk interval per adegan.
        Mengembalikan None bila berkas tidak menyimpan field 'scenes'."""
        try:
            if self._scene_refs is None:
                self._scene_refs = np.asarray(self.f["scenes"]).ravel()
            chars = np.asarray(self.f[self._scene_refs[i]]).ravel()
            return "".join(chr(int(c)) for c in chars)
        except Exception:
            return None

    def close(self):
        self.f.close()


def valid_mask(depth, raw_depth, rule="measured"):
    """Piksel yang dinilai.

    rule="measured": dalam area Eigen, kedalaman 0,001-10 m, dan benar-benar
    terukur oleh sensor (rawDepth > 0). Piksel hasil inpainting tidak dinilai.
    rule="standard": hanya area Eigen dan rentang kedalaman (protokol umum).
    """
    m = eigen_crop_mask(depth.shape) & (depth > MIN_DEPTH) & (depth < MAX_DEPTH)
    if rule == "measured":
        m &= raw_depth > 0
    elif rule != "standard":
        raise ValueError(f"aturan valid tidak dikenal: {rule}")
    return m


def load_official_split(splits_mat):
    """Indeks resmi (berbasis 0): 795 latih dan 654 uji."""
    s = scipy.io.loadmat(splits_mat)
    train = s["trainNdxs"].ravel().astype(int) - 1
    test = s["testNdxs"].ravel().astype(int) - 1
    return train, test


def scene_names(mat_path):
    """Nama adegan per citra (indeks berbasis 0), mis. 'kitchen_0028b'.

    Huruf terakhir setelah nomor (a, b, ...) menandai rekaman lanjutan dari
    ruangan yang sama, jadi dibuang agar satu ruangan menjadi satu kelompok.
    """
    import re

    with h5py.File(mat_path, "r") as f:
        refs = f["scenes"][0]
        names = ["".join(chr(int(c)) for c in np.asarray(f[r]).ravel()) for r in refs]
    return [re.sub(r"(_\d+)[a-z]$", r"\1", n) for n in names]
