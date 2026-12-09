"""
Buat grafik overview untuk delapan dataset E-Nose.

Letakkan file ini di: scripts/make_figures.py
Struktur proyek yang diharapkan:
    project/
      datasets/
      python/enose_sps/loaders.py
      scripts/make_figures.py
      outputs/figures/

Grafik disimpan ke outputs/figures/dataset_overview.png.
"""

from pathlib import Path
import re
import sys
import warnings

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1. Temukan root proyek dan muat daftar nama dataset
# ---------------------------------------------------------------------

def find_project_root():
    """Cari folder yang memiliki python/enose_sps/loaders.py."""
    script_path = Path(__file__).resolve()
    candidates = [script_path.parent, *script_path.parents]

    for candidate in candidates:
        loader = candidate / "python" / "enose_sps" / "loaders.py"
        if loader.exists():
            return candidate

    raise FileNotFoundError(
        "Root proyek tidak ditemukan. Pastikan file ini berada di folder "
        "'scripts' dalam proyek yang memiliki 'python/enose_sps/loaders.py'."
    )


ROOT = find_project_root()
DATA_ROOT = ROOT / "datasets"
sys.path.insert(0, str(ROOT / "python"))

try:
    from enose_sps.loaders import DATASET_NAMES
except ImportError as exc:
    raise ImportError(
        "Tidak dapat mengimpor DATASET_NAMES dari "
        "python/enose_sps/loaders.py. Periksa struktur proyek."
    ) from exc


# ---------------------------------------------------------------------
# 2. Utilitas umum
# ---------------------------------------------------------------------

def require_file(path, description):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{description} tidak ditemukan: {path}")
    return path


def numeric_frame(frame):
    """Konversi kolom DataFrame ke numerik tanpa mengubah file sumber."""
    return frame.apply(pd.to_numeric, errors="coerce")


def series(name, x, y, axis="left", preserve_gaps=False):
    """
    Bentuk satu kurva untuk diplot.

    preserve_gaps=True dipakai untuk Calibration agar sentinel -5000 yang
    diubah menjadi NaN tetap terlihat sebagai celah, bukan disambung garis.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)

    if len(x) != len(y):
        raise ValueError(
            f"{name}: panjang sumbu X ({len(x)}) dan Y ({len(y)}) berbeda"
        )

    if preserve_gaps:
        valid_x = np.isfinite(x)
        if not valid_x.any() or not np.isfinite(y[valid_x]).any():
            raise ValueError(f"{name}: tidak ada sampel valid untuk diplot")
        x = x[valid_x]