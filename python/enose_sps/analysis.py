import numpy as np
from scipy import signal


def extract_features(x):
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if not finite.any():
        return {"mean": np.nan, "min": np.nan, "max": np.nan, "peak": np.nan, "area": np.nan, "slope_max": np.nan}
    x = x[finite]
    if len(x) < 2:
        return {"mean": float(x.mean()), "min": float(x.min()), "max": float(x.max()), "peak": float(x.max()), "area": float(x.sum()), "slope_max": 0.0}
    slope = np.diff(x)
    return {
        "mean": float(x.mean()), "min": float(x.min()), "max": float(x.max()),
        "peak": float(x.max()), "area": float(x.sum()),
        "slope_max": float(slope.max()),
    }


def welch_psd(x, fs=1.0):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 4:
        return np.array([0.0]), np.array([0.0])
    nperseg = min(256, len(x))
    return signal.welch(x, fs=fs, nperseg=nperseg)


def stft(x, fs=1.0, nperseg=128):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    nperseg = min(nperseg, max(2, len(x)))
    return signal.stft(x, fs=fs, nperseg=nperseg)
