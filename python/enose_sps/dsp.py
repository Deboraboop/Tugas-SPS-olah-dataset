import numpy as np
from scipy import signal


def convolve_direct(x, h, mode="same"):
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    full = np.array([sum(x[j] * h[k-j] for j in range(max(0, k-len(h)+1), min(k+1, len(x))) if 0 <= k-j < len(h)) for k in range(len(x)+len(h)-1)])
    if mode == "full":
        return full
    if mode == "same":
        start = (len(h)-1)//2
        return full[start:start+len(x)]
    if mode == "valid":
        return full[len(h)-1:len(x)]
    raise ValueError("mode must be full, same, or valid")


def moving_average(x, width):
    x = np.asarray(x, dtype=float)
    width = max(1, int(width))
    kernel = np.ones(width, dtype=float) / width
    return convolve_direct(x, kernel, mode="same")


def gaussian_kernel(sigma, radius=None):
    if radius is None:
        radius = int(np.ceil(3*sigma))
    n = np.arange(-radius, radius+1, dtype=float)
    kernel = np.exp(-(n*n)/(2*sigma*sigma))
    return kernel/kernel.sum()


def median_filter(x, width):
    x = np.asarray(x, dtype=float)
    width = max(1, int(width))
    if width % 2 == 0:
        width += 1
    pad = width//2
    padded = np.pad(x, (pad,pad), mode="edge")
    return np.array([np.median(padded[i:i+width]) for i in range(len(x))])


def hampel_filter(x, width=7, nsigma=3.0):
    x = np.asarray(x, dtype=float)
    width = max(3, int(width))
    if width % 2 == 0:
        width += 1
    pad = width//2
    padded = np.pad(x, (pad,pad), mode="edge")
    out = x.copy()
    for i in range(len(x)):
        window = padded[i:i+width]
        median = np.median(window)
        mad = 1.4826*np.median(np.abs(window-median))
        if mad > 0 and abs(x[i]-median) > nsigma*mad:
            out[i] = median
    return out


def firwin_window(numtaps, cutoff, fs, window="hamming", pass_zero="lowpass"):
    return signal.firwin(numtaps=numtaps, cutoff=cutoff, fs=fs, window=window, pass_zero=pass_zero)


def butter_filter(order, cutoff, fs, btype="lowpass"):
    return signal.butter(order, cutoff, btype=btype, fs=fs, output="ba")


def lfilter_steady(b, a, x):
    x = np.asarray(x, dtype=float)
    zi = signal.lfilter_zi(b, a) * x[0] if len(x) else np.array([])
    if len(x):
        y, _ = signal.lfilter(b, a, x, zi=zi)
        return y
    return np.array([])


def filtfilt_steady(b, a, x):
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return x.copy()
    return signal.filtfilt(b, a, x)


def savgol_filter(x, window_length, polyorder=2, deriv=0, delta=1.0):
    x = np.asarray(x, dtype=float)
    window_length = max(polyorder + 1, int(window_length))
    if window_length % 2 == 0:
        window_length += 1
    return signal.savgol_filter(x, window_length, polyorder, deriv=deriv, delta=delta)


def fft_spectrum(x, fs=1.0, nfft=None, window="hann"):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.array([]), np.array([])
    nfft = len(x) if nfft is None else int(nfft)
    windows = {"rect": np.ones(len(x)), "hann": np.hanning(len(x)), "hamming": np.hamming(len(x)), "blackman": np.blackman(len(x))}
    w = windows.get(window.lower(), windows["hann"])
    spectrum = np.fft.rfft(x*w, n=nfft)
    freq = np.fft.rfftfreq(nfft, d=1.0/fs)
    return freq, np.abs(spectrum)


def response_features(x, fs=1.0):
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    x = x[finite]
    if len(x) == 0:
        return {"mean": np.nan, "peak": np.nan, "peak_time": np.nan, "area": np.nan, "slope_max": np.nan, "rise_time": np.nan}
    peak_index = int(np.argmax(x))
    baseline = float(np.nanmedian(x[:max(1, len(x)//10)]))
    peak = float(x[peak_index])
    target = baseline + 0.632*(peak-baseline)
    rise_index = next((i for i, value in enumerate(x) if value >= target), peak_index)
    slope = np.diff(x) if len(x) > 1 else np.array([0.0])
    return {
        "mean": float(np.mean(x)), "peak": peak, "peak_time": peak_index/fs,
        "area": float(np.trapezoid(x, dx=1.0/fs)), "slope_max": float(np.max(slope)),
        "rise_time": rise_index/fs,
    }


def estimate_tau(x, fs=1.0, baseline=None):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan
    if baseline is None:
        baseline = float(np.nanmedian(x[:max(1, len(x)//10)]))
    peak = float(np.nanmax(x))
    target = baseline + 0.632*(peak-baseline)
    for i, value in enumerate(x):
        if value >= target:
            return i/fs
    return np.nan
