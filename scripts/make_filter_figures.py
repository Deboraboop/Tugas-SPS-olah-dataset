from pathlib import Path
import sys
import re
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
sys.path.insert(0, str(ROOT / "python"))
from enose_sps.dsp import (
    convolve_direct, gaussian_kernel, moving_average, savgol_filter,
    median_filter, hampel_filter, butter_filter, lfilter_steady, filtfilt_steady,
)

OUT = ROOT / "outputs" / "figures" / "filters"
OUT.mkdir(parents=True, exist_ok=True)


def save_pair(name, x, alt1, alt2, title, label1, label2, justification):
    x = np.asarray(x, dtype=float).ravel()
    alt1 = np.asarray(alt1, dtype=float).ravel()
    alt2 = np.asarray(alt2, dtype=float).ravel()
    n = min(len(x), len(alt1), len(alt2), 500)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(x[:n], label="Mentah", linewidth=1.2, alpha=0.55)
    ax.plot(alt1[:n], label=label1, linewidth=1.5)
    ax.plot(alt2[:n], label=label2, linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel("Sampel")
    ax.set_ylabel("Nilai sensor")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_before_after.png", dpi=160)
    plt.close(fig)
    return justification


def filter_finite_runs(x, function):
    x = np.asarray(x, dtype=float)
    output = np.full(x.shape, np.nan, dtype=float)
    valid = np.isfinite(x)
    edges = np.diff(np.r_[False, valid, False].astype(int))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        run = x[start:stop]
        if len(run) >= 3:
            output[start:stop] = function(run)
        else:
            output[start:stop] = run
    return output


def smooth_savgol(run):
    window = min(11, len(run))
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return np.asarray(run, dtype=float).copy()
    return savgol_filter(run, window, min(2, window - 1))


def load_beef_representative_channel(path):
    """Load a named MOS channel and its real minute axis from Beef workbook."""
    excel = pd.ExcelFile(path)
    preferred_sheet = "1.Inside-Outside"
    if preferred_sheet in excel.sheet_names:
        sheet_name = preferred_sheet
    else:
        candidates = [
            name for name in excel.sheet_names
            if "inside" in name.lower() and "outside" in name.lower()
        ]
        sheet_name = candidates[0] if candidates else excel.sheet_names[0]

    frame = pd.read_excel(path, sheet_name=sheet_name)
    minute_col = next(
        (col for col in frame.columns if str(col).strip().lower() == "minute"),
        None,
    )
    if minute_col is None:
        raise ValueError("Kolom Minute tidak ditemukan pada workbook Beef")

    sensor_cols = [
        col for col in frame.columns
        if re.search(r"MQ\s*[-_]?\s*\d+", str(col), flags=re.IGNORECASE)
    ]
    if not sensor_cols:
        raise ValueError(
            "Kolom kanal Beef tidak dikenali: tidak ditemukan nama kanal MQ. "
            "Pemilihan kolom numerik pertama sengaja tidak digunakan agar metadata/ID "
            "tidak keliru diplot sebagai sinyal."
        )
    sensor_cols.sort(
        key=lambda col: int(re.search(r"\d+", str(col)).group())
    )
    sensor_col = sensor_cols[0]

    time_min = pd.to_numeric(frame[minute_col], errors="coerce").to_numpy(dtype=float)
    raw = pd.to_numeric(frame[sensor_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(time_min) & np.isfinite(raw)
    if valid.sum() < 3:
        raise ValueError(f"Kanal Beef {sensor_col} memiliki kurang dari 3 sampel valid")
    return time_min[valid], raw[valid], str(sensor_col), sheet_name


def save_beef_filter_comparison(time_min, raw, sensor_name):
    """Plot respons mentah vs MA(15), MA(61), dan Gaussian secara bersamaan."""
    ma15 = filter_finite_runs(raw, lambda run: moving_average(run, 15))
    ma61 = filter_finite_runs(raw, lambda run: moving_average(run, 61))
    gaussian = filter_finite_runs(
        raw, lambda run: convolve_direct(run, gaussian_kernel(4), mode="same")
    )

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(time_min, raw, label="Mentah", linewidth=0.9, alpha=0.45)
    ax.plot(time_min, ma15, label="Moving Average M=15", linewidth=1.25)
    ax.plot(time_min, ma61, label="Moving Average M=61", linewidth=1.4)
    ax.plot(time_min, gaussian, label="Gaussian σ=4", linewidth=1.25)
    ax.set_title(f"Beef: perbandingan filter pada kanal {sensor_name}")
    ax.set_xlabel("Waktu (menit)")
    ax.set_ylabel("Respons sensor (unit dataset)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "beef_before_after.png", dpi=160)
    plt.close(fig)

    return (
        f"Perbandingan Beef memakai kanal {sensor_name}: MA(15), MA(61), dan "
        "Gaussian σ=4 ditampilkan bersama sinyal mentah. MA(15) memberi penghalusan "
        "lebih ringan dan lebih menjaga perubahan lokal; MA(61) menekan variasi "
        "frekuensi tinggi lebih kuat tetapi berisiko meratakan tepi/langkah; Gaussian "
        "σ=4 memberi penghalusan berbobot dengan roll-off lebih halus. Pilihan terbaik "
        "ditentukan dari bentuk sinyal dan bukan diasumsikan meningkatkan akurasi."
    )


def save_beef_kernel_spectrum():
    kernels = {
        "MA M=15": np.ones(15) / 15,
        "MA M=61": np.ones(61) / 61,
        "Gaussian sigma=4": gaussian_kernel(4),
    }
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, kernel in kernels.items():
        frequency, response = signal.freqz(kernel, worN=4096)
        ax.plot(frequency / (2 * np.pi), 20 * np.log10(np.maximum(np.abs(response), 1e-12)), label=label)
    ax.set_title("Beef: respons magnitudo kernel")
    ax.set_xlabel("Frekuensi ternormalisasi (siklus/sampel)")
    ax.set_ylabel("Magnitudo (dB)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "beef_kernel_spectra.png", dpi=160)
    plt.close(fig)


def main():
    captions = {}

    beef = DATA / "Dataset for electronic nose from various beef cuts" / "e-nose_dataset_12_beef_cuts.xlsx"
    time_min, x, sensor_name, sheet_name = load_beef_representative_channel(beef)
    captions["beef"] = save_beef_filter_comparison(time_min, x, sensor_name)
    save_beef_kernel_spectrum()

    pork_dir = DATA / "The dataset for pork adulteration from electronic nose system" / "Data_Pork_Adulteration"
    pork = pd.read_csv(next(pork_dir.glob("*.csv")), header=None).to_numpy(dtype=float)
    x = pork[:, 0]
    captions["pork"] = save_pair("pork", x, x, savgol_filter(x, 11, 2),
        "Pork: tanpa filter vs SG(11,2)", "Tanpa filter", "SG(11,2)",
        "SG(11,2) halus tanpa menghapus tangga kuantisasi secara berlebihan sehingga kuantisasi kasar tetap dapat dibedakan.")

    nh3 = pd.read_csv(DATA / "NH3H2 Gas mixture dataset for Electronic Nose system" / "Private Dataset mix NH3H2.csv")
    x = nh3.loc[nh3["Label"].eq(35), "feature 1"].to_numpy(dtype=float)
    captions["nh3h2"] = save_pair("nh3h2", x, savgol_filter(x, 21, 2), signal.medfilt(x, kernel_size=21),
        "NH3/H2: SG(21,2) vs median", "SG(21,2)", "Median 21", 
        "SG mempertahankan bentuk pulsa campuran secara lebih kontinu, sedangkan median lebih agresif terhadap lonjakan pendek.")

    explosives = DATA / "Mixed explosives dataset" / "mixed_explosives_dataset"
    with h5py.File(explosives / "sensors_data_augmented.h5", "r") as handle:
        x = handle["dataset_1"][0, 0, :]
    b, a = butter_filter(4, 0.1, fs=1.0)
    causal = lfilter_steady(b, a, x)
    zero_phase = filtfilt_steady(b, a, x)
    captions["explosives"] = save_pair("explosives", x, causal, zero_phase,
        "Explosives: Butterworth kausal vs filtfilt", "IIR kausal", "IIR filtfilt",
        "filtfilt dipilih untuk fitur waktu karena respons transien dipertahankan tanpa geseran fasa IIR kausal.")

    polymer = DATA / "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation" / "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation.xlsx"
    frame = pd.read_excel(polymer, sheet_name="Raw Data").apply(pd.to_numeric, errors="coerce")
    x = frame.mean(axis=1).to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    captions["polymer"] = save_pair("polymer", x, savgol_filter(x, 11, 2, deriv=1, delta=30),
        np.gradient(x, 30),
        "Polymer: turunan SG vs beda pusat", "SG derivative", "Central difference",
        "Turunan SG mengurangi amplifikasi derau pada onset, sedangkan beda pusat langsung bereaksi tetapi lebih bising.")

    ob = DATA / "Staircase thermal modulation artificial OB dataset"
    ob_data = pd.read_excel(ob / "data.xlsx").to_numpy(dtype=float)
    x = ob_data[0, :15]
    voltage = np.arange(len(x), dtype=float) * 0.2
    captions["ob"] = save_pair("ob", x,
        savgol_filter(x, 5, 2, deriv=1, delta=0.2),
        np.gradient(x, voltage),
        "OB: turunan SG vs beda pusat pada sumbu tegangan",
        "Turunan SG", "Beda pusat",
        "Turunan SG meredam derau pada deret pendek; beda pusat menjadi pembanding langsung. Keduanya dihitung terhadap kenaikan tegangan 0,2 V, bukan indeks sampel.")

    calibration = DATA / "Calibration chemicals selection for electronic noses based on Silhouette coefficient" / "data" / "dataset"
    file = next(calibration.rglob("*.txt"))
    rows = []
    for line in file.read_text(errors="ignore").splitlines():
        fields = line.split()
        if "P13" not in fields:
            continue
        vals = []
        for field in fields[fields.index("P13")+1:]:
            try:
                vals.append(float(field))
            except ValueError:
                continue
            if len(vals) == 46:
                break
        if len(vals) == 46:
            rows.append(vals)
    x = np.asarray(rows, dtype=float)[:, 10]
    x = np.where(x == -5000, np.nan, x)
    captions["calibration"] = save_pair(
        "calibration", x,
        filter_finite_runs(x, lambda run: hampel_filter(run, 9, 3.0)),
        filter_finite_runs(x, smooth_savgol),
        "Calibration: Hampel vs SG pada data valid",
        "Hampel", "SG(11,2)",
        "Hampel menekan dropout impulsif; SG meredam derau halus. Saturasi -5000 dipertahankan sebagai celah tidak valid, tidak diinterpolasi atau difilter.")

    fruit_folder = DATA / "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables" / "Dataset"
    fruit_file = next(fruit_folder.rglob("mq4-gas-*.csv"))
    frame = pd.read_csv(fruit_file)
    frame["time"] = pd.to_datetime(frame["created_at"], utc=True, errors="coerce")
    frame["sensor_value"] = frame["value"].astype(str).str.split(":").str[-1].astype(float)
    frame = frame.dropna(subset=["time", "sensor_value"]).sort_values("time")
    frame = frame.drop_duplicates("time")
    seconds = (frame["time"] - frame["time"].iloc[0]).dt.total_seconds().to_numpy()
    x = frame["sensor_value"].to_numpy(dtype=float)
    nout = len(x)
    uniform_time = np.linspace(seconds[0], seconds[-1], nout)
    x_uniform = np.interp(uniform_time, seconds, x)
    captions["fruit"] = save_pair("fruit", x_uniform, x_uniform, median_filter(x_uniform, 9),
        "Fruit: resampling sebelum median", "Resampled", "Median 9",
        "Resampling dilakukan sebelum FFT; median digunakan sebagai alternatif untuk lonjakan tanpa mengubah urutan sesi.")

    (OUT / "justifications.txt").write_text("\n\n".join(f"{k}: {v}" for k, v in captions.items()), encoding="utf-8")

    # Explosives magnitudo, fasa, group delay, and causal/zero-phase peak shift.
    b, a = butter_filter(4, 0.1, fs=1.0)
    w, h = signal.freqz(b, a, worN=4096, fs=1.0)
    wgd, gd = signal.group_delay((b, a), w=4096)
    fig, axes = plt.subplots(3, 1, figsize=(9, 9))
    axes[0].plot(w, 20*np.log10(np.maximum(abs(h), 1e-12)))
    axes[0].set_title("Explosives: Butterworth orde 4 - magnitudo"); axes[0].set_ylabel("dB"); axes[0].grid(alpha=0.2)
    axes[1].plot(w, np.unwrap(np.angle(h))); axes[1].set_title("Fasa"); axes[1].set_ylabel("rad"); axes[1].grid(alpha=0.2)
    axes[2].plot(wgd, gd); axes[2].set_title("Group delay"); axes[2].set_xlabel("Frekuensi (Hz)"); axes[2].set_ylabel("Sampel"); axes[2].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "explosives_frequency_response.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
