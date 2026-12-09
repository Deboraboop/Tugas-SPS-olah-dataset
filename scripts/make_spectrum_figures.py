from pathlib import Path
import sys
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
OUT = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def window_spectrum(x, fs, nfft, name):
    windows = {
        "Rect": np.ones(len(x)),
        "Hann": np.hanning(len(x)),
        "Hamming": np.hamming(len(x)),
        "Blackman": np.blackman(len(x)),
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    for window_name, window in windows.items():
        spectrum = np.abs(np.fft.rfft((x-x.mean())*window, n=nfft))
        freq = np.fft.rfftfreq(nfft, d=1/fs)
        ax.plot(freq, 20*np.log10(np.maximum(spectrum, 1e-12)), label=window_name)
    ax.set_title(name)
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Magnitudo (dB)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / f"{name.lower().replace(' ', '_').replace('/','_')}.png", dpi=160)
    plt.close(fig)


def ob_voltage_dft():
    """DFT satu kanal OB sepanjang sweep tegangan pemanas, bukan waktu."""
    ob_file = DATA / "Staircase thermal modulation artificial OB dataset" / "data.xlsx"
    if not ob_file.exists():
        raise FileNotFoundError(f"File data OB tidak ditemukan: {ob_file}")

    # File berisi 30 kanal x 15 titik tegangan per rekaman.
    # Gunakan baris rekaman pertama dan kanal pertama secara eksplisit.
    frame = pd.read_excel(ob_file)
    if frame.shape[1] < 450:
        raise ValueError(
            f"Data OB diharapkan memiliki 450 kolom (30 kanal x 15 titik), "
            f"ditemukan {frame.shape[1]}"
        )
    values = pd.to_numeric(frame.iloc[0, :15], errors="coerce").to_numpy(dtype=float)
    if len(values) != 15 or not np.isfinite(values).all():
        raise ValueError("15 titik kanal OB pertama tidak seluruhnya numerik/valid")

    voltage_step_v = 0.2
    relative_voltage_v = np.arange(len(values), dtype=float) * voltage_step_v
    centered = values - np.mean(values)

    # Karena titik diambil tiap 0,2 V, sumbu DFT berunit cycles/V.
    # Ini bukan Hz: tegangan pemanas bukan variabel waktu.
    spectrum = np.abs(np.fft.rfft(centered))
    freq_cycles_per_volt = np.fft.rfftfreq(len(centered), d=voltage_step_v)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(relative_voltage_v, values, marker="o", linewidth=1.2)
    axes[0].set_title("OB: respons kanal 1 sepanjang sweep tegangan")
    axes[0].set_xlabel("Perubahan tegangan pemanas dari titik awal, ΔV (V)")
    axes[0].set_ylabel("Respons sensor (unit dataset)")
    axes[0].grid(alpha=0.2)

    axes[1].stem(freq_cycles_per_volt, spectrum, basefmt=" ")
    axes[1].set_title("OB: DFT pada sumbu tegangan pemanas")
    axes[1].set_xlabel("Frekuensi pada sumbu tegangan (cycles/V)")
    axes[1].set_ylabel("Magnitudo DFT (unit sensor)")
    axes[1].grid(alpha=0.2)
    axes[1].text(
        0.03, 0.97,
        "15 titik; ΔV = 0,2 V\nBukan frekuensi temporal (Hz)",
        transform=axes[1].transAxes,
        ha="left", va="top", fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
    )

    fig.suptitle("OB / Staircase thermal: analisis DFT non-waktu", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "ob_voltage_dft.png", dpi=160)
    plt.close(fig)


def main():
    pork_dir = DATA / "The dataset for pork adulteration from electronic nose system" / "Data_Pork_Adulteration"
    pork = pd.read_csv(next(pork_dir.glob("*.csv")), header=None).iloc[:, 0].to_numpy(dtype=float)
    window_spectrum(pork, fs=0.5, nfft=len(pork), name="Pork FFT rect_Hann_Hamming_Blackman")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for nfft, label in ((len(pork), "Tanpa zero padding"), (1024, "Zero padding 1024")):
        freq = np.fft.rfftfreq(nfft, d=1/0.5)
        spectrum = np.abs(np.fft.rfft((pork-pork.mean())*np.hanning(len(pork)), n=nfft))
        axes[0].plot(freq, 20*np.log10(np.maximum(spectrum, 1e-12)), label=label)
    axes[0].set_title("Pork: zero padding hanya memperhalus tampilan")
    axes[0].set_xlabel("Frekuensi (Hz)"); axes[0].set_ylabel("Magnitudo (dB)")
    axes[0].legend(); axes[0].grid(alpha=0.2)
    dx = 0.5/len(pork)
    axes[1].text(0.05, 0.75, f"Resolusi asli: Δf = 1/T = {dx:.6f} Hz", transform=axes[1].transAxes)
    axes[1].text(0.05, 0.55, "Zero padding 1024 tidak mengubah resolusi asli.", transform=axes[1].transAxes)
    axes[1].text(0.05, 0.35, "Ia hanya memperhalus sampel tampilan spektrum.", transform=axes[1].transAxes)
    axes[1].set_axis_off()
    fig.tight_layout()
    fig.savefig(OUT / "pork_zero_padding.png", dpi=160)
    plt.close(fig)

    fruit_folder = DATA / "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables" / "Dataset"
    fruit_file = next(fruit_folder.rglob("mq4-gas-*.csv"))
    frame = pd.read_csv(fruit_file)
    frame["time"] = pd.to_datetime(frame["created_at"], utc=True, errors="coerce")
    frame["sensor_value"] = frame["value"].astype(str).str.split(":").str[-1].astype(float)
    frame = frame.dropna(subset=["time", "sensor_value"]).sort_values("time").drop_duplicates("time")
    original_t = (frame["time"] - frame["time"].iloc[0]).dt.total_seconds().to_numpy()
    uneven = frame["sensor_value"].to_numpy(dtype=float)
    uniform_t = np.linspace(original_t[0], original_t[-1], 512)
    uniform = np.interp(uniform_t, original_t, uneven)

    fig, ax = plt.subplots(figsize=(9, 4))
    sample_rate = 1.0 / (uniform_t[1] - uniform_t[0])
    freq = np.fft.rfftfreq(len(uniform), d=1 / sample_rate)
    spectrum = np.abs(np.fft.rfft(uniform-uniform.mean()))
    ax.plot(freq, 20*np.log10(np.maximum(spectrum, 1e-12)))
    ax.set_title("Fruit: FFT setelah interpolasi ulang")
    ax.set_xlabel("Frekuensi (Hz, waktu diseragamkan dari timestamp)")
    ax.set_ylabel("Magnitudo (dB)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "fruit_resampled_fft.png", dpi=160)
    plt.close(fig)

    ob_voltage_dft()


if __name__ == "__main__":
    main()
