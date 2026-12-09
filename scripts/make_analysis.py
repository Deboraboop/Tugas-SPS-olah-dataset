from pathlib import Path
import sys
import json
import re
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "datasets"
sys.path.insert(0, str(ROOT / "python"))

from enose_sps.pipeline import beef_analysis, pork_analysis, nh3h2_analysis, explosives_analysis, ob_analysis, fruit_analysis, calibration_analysis, pca_2d
from enose_sps.dsp import firwin_window, butter_filter, fft_spectrum


def add_pca(fig, axes, title, X, y):
    X = np.asarray(X)
    y = np.asarray(y)
    if X.shape[0] < 2:
        axes.text(0.5, 0.5, "Data tidak cukup", ha="center", transform=axes.transAxes)
        axes.set_title(title)
        return
    coords = pca_2d(X, title)
    if coords.shape[0] == 0:
        axes.text(0.5, 0.5, "Data tidak cukup", ha="center", transform=axes.transAxes)
        axes.set_title(title)
        return
    y = np.asarray(y)
    if np.issubdtype(y.dtype, np.number) and len(pd.unique(y)) > 12:
        points = axes.scatter(coords[:, 0], coords[:, 1], c=y, s=18, alpha=0.75, cmap="viridis")
        fig.colorbar(points, ax=axes, label="Konsentrasi")
        axes.set_title(title)
        axes.set_xlabel("PC1")
        axes.set_ylabel("PC2")
        axes.grid(alpha=0.2)
        return
    classes = list(pd.unique(y))
    for label in classes:
        mask = y == label
        axes.scatter(coords[mask, 0], coords[mask, 1], s=18, label=str(label), alpha=0.75)
    axes.set_title(title)
    axes.set_xlabel("PC1")
    axes.set_ylabel("PC2")
    axes.grid(alpha=0.2)
    axes.legend(fontsize=7)


def plot_nh3_welch_panel(ax, nh3):
    """Welch PSD NH3/H2 pada sumbu ternormalisasi cycles/sample."""
    # Tidak ada interval sampling waktu fisik pada dataset NH3/H2.
    # fs=1.0 di sini hanya satu unit indeks sampel per sampel, bukan 1 Hz.
    normalized_sample_rate = 1.0
    for label_value, label in ((1, "Label 1 (konsentrasi rendah)"), (35, "Label 35 (konsentrasi tinggi)")):
        x = pd.to_numeric(
            nh3.loc[nh3["Label"].eq(label_value), "feature 1"],
            errors="coerce",
        ).to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if len(x) < 2:
            raise ValueError(f"NH3/H2: data feature 1 tidak cukup untuk Label={label_value}")
        f_cycles_per_sample, pxx = signal.welch(
            x,
            fs=normalized_sample_rate,
            nperseg=min(256, len(x)),
            detrend="constant",
            scaling="density",
        )
        ax.semilogy(f_cycles_per_sample, pxx, label=label)

    ax.set_title("NH3/H2: Welch PSD feature 1 (sumbu sampel)")
    ax.set_xlabel("Frekuensi ternormalisasi (cycles/sample)")
    ax.set_ylabel("PSD (unit respons² per (cycles/sample))")
    ax.set_xlim(0.0, 0.5)
    ax.text(
        0.02, 0.03,
        "Tidak ada interval waktu fisik; bukan Hz",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)


def calibration_invalid_fraction():
    folder = DATA_ROOT / "Calibration chemicals selection for electronic noses based on Silhouette coefficient" / "data" / "dataset"
    files = list(folder.rglob("*.txt"))
    saturation_count = 0
    numeric_count = 0
    consecutive_same = 0
    previous = None
    sampled = 0
    for path in files:
        numeric_rows = []
        with path.open("r", errors="ignore") as handle:
            for line in handle:
                numbers = re.findall(r"(?<![A-Za-z])[-+]?(?:\d+\.\d*|\d*\.\d+|\d+)", line)
                try:
                    row = np.asarray([float(v) for v in numbers[:46]], dtype=float)
                except ValueError:
                    continue
                if len(row) == 46:
                    numeric_rows.append(row)
        if not numeric_rows:
            continue
        data = np.asarray(numeric_rows)
        saturation_count += int((data == -5000).sum())
        numeric_count += data.size
        for row in data:
            if previous is not None:
                consecutive_same += int(np.array_equal(row, previous))
            previous = row
            sampled += 1
    return {
        "files": len(files), "numeric_values": numeric_count,
        "long_saturation_minus5000": saturation_count,
        "consecutive_identical_rows": consecutive_same,
    }


def polymer_onset_analysis(figures):
    path = DATA_ROOT / "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation" / "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation.xlsx"
    raw = pd.read_excel(path, sheet_name="Raw Data").apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    valid_rows = np.isfinite(raw).any(axis=1)
    signal_mean = np.nanmean(raw[valid_rows], axis=1)
    signal_mean = signal_mean[np.isfinite(signal_mean)]
    derivative = signal.savgol_filter(signal_mean, 21, 2, deriv=1, delta=30)
    median = float(np.median(derivative))
    mad = float(1.4826 * np.median(np.abs(derivative - median)))
    scale = mad if mad > np.finfo(float).eps else float(np.std(derivative))
    cycle_length = 80
    results = []

    template = signal_mean[:min(cycle_length, len(signal_mean))]
    template = template - np.mean(template)
    template_norm = np.linalg.norm(template)
    normalized_signal = signal_mean - np.mean(signal_mean)
    corr = signal.correlate(normalized_signal, template, mode="valid", method="fft")
    local_energy = np.sqrt(np.maximum(signal.convolve(normalized_signal ** 2, np.ones(len(template)), mode="valid"), 0))
    normalized_corr = corr / np.maximum(template_norm * local_energy, np.finfo(float).eps)

    best_phase = 0
    best_hits = -1
    tolerance = 10
    phase_peaks = signal.find_peaks(np.abs(derivative), height=3 * scale, distance=10)[0]
    for phase in range(cycle_length):
        centers = np.arange(phase, len(derivative), cycle_length)
        hits = sum(np.any(np.abs(phase_peaks - center) <= tolerance) for center in centers)
        if hits > best_hits:
            best_phase, best_hits = phase, hits

    for multiplier in (3, 6):
        peaks, _ = signal.find_peaks(
            np.abs(derivative), height=multiplier * scale, distance=10,
        )
        centers = np.arange(best_phase, len(derivative), cycle_length)
        matched = set()
        true_positive = 0
        for center in centers:
            nearby = peaks[np.abs(peaks - center) <= tolerance]
            if len(nearby):
                chosen = int(nearby[np.argmin(np.abs(nearby - center))])
                if chosen not in matched:
                    matched.add(chosen)
                    true_positive += 1
        results.append({
            "threshold_mad": multiplier,
            "cycle_length_samples": cycle_length,
            "cycle_phase_samples": int(best_phase),
            "expected_cycles": int(len(centers)),
            "detected_cycles": int(true_positive),
            "missed_cycles": int(len(centers) - true_positive),
            "false_onsets": int(len(peaks) - len(matched)),
            "template_correlation_peak": float(np.max(normalized_corr)) if len(normalized_corr) else np.nan,
            "template_correlation_median": float(np.median(normalized_corr)) if len(normalized_corr) else np.nan,
        })

    pd.DataFrame(results).to_csv(ROOT / "outputs" / "polymer_onset_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(12, 4))
    time_hours = np.arange(len(signal_mean)) * 30 / 3600
    ax.plot(time_hours, derivative, linewidth=0.8, label="Turunan Savitzky-Golay")
    ax.axhline(3 * scale, color="tab:orange", linestyle="--", label="Ambang 3×MAD")
    ax.axhline(-3 * scale, color="tab:orange", linestyle="--")
    ax.axhline(6 * scale, color="tab:red", linestyle=":", label="Ambang 6×MAD")
    ax.axhline(-6 * scale, color="tab:red", linestyle=":")
    ax.set_title("Polymer: deteksi onset dan ambang robust")
    ax.set_xlabel("Waktu (jam)")
    ax.set_ylabel("Perubahan sinyal per detik")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "polymer_onset_detection.png", dpi=160)
    plt.close(fig)


def main():
    output = ROOT / "outputs"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    analysers = [("beef", beef_analysis), ("pork", pork_analysis), ("nh3h2", nh3h2_analysis),
                 ("explosives", explosives_analysis), ("ob", ob_analysis), ("fruit", fruit_analysis),
                 ("calibration", calibration_analysis)]
    all_results = []
    model_data = {}
    for key, analyser in analysers:
        try:
            result = analyser(DATA_ROOT)
            all_results.extend(result[0])
            model_data[key] = result[1:]
        except Exception as exc:
            all_results.append({"dataset": key, "status":"error", "error":type(exc).__name__ + ": " + str(exc)})

    pd.DataFrame(all_results).to_csv(output / "model_results.csv", index=False)
    (output / "model_results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    explosive_rows = [row for row in all_results if row.get("dataset") == "explosives" and "accuracy_mean" in row]
    if explosive_rows:
        comparison = pd.DataFrame(explosive_rows)
        pivot = comparison.pivot(index="features", columns="model", values="accuracy_mean")
        errors = comparison.pivot(index="features", columns="model", values="accuracy_std")
        ax = pivot.plot(kind="bar", yerr=errors, capsize=4, figsize=(8, 4))
        ax.set_title("Explosives: validasi fitur domain waktu vs DFT")
        ax.set_xlabel("Representasi fitur")
        ax.set_ylabel("Akurasi stratified 5-fold")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(title="Model")
        ax.figure.tight_layout()
        ax.figure.savefig(figures / "explosives_time_vs_dft.png", dpi=160)
        plt.close(ax.figure)

    interpretations = {
        "pork": "Zero padding memperhalus grid tampilan FFT, tetapi resolusi fisik tetap ditentukan durasi rekaman. Jendela Hann/Hamming/Blackman menurunkan kebocoran sidelobe dengan memperlebar mainlobe dibanding rectangular.",
        "nh3h2": "Welch membandingkan distribusi daya respons pada sumbu indeks sampel. Karena dataset tidak menyediakan interval sampling waktu fisik, frekuensi dilaporkan sebagai cycles/sample (ternormalisasi), bukan Hz; puncak spektrum tidak boleh ditafsirkan sebagai frekuensi temporal atau komponen kimia tertentu.",
        "ob": "DFT dihitung sepanjang 15 titik respons pada kenaikan tegangan pemanas 0,2 V. Sumbu spektrum dinyatakan sebagai cycles/V; ini adalah variasi respons sepanjang sweep tegangan, bukan frekuensi terhadap waktu dan bukan Hz.",
        "explosives": "DFT merangkum energi transien menurut frekuensi, sedangkan empat statistik waktu mempertahankan level dan kemiringan respons. Akurasi silang pada grafik menunjukkan apakah representasi frekuensi membantu.",
        "polymer": "Pita periodik pada STFT seharusnya berada di sekitar 1.5 siklus/jam untuk paparan 40 menit; drift lambat muncul dekat frekuensi nol dan tidak otomatis dibuang.",
        "calibration": "Puncak sempit dapat menunjukkan perubahan berulang atau sample-and-hold; nilai saturasi -5000 dikeluarkan dari estimasi PSD, bukan dianggap respons sensor.",
        "fruit": "FFT hanya dilakukan sesudah nilai diinterpolasi ke grid waktu seragam berdasarkan timestamp. Interpolasi tidak menambah informasi temporal dan membatasi interpretasi pada rentang sampling asli.",
        "beef": "MA panjang menekan frekuensi tinggi lebih kuat tetapi menghaluskan tepi langkah; Gaussian memiliki roll-off halus dan mengurangi ripple yang muncul pada kernel rectangular.",
    }
    (figures / "spectrum_interpretations.json").write_text(
        json.dumps(interpretations, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    fig, axes = plt.subplots(2, 4, figsize=(19, 9))
    for ax, key in zip(axes.ravel(), ("beef", "pork", "explosives", "ob", "fruit", "nh3h2", "calibration")):
        if key not in model_data:
            ax.text(0.5, 0.5, "Tidak tersedia", ha="center", transform=ax.transAxes)
            ax.set_title(key)
            continue
        parts = model_data[key]
        X, y = parts[0], parts[1]
        add_pca(fig, ax, key, X, y)
    axes.ravel()[-1].set_axis_off()
    axes.ravel()[-1].text(
        0.5, 0.5,
        "Polymer: rekaman tunggal tanpa label klasifikasi\n"
        "Analisis onset/periodisitas ada pada polymer_onset_detection.png",
        ha="center", va="center", wrap=True, transform=axes.ravel()[-1].transAxes,
    )
    fig.tight_layout()
    fig.savefig(figures / "pca_8dataset.png", dpi=160)
    plt.close(fig)

    polymer_onset_analysis(figures)

    fig, axes = plt.subplots(3, 2, figsize=(12, 11))

    pork_dir = DATA_ROOT / "The dataset for pork adulteration from electronic nose system" / "Data_Pork_Adulteration"
    pork_path = next(pork_dir.glob("*.csv"))
    pork = pd.read_csv(pork_path, header=None).iloc[:, :8].to_numpy(dtype=float)
    channel = pork[:, 0]
    freq, mag = fft_spectrum(channel, fs=0.5, nfft=512, window="hann")
    axes[0,0].plot(freq, 20*np.log10(np.maximum(mag, 1e-12)))
    axes[0,0].set_title("Pork: FFT kanal 1 (Hann)")
    axes[0,0].set_xlabel("Frekuensi (Hz)"); axes[0,0].set_ylabel("Magnitudo (dB)")
    axes[0,0].grid(alpha=0.2)

    nh3 = pd.read_csv(DATA_ROOT / "NH3H2 Gas mixture dataset for Electronic Nose system" / "Private Dataset mix NH3H2.csv")
    plot_nh3_welch_panel(axes[0,1], nh3)

    b = firwin_window(31, 0.1, fs=1.0, window="hamming", pass_zero="lowpass")
    w, h = signal.freqz(b, worN=1024, fs=1.0)
    axes[1,0].plot(w, 20*np.log10(np.maximum(np.abs(h), 1e-12)))
    axes[1,0].set_title("FIR Hamming: respons magnitudo")
    axes[1,0].set_xlabel("Frekuensi (Hz)"); axes[1,0].set_ylabel("dB")
    axes[1,0].grid(alpha=0.2)

    ba, aa = butter_filter(4, 0.1, fs=1.0, btype="lowpass")
    w, h = signal.freqz(ba, aa, worN=1024, fs=1.0)
    axes[1,1].plot(w, 20*np.log10(np.maximum(np.abs(h), 1e-12)))
    axes[1,1].set_title("Butterworth IIR orde 4")
    axes[1,1].set_xlabel("Frekuensi (Hz)"); axes[1,1].set_ylabel("dB")
    axes[1,1].grid(alpha=0.2)

    polymer_path = DATA_ROOT / "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation" / "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation.xlsx"
    polymer = pd.read_excel(polymer_path, sheet_name="Raw Data").apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    polymer = polymer[np.isfinite(polymer).any(axis=1)]
    polymer_mean = np.nanmean(polymer, axis=1)
    f, t, z = signal.stft(polymer_mean[np.isfinite(polymer_mean)], fs=1/30.0, nperseg=128, noverlap=64)
    axes[2,0].pcolormesh(t/3600.0, f*3600.0, 20*np.log10(np.maximum(np.abs(z), 1e-12)), shading="gouraud")
    axes[2,0].set_title("Polymer: STFT sinyal rata-rata")
    axes[2,0].set_xlabel("Waktu (jam)"); axes[2,0].set_ylabel("Frekuensi (siklus/jam)")

    calibration_folder = DATA_ROOT / "Calibration chemicals selection for the Silhouette coefficient"
    calibration_folder = DATA_ROOT / "Calibration chemicals selection for electronic noses based on Silhouette coefficient" / "data" / "dataset"
    calibration_file = next(calibration_folder.rglob("*.txt"))
    rows = []
    with calibration_file.open("r", errors="ignore") as handle:
        for line in handle:
            nums = re.findall(r"(?<![A-Za-z])[-+]?(?:\d+\.\d*|\d*\.\d+|\d+)", line)
            try:
                row = np.asarray([float(v) for v in nums[:46]], dtype=float)
            except ValueError:
                continue
            if len(row) == 46:
                rows.append(row)
    calibration_data = np.asarray(rows)
    calibration_channel = calibration_data[:, 20] if calibration_data.size else np.array([0.0])
    calibration_channel = calibration_channel[calibration_channel > -5000]
    f, pxx = signal.welch(calibration_channel, fs=1.0, nperseg=min(256, len(calibration_channel)))
    axes[2,1].semilogy(f, pxx)
    axes[2,1].set_title("Calibration: Welch PSD kanal 20")
    axes[2,1].set_xlabel("Frekuensi (Hz)"); axes[2,1].set_ylabel("PSD")
    axes[2,1].grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(figures / "frequency_analysis.png", dpi=160)
    plt.close(fig)

    calibration = calibration_invalid_fraction()
    (output / "calibration_integrity.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    print(pd.DataFrame(all_results).to_string(index=False))
    print("calibration", calibration)


if __name__ == "__main__":
    main()
