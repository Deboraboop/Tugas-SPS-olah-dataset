import sys
from pathlib import Path
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from enose_sps.dsp import moving_average, estimate_tau, convolve_direct, firwin_window, butter_filter, lfilter_steady, filtfilt_steady, savgol_filter, fft_spectrum
from enose_sps.loaders import DATASET_METADATA, audit_calibration_file, read_calibration_records
from enose_sps.pipeline import chance_accuracy


def test_moving_average_known_output():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(moving_average(x, 3), [1.0, 2.0, 3.0, 7.0/3.0], rtol=1e-12, atol=1e-12)


def test_direct_convolution_against_manual_result():
    np.testing.assert_allclose(convolve_direct([1,2,3], [1,1,1], mode="valid"), [6.0], rtol=1e-12, atol=1e-12)


def test_estimate_tau_step_response():
    x = np.array([0.0, 0.0, 1.0, 1.0])
    assert np.isclose(estimate_tau(x, fs=10.0), 0.2)


def test_fir_and_iir_output_lengths():
    fir = firwin_window(31, 0.2, fs=1.0)
    b, a = butter_filter(4, 0.2, fs=1.0)
    x = np.linspace(0.0, 1.0, 500)
    assert fir.shape == (31,) and b.shape == (5,) and a.shape == (5,)
    assert lfilter_steady(b, a, x).shape == x.shape
    assert filtfilt_steady(b, a, x).shape == x.shape


def test_savgol_and_fft_shapes():
    x = np.sin(2*np.pi*np.linspace(0.0, 1.0, 200))
    assert savgol_filter(x, 11, 2).shape == x.shape
    freq, magnitude = fft_spectrum(x, fs=200.0, nfft=512, window="hann")
    assert freq.shape == magnitude.shape and freq[-1] <= 100.0


def test_dataset_inventory_sampling_metadata():
    assert len(DATASET_METADATA) == 8
    assert DATASET_METADATA["pork"]["fs_hz"] == 0.5
    assert DATASET_METADATA["ob"]["sample_axis"] == "tegangan pemanas (V)"
    assert DATASET_METADATA["fruit"]["fs_hz"] is None


def test_chance_baseline_matches_class_priors():
    assert np.isclose(chance_accuracy(["a", "a", "b", "b"]), 0.5)
    assert np.isclose(chance_accuracy(["a", "a", "a", "b"]), 0.625)


def test_calibration_audit_counts_all_sensor_markers_and_uses_rate_threshold():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "calibration.txt"
        normal = " ".join(["1"] * 46)
        saturated = " ".join(["-5000"] + ["1"] * 45)
        rows = []
        for _ in range(50):
            rows.extend([f"1 2 2022/1/1 12:00:00 P13 {normal}", f"1 2 2022/1/1 12:00:00 P15 {normal}"])
        rows.append(f"1 2 2022/1/1 12:00:00 P15 {saturated}")
        path.write_text("\n".join(rows), encoding="utf-8")

        records = read_calibration_records(path)
        audit = audit_calibration_file(path)

    assert len(records) == 101
    assert audit["numeric_values"] == 101 * 46
    assert audit["saturation_values"] == 1
    assert audit["invalid"] is False


def test_calibration_file_is_invalid_above_one_percent_saturation():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "calibration.txt"
        saturated = " ".join(["-5000"] * 46)
        normal = " ".join(["1"] * 46)
        rows = [f"1 2 2022/1/1 12:00:00 P13 {saturated}"]
        rows.extend(f"1 2 2022/1/1 12:00:00 P15 {normal}" for _ in range(99))
        path.write_text("\n".join(rows), encoding="utf-8")

        exact_threshold = audit_calibration_file(path)
        rows[1] = f"1 2 2022/1/1 12:00:00 P15 {saturated}"
        path.write_text("\n".join(rows), encoding="utf-8")
        above_threshold = audit_calibration_file(path)

    assert exact_threshold["saturation_fraction"] == 0.01
    assert exact_threshold["invalid"] is False
    assert above_threshold["saturation_fraction"] == 0.02
    assert above_threshold["invalid"] is True
