import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from enose_sps.dsp import moving_average, median_filter, estimate_tau


import subprocess

ROOT = Path(__file__).resolve().parents[2]
RUST_BINARY = ROOT / "rust" / "enose-dsp" / "target" / "x86_64-pc-windows-gnu" / "debug" / "enose-dsp.exe"


def run_rust(command, *args):
    if RUST_BINARY.exists():
        command_line = [str(RUST_BINARY), command, *[str(a) for a in args]]
    else:
        command_line = ["cargo", "run", "--quiet", "--target", "x86_64-pc-windows-gnu", "--manifest-path", str(ROOT / "rust" / "enose-dsp" / "Cargo.toml"), "--", command, *[str(a) for a in args]]
    return subprocess.run(command_line, capture_output=True, text=True, check=True).stdout.strip()


def test_cross_language_reference_values():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(moving_average(x, 3), [1.0, 2.0, 3.0, 7.0/3.0], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(median_filter(np.array([1.0, 100.0, 3.0]), 3), [1.0, 3.0, 3.0], rtol=1e-5, atol=1e-8)
    assert np.isclose(estimate_tau(np.array([0.0, 0.0, 1.0, 1.0]), 10.0), 0.2, rtol=1e-5, atol=1e-8)


def test_python_rust_moving_average():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    rust = np.array([float(v) for v in run_rust("moving-average", 3, *x).split(",")])
    np.testing.assert_allclose(moving_average(x, 3), rust, rtol=1e-5, atol=1e-8)


def test_python_rust_median():
    x = np.array([1.0, 100.0, 3.0])
    rust = np.array([float(v) for v in run_rust("median", 3, *x).split(",")])
    np.testing.assert_allclose(median_filter(x, 3), rust, rtol=1e-5, atol=1e-8)


def test_python_rust_tau():
    x = np.array([0.0, 0.0, 1.0, 1.0])
    rust_tau = float(run_rust("tau", 10.0, *x))
    np.testing.assert_allclose(estimate_tau(x, 10.0), rust_tau, rtol=1e-5, atol=1e-8)
