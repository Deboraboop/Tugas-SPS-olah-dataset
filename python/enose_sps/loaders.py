from pathlib import Path
import re
import numpy as np
import pandas as pd
import h5py

DATASET_NAMES = {
    "beef": "Dataset for electronic nose from various beef cuts",
    "pork": "The dataset for pork adulteration from electronic nose system",
    "nh3h2": "NH3H2 Gas mixture dataset for Electronic Nose system",
    "explosives": "Mixed explosives dataset",
    "polymer": "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation",
    "ob": "Staircase thermal modulation artificial OB dataset",
    "calibration": "Calibration chemicals selection for electronic noses based on Silhouette coefficient",
    "fruit": "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables",
}

DATASET_METADATA = {
    "beef": {
        "fs_hz": 1 / 60, "sample_axis": "time", "sampling_interval_s": 60,
        "samples_per_record": None, "channels": 11, "records": 12,
        "labels": "4 kelas kesegaran", "validation_unit": "potongan daging",
    },
    "pork": {
        "fs_hz": 0.5, "sample_axis": "time", "sampling_interval_s": 2,
        "samples_per_record": 60, "channels": 8, "records": 420,
        "labels": "7 komposisi", "validation_unit": "ulangan",
    },
    "nh3h2": {
        "fs_hz": None, "sample_axis": "campuran", "sampling_interval_s": None,
        "samples_per_record": None, "channels": 10, "records": 35,
        "labels": "konsentrasi NH3/H2 (ppm)", "validation_unit": "campuran",
    },
    "explosives": {
        "fs_hz": 1.0, "sample_axis": "time", "sampling_interval_s": 1,
        "samples_per_record": None, "channels": 6, "records": 420,
        "labels": "kelas bahan peledak", "validation_unit": "rekaman",
    },
    "polymer": {
        "fs_hz": 1 / 30, "sample_axis": "time", "sampling_interval_s": 30,
        "samples_per_record": 3804, "channels": 56, "records": 1,
        "labels": "siklus paparan periodik", "validation_unit": "siklus paparan",
    },
    "ob": {
        "fs_hz": None, "sample_axis": "tegangan pemanas (V)", "sampling_interval_s": None,
        "samples_per_record": 15, "channels": 30, "records": 99,
        "labels": "jenis bau", "validation_unit": "ulangan",
    },
    "calibration": {
        "fs_hz": 1.0, "sample_axis": "time", "sampling_interval_s": 1,
        "samples_per_record": None, "channels": 39, "records": 418,
        "labels": "identitas bahan kimia", "validation_unit": "batch",
    },
    "fruit": {
        "fs_hz": None, "sample_axis": "timestamp tidak seragam", "sampling_interval_s": None,
        "samples_per_record": None, "channels": 7, "records": 276,
        "labels": "3 kelas kematangan; MOS + 6 NIR", "validation_unit": "buah/komoditas",
    },
}


def read_calibration_records(path, sensors=None):
    records = []
    selected_sensors = set(sensors) if sensors is not None else None
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if selected_sensors and not any(sensor in line for sensor in selected_sensors):
                continue
            tokens = line.split()
            for index, token in enumerate(tokens):
                if re.fullmatch(r"P\d+", token) is None:
                    continue
                if selected_sensors is not None and token not in selected_sensors:
                    continue
                values = []
                for value in tokens[index + 1:]:
                    try:
                        values.append(float(value))
                    except ValueError:
                        break
                    if len(values) == 46:
                        break
                if len(values) == 46:
                    records.append((token, np.asarray(values, dtype=float)))
    return records


def audit_calibration_file(path, saturation_threshold=0.01):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    sensor_records = len(re.findall(r"(?<!\w)P\d+(?!\w)", text))
    saturation_values = len(re.findall(r"(?<![\d.])-5000(?:\.0+)?(?![\d.])", text))
    total_values = sensor_records * 46
    saturation_fraction = saturation_values / total_values if total_values else 0.0
    return {
        "sensor_records": sensor_records,
        "numeric_values": total_values,
        "saturation_values": saturation_values,
        "saturation_fraction": saturation_fraction,
        "invalid": bool(total_values and saturation_fraction > saturation_threshold),
    }


def read_numeric_csv(path):
    try:
        raw = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        raw = pd.read_csv(path, encoding="latin-1")
    numeric = raw.select_dtypes(include=[np.number])
    if numeric.empty:
        numeric = raw.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    return numeric.to_numpy(dtype=float)


def characterize_file(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        data = read_numeric_csv(path)
    elif path.suffix.lower() in (".txt", ".tsv"):
        try:
            data = np.loadtxt(path, delimiter=None, encoding="utf-8")
        except Exception:
            try:
                frame = pd.read_csv(path, sep=None, engine="python", comment="#", header=None, encoding="utf-8")
            except UnicodeDecodeError:
                frame = pd.read_csv(path, sep=None, engine="python", comment="#", header=None, encoding="latin-1")
            data = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    elif path.suffix.lower() in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None)
        parts = [frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float) for frame in sheets.values()]
        data = np.concatenate([part for part in parts if part.size], axis=0)
    elif path.suffix.lower() in (".h5", ".hdf5"):
        arrays = []
        with h5py.File(path, "r") as handle:
            def collect(name, obj):
                if isinstance(obj, h5py.Dataset):
                    arrays.append(obj[()])
            handle.visititems(collect)
        numeric_arrays = [np.asarray(a, dtype=float).reshape(-1) for a in arrays if np.asarray(a).dtype.kind in "biuf"]
        data = np.concatenate(numeric_arrays) if numeric_arrays else np.array([])
    else:
        return {"path": str(path), "format": path.suffix or "unknown", "n_rows": 0, "n_columns": 0, "invalid_values": 0, "missing_values": 0, "nan_values": 0}
    data = np.asarray(data)
    finite = np.isfinite(data)
    return {
        "path": str(path), "format": path.suffix.lower(), "n_rows": int(data.shape[0]),
        "n_columns": int(data.shape[1] if data.ndim > 1 else 1),
        "nan_values": int(np.isnan(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0,
        "invalid_values": int((~finite).sum()), "missing_values": int((~finite).sum()),
    }


def inventory_dataset(root, key):
    root = Path(root)
    dataset_dir = root / DATASET_NAMES[key]
    files = [p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".csv", ".txt", ".tsv", ".xlsx", ".xls", ".h5", ".hdf5")]
    rows = [characterize_file(p) for p in files[:500]]
    return {
        "key": key,
        "directory": str(dataset_dir),
        **DATASET_METADATA[key],
        "matched_files": len(files),
        "sampled_files": len(rows),
        "files": rows,
    }
