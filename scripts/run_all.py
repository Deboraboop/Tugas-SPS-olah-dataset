from pathlib import Path
import json
import sys
import subprocess
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "datasets"
sys.path.insert(0, str(ROOT / "python"))

from enose_sps.loaders import DATASET_NAMES, inventory_dataset


def main():
    report = {}
    for key in DATASET_NAMES:
        report[key] = inventory_dataset(DATA_ROOT, key)

    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    (output / "dataset_inventory.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    disturbance = {
        "beef":"derau pita lebar; langkah mendadak",
        "pork":"kuantisasi kasar dan sinyal tangga",
        "nh3h2":"pulsa campuran",
        "explosives":"transien cepat dan gangguan fasa",
        "polymer":"drift dan paparan periodik",
        "ob":"sinyal pendek 15 tegangan",
        "calibration":"dropout impulsif, saturasi -5000, sample-and-hold",
        "fruit":"cuplikan tidak seragam",
    }
    summary = pd.DataFrame([
        {
            "dataset": key,
            "fs_hz": value["fs_hz"],
            "sample_axis": value["sample_axis"],
            "sampling_interval_s": value["sampling_interval_s"],
            "samples_per_record": value["samples_per_record"],
            "channels": value["channels"],
            "records": value["records"],
            "labels": value["labels"],
            "validation_unit": value["validation_unit"],
            "matched_files": value["matched_files"],
            "sampled_files": value["sampled_files"],
            "nan_values": sum(f["nan_values"] for f in value["files"]),
            "gangguan_yang_terlihat": disturbance[key],
        }
        for key, value in report.items()
    ])
    summary.to_csv(output / "dataset_inventory.csv", index=False)
    print(summary.to_string(index=False))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_analysis.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_filter_figures.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_spectrum_figures.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_report.py")], check=True)


if __name__ == "__main__":
    main()
