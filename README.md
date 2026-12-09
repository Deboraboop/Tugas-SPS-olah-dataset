# Implementasi SPS E-Nose

Proyek ini menyediakan pipeline lintas-dataset berdasarkan brief pada `README (1).md`.

## Jalankan

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy scipy pandas h5py matplotlib scikit-learn pytest
python scripts/run_all.py
python -m pytest -q python/tests
```

## Jalankan Analisis Lanjutan

```powershell
& "C:\TUBES SPS DEBORA\.venv\Scripts\python.exe" "C:\TUBES SPS DEBORA\scripts\run_all.py"
& "C:\TUBES SPS DEBORA\.venv\Scripts\python.exe" -m pytest -q "C:\TUBES SPS DEBORA\python\tests"
```

Artefak utama:

- `outputs/model_results.csv`: hasil k-NN/LDA/ridge per unit validasi.
- `outputs/figures/pca_8dataset.png`: PCA dua komponen klasifikasi/regresi.
- `outputs/figures/dataset_overview.png`: sinyal representatif dari kanal sensor yang dipilih sesuai struktur masing-masing dataset (termasuk sensor MOX/NIR, axis waktu/tegangan, dan label kanal).
- `outputs/figures/frequency_analysis.png`: FFT, Welch, FIR/IIR, STFT, dan respons filter.
- `outputs/polymer_onset_metrics.csv`: deteksi onset pada siklus 80 sampel dengan ambang 3×/6×MAD; fase siklus diinferensikan dari data, bukan label ground-truth.
- `outputs/figures/explosives_time_vs_dft.png`: pembanding validasi silang fitur waktu dan bin DFT.
- `outputs/figures/spectrum_interpretations.json`: interpretasi fisik ringkas untuk figur spektrum.
- `outputs/calibration_integrity.json`: jumlah saturasi dan bukti data tidak valid.

Hasil yang direproduksi saat ini ada di `outputs/model_results.csv`. Ringkasnya: Beef LDA `75.40%` dengan leave-one-cut-out; Pork LDA `91.79%` dengan leave-one-repeat-out; NH3/H2 ridge log-puncak/luas `R²=0.9408`, `RMSE=12.1149 ppm`; Explosives fitur domain waktu k-NN/LDA `57.14%` dan DFT k-NN `63.33%`; OB turunan SG k-NN `98.95%` dan LDA `100%`; Fruit k-NN `54.17%`, LDA `46.67%` leave-one-commodity-out. Hasil negatif dan deviasi dari hasil awal dipertahankan, bukan disembunyikan.

Inventaris `dataset_inventory.csv` memuat metadata sampling, sumbu pengukuran, kanal, jumlah rekaman, label, dan unit validasi dari spesifikasi tugas. Baris data yang tidak punya label klasifikasi (Polymer) dilaporkan melalui analisis onset periodik, bukan dipaksa menjadi model klasifikasi. Hasil klasifikasi juga menyertakan baseline tebakan acak dari prior kelas.

Audit Calibration membaca semua marker sensor `P1`–`P46` dan menghitung fraksi nilai `-5000` terhadap seluruh nilai sensor per berkas. Berkas dengan fraksi **lebih dari 1%** ditandai invalid dan dikeluarkan dari pemodelan, bukan diperbaiki dengan filter; daftar serta fraksi per berkas tersimpan pada `outputs/calibration_integrity.json` dan hasil model.

## Struktur

- `python/enose_sps/loaders.py`: inventarisasi dan pemuatan berkas
- `python/enose_sps/dsp.py`: konvolusi langsung, moving average, Gaussian, median, Hampel, estimasi tau
- `python/enose_sps/analysis.py`: fitur, Welch PSD, STFT
- `scripts/run_all.py`: inventaris, hasil model, PCA, dan spektrum satu perintah untuk delapan dataset
- `rust/enose-dsp`: implementasi Rust untuk moving average, median, dan estimasi tau

Output reproduksi berada di `outputs/dataset_inventory.csv` dan `outputs/dataset_inventory.json`.
