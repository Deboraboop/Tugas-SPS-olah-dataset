# Tugas Besar SPS Lanjut: Pengolahan Sinyal E-Nose pada 8 Dataset

**Mata Kuliah:** Sistem Pengolahan Sinyal (SPS), Departemen Teknik Instrumentasi, ITS
**Dosen:** Ahmad Radhy, S.Si., M.Si.
**Kelompok:** 2–3 orang
**Acuan:** Modul *Pengolahan Sinyal Electronic Nose: Konvolusi, DFT, dan Filter Digital Lanjut* (Edisi 1, Nov 2026)

---

## 1. Ide Utama (Versi Ringkas)

Satu **pipeline standar** dijalankan pada **ke-8 dataset**. Tiap dataset hanya mendapat **satu analisis fokus** (bukan proyek penuh), dan semua hasil dikumpulkan dalam **satu laporan** serta **satu skrip `run_all.py`**.

```
Data mentah -> Cek gangguan -> Konvolusi/Filter (bandingkan 2) -> Spektrum (DFT/PSD/STFT)
            -> Fitur -> Model (k-NN / LDA / ridge) -> Validasi tanpa kebocoran -> Kesimpulan
```

Yang **tetap wajib** karena dinilai dosen (rubrik Bagian 8): bukti gangguan, perbandingan minimal 2 kernel/filter, interpretasi spektrum, validasi yang memisahkan unit eksperimen, fitur baru di Python **dan** Rust yang lulus uji kesetaraan, serta laporan yang jujur.

---

## 2. Delapan Dataset dan Fokus Analisis

| # | Dataset | Ts | Gangguan utama | Fokus analisis (minimum) | Validasi wajib |
|---|---------|----|----------------|--------------------------|----------------|
| 1 | **Beef** (12 rekaman, 11 MOS) | 60 s | Derau lebar pita, langkah mendadak | Bandingkan MA (M=15 vs 61) dan Gaussian/SG; spektrum kernel; kualitas 4 kelas | **Leave-one-cut-out** (bukan lipatan acak) |
| 2 | **Pork** (420, 8 MOS) | 2 s | Kuantisasi kasar (tangga) | Tanpa filter vs SG(11,2); FFT N=60: zero padding dan jendela; 7 komposisi | Lipatan dikelompokkan per ulangan |
| 3 | **NH3/H2** (35, 10 kanal) | 1 sampel | Satu pulsa per campuran | SG(21,2); Welch PSD campuran konsentrasi terendah vs tertinggi; regresi ppm (log-puncak + luas, ridge) | Leave-one-out; laporkan R², RMSE |
| 4 | **Explosives** (420, 6 MOX) | 1 s | Transien cepat, fasa penting | `lfilter` vs `filtfilt` Butterworth orde 4; taksir τ orde satu; fitur DFT vs fitur waktu | 5-fold berstrata |
| 5 | **Polymer array** (1 rekaman, 31,7 jam) | 30 s | Paparan periodik, drift | Turunan SG vs beda pusat untuk deteksi onset (ambang MAD); STFT (L=128); korelasi silang dengan templat | Hitung deteksi benar/palsu (siklus tiap 80 sampel) |
| 6 | **OB / staircase thermal** (99, 30 MOS × 15 V) | 0,2 V | Sinyal pendek (15 titik) | Tegangan pemanas sebagai "sumbu waktu"; turunan SG terhadap tegangan vs fitur mentah (450 dim); LDA | Berstrata, 9 ulangan per bau |
| 7 | **Calibration** (418, 39 kanal) | 1 s | Dropout impulsif, saturasi −5000, sample-and-hold | Bersihkan data; bandingkan MA vs median vs Hampel (+SG); Welch untuk jejak sample-and-hold; silhouette antar-batch | Latih batch 1, uji batch 2 |
| 8 | **Fruit/vegetable** (276, MOS + 6 NIR) | tidak seragam | Cuplikan tidak seragam | Segmentasi sesi atau interpolasi ulang **sebelum** DFT; gabungkan fitur MOS + NIR; kematangan 3 kelas | Pisahkan per buah/komoditas |

> **Peringatan data:** (a) Pork: S000–S100 = persentase babi, deskripsi IEEE DataPort urutannya terbalik, periksa silang. (b) Calibration: 6 berkas saturasi panjang harus **ditandai tidak valid**, bukan difilter. (c) Fruit: jangan langsung FFT pada deret tidak seragam.

Data contoh (110 rekaman CSV terpadu) ada di `sample_data/`; dataset lengkap dari `Datasets.zip`.

---

## 3. Langkah Kerja yang Disederhanakan

Kerjakan berurutan. Tiap langkah punya **keluaran** yang langsung masuk laporan.

### Langkah 0: Setup (30 menit)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install numpy scipy pandas openpyxl h5py scikit-learn matplotlib PySide6 pytest maturin
cd python && python -m pytest -q tests && cd ..         # pastikan semua uji lulus
python python/gui/app.py sample_data/explosives/expl_003_Explosives.csv   # GUI Python jalan
```

Rust (untuk Langkah 5): pasang `rustup`, lalu `cd rust && cargo build --release -p enose-dsp`. Detail Qt/cxx-qt ada di Lampiran A modul.

**Keluaran:** `pytest` hijau, GUI tampil.

### Langkah 1: Muat dan periksa 8 dataset (Bab 1)

Pakai `enose_sps.loaders` atau CSV terpadu. Untuk tiap dataset catat dalam **satu tabel**: `fs`, `N`, jumlah kanal, jumlah rekaman, label, dan **gangguan yang terlihat**. Buktikan dengan **satu plot** per dataset (sinyal mentah) atau satu angka (mis. fraksi sampel < −1000 pada calibration).

**Keluaran:** Tabel karakteristik 8 dataset + 8 plot (satu figur 2×4).

### Langkah 2: Konvolusi dan filter (Bab 2 dan 4)

Gunakan **fungsi dari `enose_sps.dsp`** (jangan tulis ulang semuanya); yang wajib Anda paham dan jelaskan adalah `convolve`, `savgol_*`, `butter`, `fir_design`, `lfilter`, `filtfilt`, `median_filter`, `hampel`.

Untuk **tiap dataset**, bandingkan **tepat 2 alternatif** sesuai kolom "Fokus" (Bagian 2), lalu tulis **1 kalimat justifikasi** berbasis jenis gangguan (pakai Tabel 4.1 modul):

| Gangguan | Pilihan standar |
|----------|-----------------|
| Derau lebar pita | SG atau Gaussian; FIR Hamming + `filtfilt` |
| Spike pendek | Median (k ≥ 2× lebar spike + 1); Hampel bila sinyal halus |
| Kuantisasi kasar | SG/Gaussian atau fitur integral (luas) |
| Fitur waktu (puncak, slope) | `filtfilt` (luring), jangan IIR kausal |
| Drift | High-pass hanya bila tren **bukan** informasi |

Tambahan **sekali saja** (cukup di satu dataset, mis. Explosives): tampilkan magnitudo, fasa, dan group delay satu filter + efek kausal vs fasa nol pada waktu puncak.

**Keluaran:** 8 figur perbandingan "sebelum/sesudah" + tabel justifikasi.

### Langkah 3: Analisis frekuensi (Bab 3)

Tidak semua dataset perlu semua alat. Pakai pembagian minimum berikut:

| Alat | Dataset | Yang ditunjukkan |
|------|---------|------------------|
| FFT + zero padding + jendela (rect/Hann/Blackman) | Pork (N=60) | Resolusi `Δf = fs/N` tidak berubah oleh zero padding; kebocoran |
| Welch PSD | NH3/H2, Calibration | Lebar pita sinyal; lantai derau; jejak sample-and-hold |
| STFT | Polymer array | Pita ~1,5 siklus/jam = siklus paparan 40 menit |
| Deskriptor DFT (K bin pertama) | Explosives | Dibanding 4 fitur domain waktu |
| FFT pada sumbu non-waktu / setelah resampling | OB, Fruit | Interpretasi hati-hati; jelaskan asumsinya |
| Spektrum kernel/filter | Beef | MA vs Gaussian (lobus samping) |

Setiap figur spektrum **wajib** disertai **1–2 kalimat interpretasi fisis**.

**Keluaran:** ±6 figur spektrum + interpretasi.

### Langkah 4: Fitur, model, validasi (Bab 5)

1. Fitur standar per kanal (rerata, perubahan maks/min terhadap baseline, luas, slope maks), cukup lima fitur seperti di modul. Fitur tambahan dari `response_features` bersifat opsional.
2. Satu **PCA 2D** per dataset klasifikasi (untuk melihat struktur dan efek batch).
3. Model: **k-NN dan LDA** (klasifikasi), **ridge** (regresi NH3/H2). Pakai `Pipeline` scikit-learn agar normalisasi hanya dari data latih.
4. **Aturan emas validasi:** lipatan memisahkan **unit eksperimen** (potongan daging, ulangan, batch, komoditas), bukan sampel. Gunakan kolom "Validasi wajib" di Bagian 2.
5. Laporkan **rerata ± simpangan baku** dan pembanding (tebakan acak atau tanpa filter).

**Keluaran:** satu tabel hasil 8 dataset (format seperti Tabel 5.1 modul) + PCA.

### Langkah 5: Fitur baru di Python dan Rust (Bab 6)

Cukup **satu fitur kecil**, dikerjakan di **kedua bahasa** dengan nama dan perilaku sama. Pilih salah satu (urut dari termudah):

1. **Export CSV** (`saveCsv(path)`) untuk menyimpan sinyal terfilter.
2. **Filter bandstop FIR** (kombinasi `δ[n − M/2] − h_BP`).
3. **Estimasi τ orde satu** (waktu mencapai 63,2 % puncak) sebagai fitur baru.

Syarat: (a) tambah uji ke `python/tests/test_dsp.py` (`np.allclose`, rtol `1e-5`, atol `1e-8`), (b) daftarkan di `qml/Main.qml` dan kontrak `Backend`, (c) muncul di GUI pada kedua backend. **Satu berkas QML saja**, jangan disalin.

**Keluaran:** `pytest` hijau + 2 tangkapan layar GUI (Python dan Rust).

### Langkah 6: Satu skrip dan satu laporan

- `scripts/run_all.py`: **satu perintah** menghasilkan semua tabel dan figur (struktur: dictionary konfigurasi per dataset, lalu loop).
- Laporan PDF **6–10 halaman**, mengikuti struktur di Bagian 6.

---

## 4. Persyaratan Minimum vs Bonus

| Wajib (agar lulus rubrik) | Bonus (nilai tambah) |
|---------------------------|----------------------|
| Ke-8 dataset diperiksa dan diplot (Langkah 1) | Deteksi onset + korelasi silang lengkap di Polymer (3× vs 6× MAD) |
| 2 alternatif filter/kernel per dataset + justifikasi | Kompensasi dinamik orde satu pada Explosives (keputusan dari 30 s pertama) |
| Spektrum sesuai tabel Langkah 3 + interpretasi | Koreksi drift berbasis gas acuan (THF/etanol) pada Calibration |
| Validasi per unit eksperimen di semua dataset | Ketahanan model NH3/H2 terhadap derau/drift sintetis |
| 1 fitur baru Python + Rust + uji + GUI | Benchmark Python vs Rust (termasuk kasus Rust kalah) |
| Laporan jujur, termasuk hasil negatif | Implementasi FFT radix-2 sendiri dibanding `numpy.fft` |

---

## 5. Deliverables

| # | Berkas | Ketentuan |
|---|--------|-----------|
| 1 | Repositori (fork `sps-enose`) | `pytest` lulus; commit mencerminkan kontribusi semua anggota |
| 2 | `scripts/run_all.py` | Satu perintah menghasilkan semua angka dan figur laporan |
| 3 | Laporan PDF | 6–10 halaman |
| 4 | Demo GUI | Fitur baru di backend Python dan Rust |

---

## 6. Kerangka Laporan (Salin ke Dokumen)

1. **Pendahuluan:** tujuan, model sinyal `y = c*h + d + v + s`
2. **Data:** tabel 8 dataset + gangguan (Langkah 1)
3. **Metode:** konvolusi/filter dan justifikasi (Langkah 2), analisis frekuensi (Langkah 3)
4. **Fitur dan validasi:** skema validasi per dataset (Langkah 4)
5. **Perangkat lunak:** arsitektur singkat, fitur baru, uji kesetaraan, tangkapan layar (Langkah 5)
6. **Hasil dan diskusi:** tabel hasil, hasil negatif, jebakan (kebocoran, fasa, Hampel dekat langkah)
7. **Keterbatasan dan kesimpulan**
8. **Kontribusi anggota** dan daftar pustaka

---

## 7. Jebakan yang Sering Muncul (Cek Sebelum Kumpul)

- [ ] Akurasi tinggi karena **lipatan acak** pada deret waktu berkorelasi (contoh Beef: 97,5 % vs 68,6 % dengan leave-one-cut-out).
- [ ] Filter IIR **kausal** menggeser puncak (±9 s pada Explosives): pakai `filtfilt` untuk fitur waktu.
- [ ] **Hampel** gagal di dekat langkah besar; median tidak.
- [ ] **Zero padding** tidak menambah resolusi frekuensi.
- [ ] **Saturasi** (−5000) harus dibuang/ditandai, bukan difilter.
- [ ] **FFT pada cuplikan tidak seragam** (Fruit) tanpa resampling.
- [ ] Filter tidak selalu menaikkan akurasi (Pork: k-NN turun 83,6 → 81,9 %): **ukur, jangan asumsikan**.
- [ ] High-pass pada data pembusukan bisa membuang **tren kimia** yang justru informasi.

---

## 8. Rubrik dan Pemetaan Langkah

| Komponen | Bobot | Dipenuhi oleh |
|----------|-------|---------------|
| Analisis data awal | 15 % | Langkah 1 (tabel + plot 8 dataset, bukti gangguan) |
| Konvolusi dan filter | 20 % | Langkah 2 (2 alternatif per dataset + justifikasi + respons frekuensi) |
| Analisis frekuensi | 15 % | Langkah 3 (resolusi, jendela, Welch/STFT + interpretasi fisis) |
| Validasi | 20 % | Langkah 4 (lipatan per unit eksperimen, ± simpangan baku, tanpa kebocoran) |
| Perangkat lunak | 20 % | Langkah 5 (fitur Python + Rust, uji kesetaraan, GUI) |
| Laporan | 10 % | Langkah 6 (ringkas, figur jelas, keterbatasan jujur) |

---

## 9. Jadwal Usulan (6 Minggu)

> Sesuaikan dengan kalender akademik.

| Minggu | Target |
|--------|--------|
| 1 | Setup, `pytest` hijau, Langkah 1 (8 dataset diperiksa) |
| 2 | Langkah 2: filter dan kernel pada dataset 1–4 |
| 3 | Langkah 2 pada dataset 5–8; Langkah 3 (spektrum) |
| 4 | Langkah 4: fitur, model, validasi |
| 5 | Langkah 5: fitur Python + Rust, uji, GUI |
| 6 | `run_all.py`, laporan, demo |

---

## 10. Ketentuan

- Algoritma inti yang Anda **jelaskan** di laporan (konvolusi, desain FIR/Butterworth, `lfilter`/`filtfilt`) harus dapat Anda **terangkan dari definisinya**; SciPy/NumPy dipakai sebagai pembanding. Memakai fungsi `enose_sps.dsp` dari repositori diperbolehkan.
- scikit-learn boleh untuk PCA, k-NN, LDA, ridge, dan validasi silang.
- Kutip modul, artikel dataset, dan literatur. Hasil yang tidak mendukung hipotesis tetap dilaporkan.
- Pembagian kerja disarankan: **A** dataset 1–4 (+ Langkah 3 bagian Pork/NH3), **B** dataset 5–8 (+ Langkah 3 bagian Polymer/Calibration), **C** (bila bertiga) Langkah 5 dan integrasi `run_all.py`.

---

## 11. Referensi Utama

1. Marco & Gutierrez-Galvez, *Signal and data processing for machine olfaction and chemical sensing: a review*, IEEE Sensors J., 2012.
2. Savitzky & Golay, *Smoothing and differentiation of data by simplified least squares procedures*, Anal. Chem., 1964.
3. Cooley & Tukey, *An algorithm for the machine calculation of complex Fourier series*, Math. Comp., 1965.
4. Harris, *On the use of windows for harmonic analysis with the DFT*, Proc. IEEE, 1978.
5. Welch, *The use of FFT for the estimation of power spectra*, IEEE Trans. Audio Electroacoust., 1967.
6. Wu dkk., *Chemical selection for the calibration of general-purpose electronic noses based on silhouette coefficients*, IEEE TIM, 2023.

Daftar pustaka lengkap (21 entri) ada di akhir modul.
