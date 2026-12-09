from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIGURES = OUT / "figures"
PDF = OUT / "laporan_sps_enose.pdf"

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=8.5, leading=11))
styles.add(ParagraphStyle(name="Caption", parent=styles["Normal"], fontSize=9, leading=12, textColor=colors.HexColor("#334155")))


def image(path, width=17.5*cm, height=None):
    if not path.exists():
        return Paragraph(f"Gambar belum tersedia: {path.name}", styles["Caption"])
    # Berikan width dan height langsung ke Image agar ukuran flowable
    # tercatat benar oleh layout ReportLab, termasuk saat tinggi ditentukan.
    target_height = height if height is not None else width * 0.58
    return Image(str(path), width=width, height=target_height)


def main():
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, rightMargin=1.5*cm, leftMargin=1.5*cm, topMargin=1.5*cm, bottomMargin=1.5*cm)
    story = []

    story.append(Paragraph("Pengolahan Sinyal Electronic Nose pada Delapan Dataset", styles["Title"]))
    story.append(Spacer(1, 0.7*cm))
    story.append(Paragraph("Tugas Besar SPS Lanjut", styles["Heading1"]))
    story.append(Paragraph("Laporan reproduksi dari pipeline Python/Rust dan GUI PySide6", styles["Normal"]))
    story.append(Spacer(1, 1*cm))
    story.append(Paragraph("Model sinyal: y[n] = (c*h)[n] + d[n] + v[n] + s[n]", styles["Heading2"]))
    story.append(Paragraph("Dokumen ini disusun dari tabel dan gambar yang dihasilkan oleh run_all.py.", styles["Caption"]))

    story.append(PageBreak())
    story.append(Paragraph("1. Karakterisasi delapan dataset", styles["Heading1"]))
    inventory = pd.read_csv(OUT / "dataset_inventory.csv")
    data = [["Dataset", "Berapa file", "Gangguan terlihat"]]
    disturbance = {
        "beef":"derau pita lebar; langkah mendadak",
        "pork":"kuantisasi kasar; sinyal tangga",
        "nh3h2":"pulsa per campuran",
        "explosives":"transien cepat; geseran fasa",
        "polymer":"paparan periodik; drift",
        "ob":"sinyal pendek 15 tegangan",
        "calibration":"dropout; saturasi -5000; sample-and-hold",
        "fruit":"cuplikan tidak seragam",
    }
    for _, row in inventory.iterrows():
        data.append([row["dataset"], str(row["matched_files"]), disturbance[row["dataset"]]])
    table = Table(data, colWidths=[3*cm, 2.5*cm, 10*cm])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1e293b")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.5,colors.grey),("VALIGN",(0,0),(-1,-1),"TOP"),("FONTSIZE",(0,0),(-1,-1),8)]))
    story.extend([table, Spacer(1, 0.3*cm), image(FIGURES / "dataset_overview.png")])

    story.append(PageBreak())
    story.append(Paragraph("2. Konvolusi dan filter", styles["Heading1"]))
    justifications = (OUT / "figures" / "filters" / "justifications.txt")
    if justifications.exists():
        story.append(Paragraph(justifications.read_text(encoding="utf-8").replace("\n\n", "<br/><br/>"), styles["Small"]))
    story.append(Spacer(1, 0.25*cm))
    story.append(Paragraph("Beef: perbandingan respons MA(15), MA(61), dan Gaussian", styles["Heading2"]))
    story.append(image(FIGURES / "filters" / "beef_before_after.png", height=7*cm))
    story.append(image(FIGURES / "filters" / "beef_kernel_spectra.png", height=6*cm))
    story.append(PageBreak())
    story.append(Paragraph("Respons frekuensi dan efek fasa pada Explosives", styles["Heading2"]))
    story.append(image(FIGURES / "filters" / "explosives_frequency_response.png", height=8*cm))

    story.append(PageBreak())
    story.append(Paragraph("3. Analisis frekuensi", styles["Heading1"]))
    story.append(Paragraph("Pork menggunakan zero padding dan empat jendela. Zero padding tidak menambah resolusi asli Δf = fs/N; jendela mengendalikan kebocoran spektral.", styles["Normal"]))
    story.append(image(FIGURES / "pork_zero_padding.png"))
    story.append(Spacer(1, 0.2*cm))
    story.append(image(FIGURES / "pork_fft_rect_hann_hamming_blackman.png") if (FIGURES / "pork_fft_rect_hann_hamming_blackman.png").exists() else Paragraph("Figura jendela Pork tidak tersedia.", styles["Caption"]))

    story.append(PageBreak())
    story.append(Paragraph("4. Welch dan STFT", styles["Heading1"]))
    story.append(image(FIGURES / "frequency_analysis.png"))
    story.append(Paragraph(
        "Catatan NH3/H2: dataset tidak menyediakan interval sampling waktu fisik. "
        "Karena itu Welch PSD menggunakan frekuensi ternormalisasi dalam cycles/sample, "
        "bukan Hz. Sumbu ini hanya menyatakan variasi terhadap indeks sampel.",
        styles["Caption"],
    ))

    story.append(PageBreak())
    story.append(Paragraph("5. DFT pada sumbu tegangan OB dan Fruit", styles["Heading1"]))
    story.append(image(FIGURES / "ob_voltage_dft.png", height=7.5*cm))
    story.append(Paragraph(
        "OB: DFT dihitung sepanjang 15 titik respons terhadap kenaikan tegangan pemanas "
        "0,2 V. Sumbu spektrum dinyatakan sebagai cycles/V. Tegangan bukan waktu, "
        "sehingga hasil ini bukan frekuensi temporal dan tidak boleh diberi satuan Hz.",
        styles["Caption"],
    ))
    story.append(Spacer(1, 0.25*cm))
    story.append(image(FIGURES / "fruit_resampled_fft.png", height=6*cm))
    story.append(Paragraph(
        "Fruit direinterpolasi sebelum FFT ke grid waktu seragam berdasarkan timestamp. "
        "FFT langsung pada timestamp tidak seragam dapat menghasilkan frekuensi yang menyesatkan.",
        styles["Caption"],
    ))

    story.append(Paragraph("6. Fitur, model, dan validasi", styles["Heading1"]))
    model = pd.read_csv(OUT / "model_results.csv")
    columns = [c for c in ["dataset","model","accuracy_mean","accuracy_std","validation","r2","rmse"] if c in model.columns]
    table_data = [columns]
    for _, row in model.iterrows():
        table_data.append([str(row[c]) if pd.notna(row[c]) else "-" for c in columns])
    table = Table(table_data, repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1e293b")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.5,colors.grey),("FONTSIZE",(0,0),(-1,-1),7),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story.extend([table, Spacer(1, 0.3*cm), image(FIGURES / "pca_8dataset.png")])

    story.append(Paragraph("7. Calibration lintas-batch", styles["Heading1"]))
    calibration = json.loads((OUT / "calibration_integrity.json").read_text(encoding="utf-8"))
    story.append(Paragraph(
        f"Audit mencakup {calibration['files_parsed']} dari {calibration['files']} berkas "
        f"({calibration['numeric_values']} nilai sensor), dengan "
        f"{calibration['saturation_values']} nilai -5000. Berkas yang memiliki saturasi "
        f"> {calibration['saturation_threshold']:.0%} ditandai invalid: "
        f"{calibration['invalid_file_count']} berkas. Berkas invalid tidak difilter dan "
        "dikecualikan dari pemodelan.",
        styles["Normal"],
    ))
    if calibration["invalid_files"]:
        invalid_details = "<br/>".join(
            f"{item['path']} ({item['saturation_fraction']:.1%})"
            for item in calibration["invalid_files"]
        )
        story.append(Paragraph(f"Daftar berkas invalid:<br/>{invalid_details}", styles["Small"]))
    story.append(Paragraph(
        "Model dilakukan dengan Hampel + Savitzky-Golay pada data valid, LDA, training "
        "batch jiaozhun, dan pengujian batch jiaozhdf. Silhouette dihitung per bahan kimia.",
        styles["Normal"],
    ))

    story.append(Paragraph("8. Perangkat lunak dan uji kesetaraan", styles["Heading1"]))
    story.append(Paragraph("Implementasi Python menyediakan konvolusi, Savitzky-Golay, FIR/IIR, FFT, Welch, dan STFT. Implementasi Rust menyediakan moving average, median, dan estimasi tau.", styles["Normal"]))
    story.append(Paragraph("GUI PySide6 memakai satu berkas QML dan menyediakan pilihan engine Python/Rust untuk estimasi tau. Fitur dihitung melalui executable Rust atau backend Python.", styles["Normal"]))
    story.append(Paragraph("Uji kesetaraan memakai pytest dan np.allclose dengan rtol=1e-5 serta atol=1e-8 untuk tau, moving average, dan median.", styles["Normal"]))

    story.append(Paragraph("9. Hasil negatif, keterbatasan, dan kesimpulan", styles["Heading1"]))
    story.append(Paragraph("Fruit memiliki akurasi rendah pada leave-one-commodity-out dan perlu penanganan sesi yang lebih ketat. Calibration lintas-batch menunjukkan hasil negatif dan harus dilaporkan apa adanya. OB memiliki akurasi tinggi pada validasi berstrata, tetapi jumlah sampel kecil perlu diperiksa dengan lipatan berulang.", styles["Normal"]))
    story.append(Paragraph("Eksposur filter tidak selalu meningkatkan akurasi. Kesimpulan model hanya sah pada skema unit eksperimen yang dijelaskan pada tabel hasil.", styles["Normal"]))

    doc.build(story)
    print(PDF)


if __name__ == "__main__":
    main()
