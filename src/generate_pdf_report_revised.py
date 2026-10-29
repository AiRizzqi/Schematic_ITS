import os
import shutil
from reportlab import rl_config
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, FrameBreak, NextPageTemplate,
    Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
)
from pypdf import PdfReader

# Register Times New Roman TrueType fonts from Windows Fonts
FONT_DIR = "C:/Windows/Fonts"
pdfmetrics.registerFont(TTFont("TimesNewRoman", os.path.join(FONT_DIR, "times.ttf")))
pdfmetrics.registerFont(TTFont("TimesNewRoman-Bold", os.path.join(FONT_DIR, "timesbd.ttf")))
pdfmetrics.registerFont(TTFont("TimesNewRoman-Italic", os.path.join(FONT_DIR, "timesi.ttf")))
pdfmetrics.registerFont(TTFont("TimesNewRoman-BoldItalic", os.path.join(FONT_DIR, "timesbi.ttf")))
pdfmetrics.registerFontFamily(
    "TimesNewRoman",
    normal="TimesNewRoman",
    bold="TimesNewRoman-Bold",
    italic="TimesNewRoman-Italic",
    boldItalic="TimesNewRoman-BoldItalic",
)
rl_config.canvas_basefontname = "TimesNewRoman"

BLACK = colors.HexColor("#000000")
WHITE = colors.HexColor("#FFFFFF")

# Exact dimensions from template/Docx/conference-template-a4.docx
PAGE_W, PAGE_H = A4  # 595.2756 pt x 841.8898 pt
MARGIN_L = 893 / 20.0   # 44.65 pt
MARGIN_R = 893 / 20.0   # 44.65 pt
MARGIN_T = 46.0         # Top margin
MARGIN_B = 1440 / 20.0  # 72.0 pt
FOOTER_Y = 720 / 20.0   # 36.0 pt

FULL_W = PAGE_W - MARGIN_L - MARGIN_R  # 505.9756 pt
COL_GAP = 360 / 20.0                   # 18.0 pt
COL_W = (FULL_W - COL_GAP) / 2.0       # 243.9878 pt (~8.61 cm per column)


def on_first_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("TimesNewRoman", 8.0)
    canvas.setFillColor(BLACK)
    canvas.drawString(MARGIN_L, FOOTER_Y, "Schematics NPC Data Science Competition 2026")
    canvas.drawRightString(PAGE_W - MARGIN_R, FOOTER_Y, str(doc.page))
    canvas.restoreState()


def on_later_pages(canvas, doc):
    canvas.saveState()
    canvas.setFont("TimesNewRoman", 8.0)
    canvas.setFillColor(BLACK)
    canvas.drawRightString(PAGE_W - MARGIN_R, FOOTER_Y, str(doc.page))
    canvas.restoreState()


def build_ieee_styles():
    st = {}

    st["papertitle"] = ParagraphStyle(
        name="papertitle",
        fontName="TimesNewRoman",
        fontSize=18.5,
        leading=22.0,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=0,
        spaceAfter=5
    )

    st["Author"] = ParagraphStyle(
        name="Author",
        fontName="TimesNewRoman",
        fontSize=10.5,
        leading=13.0,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=0,
        spaceAfter=2
    )

    st["Affiliation"] = ParagraphStyle(
        name="Affiliation",
        fontName="TimesNewRoman-Italic",
        fontSize=9.5,
        leading=11.5,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=0,
        spaceAfter=0
    )

    st["Abstract"] = ParagraphStyle(
        name="Abstract",
        fontName="TimesNewRoman-Bold",
        fontSize=8.8,
        leading=11.0,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        firstLineIndent=13.0,
        spaceBefore=0,
        spaceAfter=5
    )

    st["Keywords"] = ParagraphStyle(
        name="Keywords",
        fontName="TimesNewRoman-BoldItalic",
        fontSize=8.8,
        leading=11.0,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        firstLineIndent=13.0,
        spaceBefore=0,
        spaceAfter=7
    )

    st["Heading1"] = ParagraphStyle(
        name="Heading1",
        fontName="TimesNewRoman",
        fontSize=9.8,
        leading=11.8,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=7,
        spaceAfter=3.5,
        keepWithNext=True
    )

    st["Heading2"] = ParagraphStyle(
        name="Heading2",
        fontName="TimesNewRoman-Italic",
        fontSize=9.6,
        leading=11.6,
        textColor=BLACK,
        alignment=TA_LEFT,
        spaceBefore=5.5,
        spaceAfter=2.5,
        keepWithNext=True
    )

    st["Heading5"] = ParagraphStyle(
        name="Heading5",
        fontName="TimesNewRoman",
        fontSize=9.8,
        leading=11.8,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=7,
        spaceAfter=3.5,
        keepWithNext=True
    )

    st["BodyText"] = ParagraphStyle(
        name="BodyText",
        fontName="TimesNewRoman",
        fontSize=9.2,
        leading=11.2,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        firstLineIndent=13.5,
        spaceBefore=0,
        spaceAfter=3.0
    )

    st["BodyTextNoIndent"] = ParagraphStyle(
        name="BodyTextNoIndent",
        fontName="TimesNewRoman",
        fontSize=9.2,
        leading=11.2,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        firstLineIndent=0,
        spaceBefore=0,
        spaceAfter=3.0
    )

    st["bulletlist"] = ParagraphStyle(
        name="bulletlist",
        fontName="TimesNewRoman",
        fontSize=9.2,
        leading=11.2,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        leftIndent=13.5,
        firstLineIndent=-8.5,
        spaceBefore=0,
        spaceAfter=2.5
    )

    st["equation"] = ParagraphStyle(
        name="equation",
        fontName="TimesNewRoman",
        fontSize=8.8,
        leading=11.0,
        textColor=BLACK,
        alignment=TA_CENTER
    )

    st["eqnum"] = ParagraphStyle(
        name="eqnum",
        fontName="TimesNewRoman",
        fontSize=8.8,
        leading=11.0,
        textColor=BLACK,
        alignment=TA_RIGHT
    )

    st["figurecaption"] = ParagraphStyle(
        name="figurecaption",
        fontName="TimesNewRoman",
        fontSize=7.8,
        leading=9.6,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        spaceBefore=2.5,
        spaceAfter=6
    )

    st["tablehead"] = ParagraphStyle(
        name="tablehead",
        fontName="TimesNewRoman",
        fontSize=7.8,
        leading=9.5,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=4,
        spaceAfter=2.5,
        keepWithNext=True
    )

    st["tablecolhead"] = ParagraphStyle(
        name="tablecolhead",
        fontName="TimesNewRoman-Bold",
        fontSize=7.2,
        leading=8.8,
        textColor=BLACK,
        alignment=TA_CENTER
    )

    st["tablecopy"] = ParagraphStyle(
        name="tablecopy",
        fontName="TimesNewRoman",
        fontSize=7.1,
        leading=8.6,
        textColor=BLACK,
        alignment=TA_LEFT
    )

    st["tablecopy_c"] = ParagraphStyle(
        name="tablecopy_c",
        fontName="TimesNewRoman",
        fontSize=7.1,
        leading=8.6,
        textColor=BLACK,
        alignment=TA_CENTER
    )

    st["tablefootnote"] = ParagraphStyle(
        name="tablefootnote",
        fontName="TimesNewRoman",
        fontSize=6.8,
        leading=8.4,
        textColor=BLACK,
        alignment=TA_LEFT,
        spaceBefore=2,
        spaceAfter=4
    )

    st["references"] = ParagraphStyle(
        name="references",
        fontName="TimesNewRoman",
        fontSize=7.8,
        leading=9.5,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        leftIndent=13.0,
        firstLineIndent=-13.0,
        spaceBefore=0,
        spaceAfter=2.0
    )

    return st


def make_ieee_equation(formula_html, eq_num_str, st):
    data = [[Paragraph(formula_html, st["equation"]), Paragraph(eq_num_str, st["eqnum"])]]
    t = Table(data, colWidths=[COL_W - 20.0, 20.0])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "TimesNewRoman"),
        ("BACKGROUND", (0, 0), (-1, -1), WHITE),
        ("TEXTCOLOR", (0, 0), (-1, -1), BLACK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def make_ieee_bw_table(title_num, title_text, data, col_widths, st, footnote_text=None):
    head_p = Paragraph(f"<b>{title_num}</b><br/>{title_text}", st["tablehead"])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "TimesNewRoman-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "TimesNewRoman"),
        ("BACKGROUND", (0, 0), (-1, -1), WHITE),
        ("TEXTCOLOR", (0, 0), (-1, -1), BLACK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.0),
        ("GRID", (0, 0), (-1, -1), 0.5, BLACK),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, BLACK),
    ]))
    items = [head_p, t]
    if footnote_text:
        items.append(Paragraph(footnote_text, st["tablefootnote"]))
    else:
        items.append(Spacer(1, 4))
    return KeepTogether(items)


def add_ieee_figure(img_path, caption_text, st, width=COL_W, height=155):
    img = Image(img_path, width=width, height=height)
    img.hAlign = "CENTER"
    cap = Paragraph(caption_text, st["figurecaption"])
    return KeepTogether([Spacer(1, 2), img, cap])


def generate_pdf(output_paths):
    primary_path = output_paths[0]
    os.makedirs(os.path.dirname(os.path.abspath(primary_path)), exist_ok=True)

    doc = BaseDocTemplate(
        primary_path,
        pagesize=A4,
        leftMargin=MARGIN_L,
        rightMargin=MARGIN_R,
        topMargin=MARGIN_T,
        bottomMargin=MARGIN_B,
        title="Laporan Teknis Schematics NPC Data Science 2026 - Tim NPC Masih Mikir",
        author="Tim NPC Masih Mikir"
    )

    TITLE_H = 125.0
    BODY_H_P1 = PAGE_H - MARGIN_T - MARGIN_B - TITLE_H - 8.0

    frame_title = Frame(
        MARGIN_L, PAGE_H - MARGIN_T - TITLE_H, FULL_W, TITLE_H,
        id="title_frame", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0
    )
    frame_col1_p1 = Frame(
        MARGIN_L, MARGIN_B, COL_W, BODY_H_P1,
        id="col1_p1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0
    )
    frame_col2_p1 = Frame(
        MARGIN_L + COL_W + COL_GAP, MARGIN_B, COL_W, BODY_H_P1,
        id="col2_p1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0
    )

    BODY_H_LATER = PAGE_H - MARGIN_T - MARGIN_B
    frame_col1 = Frame(
        MARGIN_L, MARGIN_B, COL_W, BODY_H_LATER,
        id="col1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0
    )
    frame_col2 = Frame(
        MARGIN_L + COL_W + COL_GAP, MARGIN_B, COL_W, BODY_H_LATER,
        id="col2", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0
    )

    doc.addPageTemplates([
        PageTemplate(id="FirstPage", frames=[frame_title, frame_col1_p1, frame_col2_p1], onPage=on_first_page),
        PageTemplate(id="TwoCol", frames=[frame_col1, frame_col2], onPage=on_later_pages),
    ])

    st = build_ieee_styles()
    story = []

    story.append(NextPageTemplate("TwoCol"))

    # =========================================================================
    # TITLE & AUTHOR BLOCK (Full-Width Frame on Page 1)
    # =========================================================================
    story.append(Paragraph(
        "Klasifikasi Suara Burung Open-Set Menggunakan Fitur Spektrogram PCEN 384 Dimensi "
        "dan Dekopling Konsensus LGBM–SVC dengan Kalibrasi Leave-One-Species-Out",
        st["papertitle"]
    ))
    story.append(Paragraph("Tim NPC Masih Mikir", st["Author"]))
    story.append(Paragraph(
        "Cabang Kompetisi Data Science — Schematics NPC 2026, Institut Teknologi Sepuluh Nopember (ITS)<br/>"
        "Berkas Acuan: DatSci_NPC Masih Mikir_Notebook.ipynb &nbsp;|&nbsp; Skor Kaggle Public Leaderboard: 0,68053",
        st["Affiliation"]
    ))
    story.append(FrameBreak())

    # =========================================================================
    # ABSTRACT & KEYWORDS
    # =========================================================================
    story.append(Paragraph(
        "<i>Abstrak</i>—Klasifikasi suara burung di habitat alami dalam skenario serba terbuka (<i>open-set "
        "recognition</i>) menuntut model untuk mengenali spesies yang terdapat pada data latih sekaligus menolak "
        "rekaman spesies asing atau derau lingkungan sebagai kelas Unknown. Pada dataset kompetisi Schematics "
        "NPC Data Science 2026 (1.826 rekaman latih dan 814 rekaman uji), kami mengidentifikasi tiga tantangan "
        "utama: (1) seluruh 15 kelompok sumber rekaman (<i>source_group</i>) pada data latih bersifat homogen "
        "karena masing-masing 100% hanya memuat satu spesies tunggal, sehingga validasi acak biasa berisiko "
        "membocorkan informasi derau latar belakang; (2) ketimpangan jumlah sampel yang tajam pada kelas "
        "Cendrawasih (83 klip atau 4,55%); serta (3) perbedaan sifat geometris antara pohon keputusan yang tajam "
        "memisahkan kelas dikenal dan pengklasifikasi berbasis kernel jarak yang peka mengenali sampel di luar "
        "distribusi. Untuk menjawab tantangan tersebut, kami membangun alur pemodelan terintegrasi: pertama, "
        "skema validasi deterministik 4-lipatan kelompok (<i>4-Fold Group-Balanced Split</i>) untuk mencegah "
        "kebocoran informasi antar-sesi rekaman; kedua, ekstraksi 384 fitur audio pada laju sampel 22.050 Hz yang "
        "menggabungkan 320 ringkasan statistik Per-Channel Energy Normalization (PCEN) dan 64 spektrum kejadian "
        "(<i>event spectrum</i>) pada 15% kerangka waktu terkuat di pita vokal 1–9 kHz; ketiga, arsitektur "
        "terdekoplasi <b>D1_Consensus</b> yang menyerahkan pemilihan label spesies dikenal kepada LightGBM, "
        "sedangkan perhitungan skor keyakinan penolakan terbuka dihitung dari probabilitas konsensus bersama "
        "RBF-SVC; serta keempat, kalibrasi ambang batas penolakan open-set melalui simulasi <i>Leave-One-Species-Out</i> "
        "(LOSO). Sistem ini menghasilkan Closed-Set OOF Macro-F1 sebesar 0,8766, AUROC deteksi Unknown rata-rata "
        "0,9067, dan meraih skor terverifikasi pada Kaggle Public Leaderboard sebesar 0,68053.",
        st["Abstract"]
    ))

    story.append(Paragraph(
        "<i>Kata Kunci</i>—bioakustik, klasifikasi open-set, Per-Channel Energy Normalization (PCEN), "
        "spektrum kejadian, dekopling konsensus, LightGBM, Support Vector Machine, Leave-One-Species-Out.",
        st["Keywords"]
    ))

    # =========================================================================
    # I. PENDAHULUAN
    # =========================================================================
    story.append(Paragraph("I. PENDAHULUAN", st["Heading1"]))
    story.append(Paragraph(
        "Pemantauan keanekaragaman hayati secara otomatis menggunakan perangkat perekam suara pasif di kawasan "
        "konservasi hutan menghadapi tantangan pengenalan lingkungan terbuka (<i>open-set recognition</i>) [1]. "
        "Di alam bebas, alat perekam tidak hanya menangkap suara burung target yang dipelajari model, melainkan "
        "juga suara spesies hewan lain, derau angin, hujan, serta aktivitas manusia. Oleh sebab itu, sistem "
        "klasifikasi cerdas dituntut mengenali spesies yang dikenal sekaligus memiliki mekanisme penolakan untuk "
        "menandai sinyal asing sebagai kelas <i>Unknown</i>.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Dalam kompetisi Schematics NPC Data Science 2026, peserta diberikan himpunan data latih sebanyak "
        "1.826 rekaman audio (<i>.flac</i>) yang seluruhnya berasal dari tiga spesies burung dikenal, yakni "
        "<i>Y</i><sub>known</sub> = {<i>Bondol Jawa</i>, <i>Cendrawasih</i>, <i>Kutilang</i>}. Sebaliknya, pada "
        "himpunan data uji sebanyak 814 rekaman audio, model harus mengklasifikasikan rekaman ke dalam empat "
        "kemungkinan label, yaitu <i>Y</i><sub>test</sub> = {<i>Bondol Jawa</i>, <i>Cendrawasih</i>, <i>Kutilang</i>, "
        "<i>Unknown</i>}. Kinerja model dievaluasi menggunakan metrik <b>Macro-F1 4-kelas</b> yang memberikan "
        "bobot seimbang (masing-masing 25%) bagi ketiga spesies dikenal dan kelas <i>Unknown</i>.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Berdasarkan eksplorasi awal terhadap data kompetisi, kami mengidentifikasi tiga tantangan mendasar yang "
        "harus diselesaikan secara berurutan:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Homogenitas Kelompok Sumber Rekaman (Source Group)</i>: Seluruh 15 kelompok sumber rekaman di "
        "data latih bersifat murni memuat satu spesies tunggal (0 kelompok campuran). Apabila validasi silang "
        "dilakukan dengan pembagian acak biasa (<i>Stratified K-Fold</i>), potongan rekaman dari sesi atau "
        "lokasi yang sama akan bocor antara himpunan latih dan validasi (<i>background noise leakage</i>). Model "
        "berisiko menghafal akustik mikrofon daripada suara kicauan burung, sehingga evaluasi model wajib dipisahkan "
        "secara ketat lintas kelompok sumber.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Ketimpangan Kelas yang Tajam</i>: Komposisi data latih sangat tidak seimbang: Bondol Jawa mendominasi "
        "dengan 1.124 klip (61,56%) dan Kutilang memuat 619 klip (33,90%), sedangkan Cendrawasih hanya memiliki "
        "83 klip (4,55%) yang berasal dari 4 kelompok sumber saja.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Ketiadaan Contoh Kelas Unknown pada Data Latih</i>: Karena tidak ada satu pun contoh kelas "
        "<i>Unknown</i> di data latih, formulasi penolakan dan kalibrasi ambang batas keyakinan (&tau;) harus "
        "dirancang murni melalui simulasi yang tidak memanfaatkan data uji.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "Untuk menjawab ketiga tantangan tersebut, kami membangun alur pemodelan terintegrasi: pertama, kami "
        "merancang skema validasi deterministik 4-lipatan kelompok (<i>4-Fold Group-Balanced Split</i>) berbasis "
        "pemisahan <i>source_group</i> tanpa kebocoran; kedua, kami mengekstraksi 384 fitur audio menggunakan "
        "pustaka <i>librosa</i> [2] berbasis normalisasi Per-Channel Energy Normalization (PCEN) [3] pada laju "
        "sampel 22.050 Hz yang menggabungkan 320 statistik waktu dan 64 spektrum kejadian (<i>event spectrum</i>) "
        "pada 15% kerangka waktu berenergi 1–9 kHz tertinggi; ketiga, kami menerapkan arsitektur terdekoplasi "
        "<b>D1_Consensus</b> yang menyerahkan pemilihan label spesies dikenal kepada LightGBM [4], sedangkan "
        "perhitungan skor keyakinan penolakan open-set dihitung dari probabilitas konsensus bersama RBF-SVC [5]; "
        "serta keempat, kami mengkalibrasi ambang batas penolakan open-set (&tau; = 0,9076) melalui simulasi "
        "<i>Leave-One-Species-Out</i> (LOSO). Pendekatan ini menghasilkan Macro-F1 OOF tertutup sebesar 0,8766 "
        "dan meraih skor Public Leaderboard sebesar 0,68053.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Kecerdasan buatan digunakan sebagai alat bantu penulisan naskah dan eksplorasi kode; seluruh metodologi, "
        "analisis data, dan kesimpulan ilmiah dipertanggungjawabkan sepenuhnya oleh tim peneliti.",
        st["BodyText"]
    ))

    # =========================================================================
    # II. EKSPLORASI DATA DAN STRATEGI VALIDASI
    # =========================================================================
    story.append(Paragraph("II. EKSPLORASI DATA DAN STRATEGI VALIDASI", st["Heading1"]))
    story.append(Paragraph("A. Karakteristik Audio Mentah dan Justifikasi Resampling ke 22,05 kHz", st["Heading2"]))
    story.append(Paragraph(
        "Dataset kompetisi Schematics NPC Data Science 2026 menyediakan berkas audio dalam format <i>.flac</i> "
        "dengan laju pencuplikan bawaan 48.000 Hz (48 kHz), stereo dua kanal, kedalaman 24-bit PCM, dan durasi "
        "berkisar antara 5 hingga 15 detik. Karakteristik durasi dan format ini serupa antara himpunan data "
        "latih dan data uji.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Berdasarkan pemeriksaan sifat fisik bioakustik suara burung pengicau target (<i>Passeriformes</i>), kami "
        "memutuskan untuk melakukan pra-pemrosesan awal berupa konversi ke kanal tunggal (<i>mono = True</i>) dan "
        "penurunan laju sampel (<i>downsampling</i>) menjadi <b>22.050 Hz (22,05 kHz)</b>. Keputusan ini didasari "
        "oleh tiga pertimbangan utama:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Kesesuaian Rentang Frekuensi Bioakustik</i>: Energi vokal kicauan burung target (<i>Bondol Jawa</i>, "
        "<i>Kutilang</i>, dan <i>Cendrawasih</i>) secara dominan terkonsentrasi pada rentang frekuensi 1.000 Hz "
        "hingga 9.000 Hz (1–9 kHz). Berdasarkan teorema pencuplikan Nyquist, laju sampel 22.050 Hz menetapkan "
        "frekuensi batas tertinggi pada <i>f</i><sub>Nyquist</sub> = <i>sr</i> / 2 = 11.025 Hz. Frekuensi batas "
        "11.025 Hz ini sudah sepenuhnya mencakup pita vokal utama beserta harmonik atas kicauan burung tanpa ada "
        "risiko distorsi lipatan frekuensi (<i>aliasing</i>). Frekuensi di atas 11 kHz pada rekaman lapangan "
        "umumnya hanya memuat derau termal mikrofon atau desis dedaunan yang tidak informatif bagi pengenalan spesies.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Efisiensi Beban Komputasi</i>: Menurunkan laju sampel dari 48 kHz ke 22,05 kHz memangkas panjang "
        "sekuens waktu sinyal sebesar lebih dari 54%. Reduksi ini secara langsung mempercepat kalkulasi Short-Time "
        "Fourier Transform (STFT) dan pemrosesan matriks PCEN, memungkinkan ekstraksi seluruh 2.640 berkas latih "
        "dan uji tuntas dalam waktu 62,31 detik.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Penyatuan Kanal Stereo ke Mono</i>: Perbedaan orientasi mikrofon atau jarak relatif burung ke "
        "perekam stereo pasif menghasilkan variasi amplitudo antarkanal yang tidak konsisten lintas sesi perekaman. "
        "Merata-ratakan kedua kanal stereo menjadi mono menghasilkan representasi energi yang lebih stabil dan "
        "mencegah model menghafal artefak arah datang suara.",
        st["bulletlist"]
    ))

    story.append(Paragraph("B. Ketimpangan Kelas Ekstrem dan Homogenitas Kelompok Sumber", st["Heading2"]))
    story.append(Paragraph(
        "Eksplorasi metadata data latih pada Sel 2 hingga Sel 4 di notebook mengungkap dua karakteristik "
        "struktural penting yang secara langsung menentukan arah perancangan validasi dan pemodelan:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Ketimpangan Jumlah Sampel Antar-Spesies</i>: Dari total 1.826 rekaman latih, sebaran jumlah klip "
        "per spesies adalah Bondol Jawa sebanyak 1.124 klip (61,56%), Kutilang sebanyak 619 klip (33,90%), dan "
        "Cendrawasih sebanyak 83 klip (4,55%). Rasio ketimpangan antara kelas mayoritas (Bondol Jawa) dan kelas "
        "minoritas (Cendrawasih) mencapai <b>13,5 : 1</b>. Ketimpangan yang tajam ini menuntut penanganan khusus "
        "agar model tidak mengalami degradasi performa pada kelas minoritas, mengingat metrik kompetisi adalah "
        "Macro-F1 4-kelas yang memberikan bobot setara (masing-masing 25%) bagi seluruh kelas termasuk <i>Unknown</i>.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Homogenitas Penuh Kelompok Sumber Rekaman (Source Group)</i>: Setiap baris pada <i>train/metadata.csv</i> "
        "memuat kolom <i>source_group</i> berupa kode <i>hash</i> SHA-256 yang menandai sesi atau lokasi perekaman "
        "lapangan. Pemeriksaan pada Sel 3 notebook menghasilkan dua fakta penting: terdapat <b>15 kelompok sumber "
        "rekaman unik</b> di seluruh data latih, dan terdapat <b>0 kelompok sumber yang memuat lebih dari satu spesies</b>. "
        "Artinya, setiap <i>source_group</i> bersifat 100% murni memuat satu spesies tunggal (Bondol Jawa terbagi "
        "ke dalam 7 kelompok sumber, Kutilang 4 kelompok, dan Cendrawasih 4 kelompok). Lebih lanjut, ukuran kelompok "
        "sumber sangat bervariasi: kelompok terbesar <i>d20bbb9d...</i> memuat 336 klip Bondol Jawa, sedangkan "
        "kelompok terkecil <i>d7bc3d5b...</i> hanya memuat 3 klip Cendrawasih. Lima kelompok sumber terbesar mencakup "
        "1.088 klip atau <b>59,58%</b> dari keseluruhan data latih (Gambar 1).",
        st["bulletlist"]
    ))

    story.append(add_ieee_figure(
        "report/images/fig1_eda_distribution.png",
        "Gambar 1. Eksplorasi metadata data latih (1.826 klip). (a) Perbandingan jumlah sampel antar-spesies. "
        "(b) Ukuran 15 source_group yang masing-masing murni terdiri atas satu spesies. (c) Kurva kumulatif "
        "konsentrasi sampel per kelompok sumber. (d) Distribusi sampel per kelas pada skema 4-Lipatan Kelompok Terseimbang.",
        st, width=COL_W, height=192
    ))

    story.append(Paragraph(
        "Fakta bahwa setiap kelompok sumber bersifat murni satu spesies membawa konsekuensi metodologis yang "
        "besar. Apabila validasi silang dilakukan dengan pembagian acak biasa (<i>Stratified K-Fold</i>), potongan "
        "audio dari sesi perekaman yang sama akan tersebar ke data latih dan data validasi secara bersamaan. "
        "Akibatnya, model akan menghafal karakteristik derau latar mikrofon atau dengung statis lokasi "
        "(<i>background noise leakage</i>), menghasilkan estimasi validasi yang sangat optimis semu, namun kemudian "
        "gagal saat dievaluasi pada rekaman baru di data uji. Oleh sebab itu, evaluasi model wajib dilakukan "
        "secara utuh lintas kelompok sumber (<i>cross-source evaluation</i>).",
        st["BodyText"]
    ))

    story.append(Paragraph("C. Strategi Validasi: Deterministic 4-Fold Group-Balanced Split", st["Heading2"]))
    story.append(Paragraph(
        "Pemisahan data berbasis kelompok rekaman tidak dapat dilakukan menggunakan algoritma <i>GroupKFold</i> "
        "standar dari pustaka scikit-learn. Karena Cendrawasih hanya memiliki 4 kelompok sumber dengan jumlah "
        "sampel yang timpang (3, 16, 29, dan 35 klip), pembagian kelompok secara otomatis berisiko mengumpulkan "
        "kelompok Cendrawasih hanya pada sebagian lipatan saja, sehingga ada lipatan validasi yang tidak memiliki "
        "sampel uji Cendrawasih sama sekali.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Untuk mengatasi kendala ini, kami merancang pemetaan partisi deterministik <b>4-Fold Group-Balanced Split</b> "
        "pada Sel 3 dan Sel 4 notebook dengan aturan perancangan: (1) keempat kelompok sumber Cendrawasih dialokasikan "
        "tepat satu kelompok pada masing-masing lipatan validasi (Lipatan 0 mendapat 3 klip, Lipatan 1 mendapat 16 klip, "
        "Lipatan 2 mendapat 29 klip, dan Lipatan 3 mendapat 35 klip); (2) kelompok-kelompok sumber Bondol Jawa dan "
        "Kutilang didistribusikan sedemikian rupa sehingga jumlah total rekaman per lipatan berada pada rentang yang "
        "seimbang, yakni antara <b>449 hingga 471 klip</b>; serta (3) tidak ada satu pun dari ke-15 <i>source_group</i> "
        "yang terbagi antara himpunan latih dan himpunan validasi (0 kebocoran kelompok). Distribusi rinci skema partisi "
        "ini disajikan pada Tabel I.",
        st["BodyText"]
    ))

    t1_data = [
        [
            Paragraph("<b>Lipatan</b>", st["tablecolhead"]),
            Paragraph("<b>Prefix Hash source_group</b>", st["tablecolhead"]),
            Paragraph("<b>Bondol</b>", st["tablecolhead"]),
            Paragraph("<b>Cendra</b>", st["tablecolhead"]),
            Paragraph("<b>Kutilang</b>", st["tablecolhead"]),
            Paragraph("<b>Total</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("0", st["tablecopy_c"]),
            Paragraph("d20bbb, d7bc3d, 0d9c30 (3 grup)", st["tablecopy"]),
            Paragraph("336", st["tablecopy_c"]),
            Paragraph("3", st["tablecopy_c"]),
            Paragraph("132", st["tablecopy_c"]),
            Paragraph("471", st["tablecopy_c"]),
        ],
        [
            Paragraph("1", st["tablecopy_c"]),
            Paragraph("6b8570, feb851, 660c17, 81b28e (4 grup)", st["tablecopy"]),
            Paragraph("290", st["tablecopy_c"]),
            Paragraph("16", st["tablecopy_c"]),
            Paragraph("143", st["tablecopy_c"]),
            Paragraph("449", st["tablecopy_c"]),
        ],
        [
            Paragraph("2", st["tablecopy_c"]),
            Paragraph("c04cd5, 347254, 6895fb, 81213a (4 grup)", st["tablecopy"]),
            Paragraph("258", st["tablecopy_c"]),
            Paragraph("29", st["tablecopy_c"]),
            Paragraph("166", st["tablecopy_c"]),
            Paragraph("453", st["tablecopy_c"]),
        ],
        [
            Paragraph("3", st["tablecopy_c"]),
            Paragraph("90eace, 100f6c, 8a3900, e6af04 (4 grup)", st["tablecopy"]),
            Paragraph("240", st["tablecopy_c"]),
            Paragraph("35", st["tablecopy_c"]),
            Paragraph("178", st["tablecopy_c"]),
            Paragraph("453", st["tablecopy_c"]),
        ],
        [
            Paragraph("<b>Total</b>", st["tablecopy_c"]),
            Paragraph("<b>15 source_group unik (0 bocor)</b>", st["tablecopy"]),
            Paragraph("<b>1.124</b>", st["tablecopy_c"]),
            Paragraph("<b>83</b>", st["tablecopy_c"]),
            Paragraph("<b>619</b>", st["tablecopy_c"]),
            Paragraph("<b>1.826</b>", st["tablecopy_c"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL I",
        "DISTRIBUSI SAMPEL DAN KELOMPOK SUMBER PADA 4-LIPATAN KELOMPOK TERSEIMBANG (OUTPUT SEL 3 NOTEBOOK)",
        t1_data,
        [28, 93.9, 29, 29, 36, 28],
        st
    ))

    story.append(Paragraph(
        "Partisi validasi ini disimpan secara permanen ke dalam berkas <i>outputs/folds.csv</i> pada Sel 4 notebook. "
        "Integritas berkas dikunci dengan tanda tangan <i>hash</i> MD5: <b>4fbbbd8a8453a89f017384527e783b36</b>. "
        "Skema partisi deterministik ini menjadi fondasi tunggal bagi seluruh evaluasi OOF, ekstraksi fitur, studi "
        "ablasi, perbandingan model, dan kalibrasi open-set pada tahap-tahap berikutnya.",
        st["BodyText"]
    ))

    # =========================================================================
    # III. PREPROCESSING AUDIO DAN REKAYASA FITUR
    # =========================================================================
    story.append(Paragraph("III. PREPROCESSING AUDIO DAN REKAYASA FITUR", st["Heading1"]))
    story.append(Paragraph("A. Pembersihan Sinyal, Resampling, dan Normalisasi Spektrogram PCEN", st["Heading2"]))
    story.append(Paragraph(
        "Rekaman audio lapangan yang disediakan dalam kompetisi memiliki format gelombang tak terkompresi beresolusi "
        "48 kHz, stereo, dengan kedalaman 24-bit PCM. Untuk mengurangi beban komputasi sekaligus menyeragamkan "
        "representasi akustik, fungsi <i>extract_features_v2</i> pada Sel 5 di notebook menjalankan tahapan pra-pemrosesan awal:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Penyelarasan Kanal dan Laju Sampel</i>: Audio dimuat sebagai kanal tunggal (<i>mono = True</i>) dengan "
        "merata-ratakan kedua kanal stereo, lalu diturunkan laju sampelnya (<i>resampling</i>) menjadi <i>sr</i> = 22.050 Hz. "
        "Batas frekuensi analisis tertinggi berada pada <i>f</i><sub>max</sub> = 11.025 Hz. Apabila panjang berkas audio "
        "kurang dari langkah pergeseran jendela (<i>hop length</i> = 256 sampel), sinyal diberi bantalan nol "
        "(<i>zero-padding</i>) hingga mencapai panjang minimum 256 sampel.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Spektrogram Mel Magnitudo Linier</i>: Sinyal waktu ditransformasikan ke domain waktu-frekuensi menggunakan "
        "Short-Time Fourier Transform (STFT) yang diproyeksikan ke skala Mel menggunakan parameter: ukuran jendela FFT "
        "<i>n_fft</i> = 2.048 sampel (~92,9 ms pada 22.050 Hz), langkah pergeseran <i>hop_length</i> = 256 sampel (~11,6 ms, "
        "menghasilkan tumpang tindih jendela 87,5%), jumlah pita Mel <i>n_mels</i> = 64 pita pada rentang 0 hingga 11.025 Hz, "
        "dan eksponen daya <i>power</i> = 1,0 (menghasilkan matriks magnitudo linier <b>S</b> &isin; &real;<sup>64 &times; T</sup>).",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Normalisasi Energi per Kanal (PCEN)</i>: Pada rekaman bioakustik luar ruangan, spektrogram Log-Mel "
        "konvensional sering mengalami distorsi akibat derau stasioner lingkungan berenergi tinggi. Untuk meredam gangguan "
        "tersebut, kami menerapkan transformasi <i>Per-Channel Energy Normalization</i> (PCEN) [3] melalui fungsi <i>librosa.pcen</i>:",
        st["bulletlist"]
    ))

    story.append(make_ieee_equation(
        "PCEN(<i>t, f</i>) = [ <i>S</i>(<i>t, f</i>) / (&epsilon; + <i>M</i>(<i>t, f</i>))<sup>&alpha;</sup> + &delta; ]<sup><i>r</i></sup> &minus; &delta;<sup><i>r</i></sup>",
        "(1)", st
    ))
    story.append(make_ieee_equation(
        "<i>M</i>(<i>t, f</i>) = (1 &minus; <i>s</i>) <i>M</i>(<i>t</i> &minus; 1, <i>f</i>) + <i>s S</i>(<i>t, f</i>)",
        "(2)", st
    ))

    story.append(Paragraph(
        "dengan <i>S</i>(<i>t, f</i>) menyatakan magnitudo linier pada kerangka waktu <i>t</i> dan pita frekuensi Mel <i>f</i>. "
        "Penaksir aras derau latar <i>M</i>(<i>t, f</i>) dihitung menggunakan filter perata autoregresif. Pembagian terhadap "
        "penaksir derau <i>M</i>(<i>t, f</i>) berfungsi sebagai pengatur penguatan otomatis (<i>automatic gain control</i>) "
        "yang meredam komponen energi konstan dan mempertegas transien kicauan burung yang muncul mendadak (Gambar 2).",
        st["BodyTextNoIndent"]
    ))

    story.append(add_ieee_figure(
        "report/images/fig2_spectrogram_pcen_bioacoustics.png",
        "Gambar 2. Spektrogram PCEN yang diekstraksi pada sr = 22.050 Hz, n_mels = 64, n_fft = 2.048, "
        "hop_length = 256, dan power = 1,0 untuk (a) Bondol Jawa, (b) Cendrawasih, (c) Kutilang, serta "
        "(d) sampel uji. Garis putus-putus putih menandai pita vokal 1.000–9.000 Hz.",
        st, width=COL_W, height=180
    ))

    story.append(Paragraph(
        "Secara konseptual dalam dokumentasi pustaka <i>librosa</i> [2], fungsi PCEN diasumsikan menerima sinyal audio pada "
        "skala bilangan bulat (orde magnitudo integer 16-bit atau 32-bit). Sementara itu, fungsi pemuatan audio <i>librosa.load</i> "
        "secara bawaan menormalkan gelombang suara ke rentang amplitudo riil [&minus;1,0, +1,0], sehingga magnitudo Mel "
        "<i>S</i>(<i>t, f</i>) berada pada skala desimal kecil (10<sup>&minus;4</sup> hingga 1,0). Fungsi <i>extract_features_v2</i> "
        "menerapkan parameter bawaan PCEN (<i>gain=0.98, bias=2.0, power=0.5, eps=1e-6</i>) langsung pada sinyal berskala "
        "[&minus;1, 1] tanpa pengali skala amplitudo tambahan. Pengaruh perbedaan skala masukan ini terhadap efektivitas kompresi "
        "dinamis PCEN tidak kami ablasi secara terpisah dalam penelitian ini.",
        st["BodyText"]
    ))

    story.append(Paragraph("B. Komposisi Vektor 384 Fitur", st["Heading2"]))
    story.append(Paragraph(
        "Durasi rekaman audio di lapangan sangat bervariasi (antara 5 hingga 15 detik), di mana kicauan burung kerap kali hanya "
        "berlangsung singkat di sebagian kecil kerangka waktu. Pengambilan nilai rata-rata sederhana di sepanjang rekaman "
        "berisiko menenggelamkan ciri khas vokal burung ke dalam derau hening. Oleh karena itu, kami merancang representasi "
        "<b>384 dimensi bertipe float32</b> yang menggabungkan dua blok informasi komplementer:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Blok Ringkasan Statistik PCEN (320 Fitur, Indeks 0–319)</i>: Untuk setiap pita dari ke-64 pita Mel pada matriks "
        "PCEN berukuran (64 &times; <i>T</i>), dihitung lima metrik statistik deskriptif di sepanjang sumbu waktu: nilai rata-rata "
        "(<i>mean</i>, 64 fitur), simpangan baku (<i>std</i>, 64 fitur), persentil ke-90 (<i>p90</i>, 64 fitur), persentil ke-99 "
        "(<i>p99</i>, 64 fitur), dan nilai maksimum (<i>max</i>, 64 fitur). Kelima ringkasan statistik ini menghasilkan vektor "
        "berukuran 64 &times; 5 = <b>320 dimensi</b>.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Blok Spektrum Kejadian (Event Spectrum, 64 Fitur, Indeks 320–383)</i>: Blok kedua dirancang untuk menangkap bentuk "
        "spektrum frekuensi persis pada saat aktivitas vokal burung sedang berlangsung, dengan mengisolasi kerangka waktu berenergi "
        "tinggi. Pertama, frekuensi tengah dari ke-64 pita Mel dihitung via <i>librosa.mel_frequencies(n_mels=64, fmin=0, fmax=11025)</i>. "
        "Dipilih indeks pita yang frekuensi tengahnya berada pada rentang vokal utama burung: "
        "band<sub>1–9k</sub> = { <i>f</i> | 1.000 Hz &le; mel_frequencies(<i>f</i>) &le; 9.000 Hz }. Perlu dicatat bahwa titik-titik "
        "frekuensi tengah pada skala Mel terdistribusi secara diskret dan nonlinier, sehingga rentang 1.000–9.000 Hz merupakan "
        "pendekatan pita diskret terdekat (<i>closest bin approximation</i>), bukan filter analog berbatas potong tajam. Kedua, "
        "energi PCEN pada pita 1–9 kHz dijumlahkan untuk membentuk kurva deteksi energi: <i>E</i><sub>1–9k</sub>(<i>t</i>) = "
        "&Sigma;<sub><i>f</i> &isin; band<sub>1–9k</sub></sub> PCEN(<i>f, t</i>). Ketiga, ditentukan ambang pencuplikan sebanyak "
        "<i>K</i> = max(1, ceil(0,15 &times; <i>T</i>)) kerangka waktu teratas yang memiliki nilai <i>E</i><sub>1–9k</sub>(<i>t</i>) terbesar. "
        "Akhirnya, nilai PCEN pada seluruh 64 pita Mel dirata-ratakan khusus pada kerangka waktu aktif tersebut:",
        st["bulletlist"]
    ))

    story.append(make_ieee_equation(
        "<b>e</b><sub>evt</sub>(<i>f</i>) = (1 / <i>K</i>) &Sigma;<sub><i>t</i> &isin; <i>T</i><sub>top</sub></sub> PCEN(<i>f, t</i>), &nbsp; <i>f</i> &isin; {0, 1, ..., 63}",
        "(3)", st
    ))

    story.append(Paragraph(
        "Penggabungan blok statistik (320 fitur) dan blok kejadian (64 fitur) menghasilkan vektor utuh berukuran <b>384 dimensi</b> "
        "sebagaimana dirinci pada Tabel II.",
        st["BodyTextNoIndent"]
    ))

    t2_data = [
        [
            Paragraph("<b>Blok Fitur</b>", st["tablecolhead"]),
            Paragraph("<b>Indeks</b>", st["tablecolhead"]),
            Paragraph("<b>Dim</b>", st["tablecolhead"]),
            Paragraph("<b>Deskripsi Teknis pada Kode (Sel 5 Notebook)</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("PCEN Mean", st["tablecopy"]),
            Paragraph("0–63", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.mean(pcen_S, axis=1); profil energi spektral rata-rata per pita", st["tablecopy"]),
        ],
        [
            Paragraph("PCEN Std", st["tablecopy"]),
            Paragraph("64–127", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.std(pcen_S, axis=1); variasi dinamika modulasi temporal per pita", st["tablecopy"]),
        ],
        [
            Paragraph("PCEN P90", st["tablecopy"]),
            Paragraph("128–191", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.percentile(pcen_S, 90, axis=1); aras energi vokal aktif", st["tablecopy"]),
        ],
        [
            Paragraph("PCEN P99", st["tablecopy"]),
            Paragraph("192–255", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.percentile(pcen_S, 99, axis=1); estimasi puncak energi tahan pencilan", st["tablecopy"]),
        ],
        [
            Paragraph("PCEN Max", st["tablecopy"]),
            Paragraph("256–319", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.max(pcen_S, axis=1); amplitudo puncak absolut kanal", st["tablecopy"]),
        ],
        [
            Paragraph("Event Spectrum", st["tablecopy"]),
            Paragraph("320–383", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("Rata-rata 64 pita Mel pada 15% kerangka waktu berenergi 1–9 kHz tertinggi", st["tablecopy"]),
        ],
        [
            Paragraph("<b>Total Vektor</b>", st["tablecopy"]),
            Paragraph("<b>0–383</b>", st["tablecopy_c"]),
            Paragraph("<b>384</b>", st["tablecopy_c"]),
            Paragraph("<b>Vektor gabungan float32 (sr=22.050 Hz, n_mels=64, hop=256)</b>", st["tablecopy"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL II",
        "KOMPOSISI 384 FITUR AUDIO PADA FUNGSI EXTRACT_FEATURES_V2",
        t2_data,
        [52, 34, 22, 135.9],
        st
    ))

    story.append(Paragraph("C. Verifikasi Determinisme Ekstraksi dan Pemeriksaan Diagnostik", st["Heading2"]))
    story.append(Paragraph(
        "Ekstraksi fitur secara paralel terhadap 1.826 berkas latih dan 814 berkas uji pada Sel 6 notebook selesai dalam waktu "
        "<b>62,31 detik</b>. Proses ini menghasilkan matriks fitur latih berukuran (1.826 &times; 384) dan matriks fitur uji "
        "berukuran (814 &times; 384) tanpa ada nilai yang hilang (0 NaN dan 0 Inf). Uji determinisme berulang terhadap 20 berkas audio "
        "acak (<i>SEED = 42</i>) menghasilkan selisih absolut maksimum sebesar <b>1,19 &times; 10<sup>&minus;7</sup></b>. Selisih "
        "yang sangat kecil ini berada di batas presisi <i>floating point single-precision</i> (jauh di bawah ambang batas 10<sup>&minus;5</sup>), "
        "mengonfirmasi bahwa ekstraksi berjalan secara deterministik. Pemeriksaan kesehatan fitur pada Sel 9 notebook mencatat "
        "<b>0 kolom konstan</b> dari ke-64 fitur kejadian, dengan nilai korelasi linear maksimum terhadap rata-rata PCEN global "
        "sebesar <b>0,9231</b>, menunjukkan bahwa blok kejadian membawa informasi pelengkap yang bermanfaat.",
        st["BodyText"]
    ))

    story.append(Paragraph("D. Studi Ablasi Blok Fitur Resmi pada Lipatan Terkunci", st["Heading2"]))
    story.append(Paragraph(
        "Untuk mengevaluasi kontribusi masing-masing blok fitur secara objektif, Sel 9 di notebook menjalankan studi ablasi resmi pada "
        "partisi 4-lipatan kelompok yang sama (<i>outputs/folds.csv</i>). Pengujian dilakukan menggunakan model tolok ukur terstandardisasi "
        "<i>StandardScaler</i> dan <i>LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=42)</i>. Hasil "
        "ablasi disajikan pada Tabel III.",
        st["BodyText"]
    ))

    t3_data = [
        [
            Paragraph("<b>Konfigurasi Representasi</b>", st["tablecolhead"]),
            Paragraph("<b>Dimensi</b>", st["tablecolhead"]),
            Paragraph("<b>Bondol</b>", st["tablecolhead"]),
            Paragraph("<b>Cendra</b>", st["tablecolhead"]),
            Paragraph("<b>Kutilang</b>", st["tablecolhead"]),
            Paragraph("<b>Closed Macro-F1</b>", st["tablecolhead"]),
            Paragraph("<b>Status Evaluasi</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("PCEN Saja", st["tablecopy"]),
            Paragraph("320", st["tablecopy_c"]),
            Paragraph("0,9537", st["tablecopy_c"]),
            Paragraph("0,6215", st["tablecopy_c"]),
            Paragraph("0,9426", st["tablecopy_c"]),
            Paragraph("0,8393", st["tablecopy_c"]),
            Paragraph("Baseline statistik global", st["tablecopy"]),
        ],
        [
            Paragraph("Kejadian Saja", st["tablecopy"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("0,8716", st["tablecopy_c"]),
            Paragraph("0,3082", st["tablecopy_c"]),
            Paragraph("0,8588", st["tablecopy_c"]),
            Paragraph("0,6795", st["tablecopy_c"]),
            Paragraph("Buruk tanpa konteks global", st["tablecopy"]),
        ],
        [
            Paragraph("<b>Gabungan v2</b>", st["tablecopy"]),
            Paragraph("<b>384</b>", st["tablecopy_c"]),
            Paragraph("<b>0,9586</b>", st["tablecopy_c"]),
            Paragraph("<b>0,6474</b>", st["tablecopy_c"]),
            Paragraph("<b>0,9391</b>", st["tablecopy_c"]),
            Paragraph("<b>0,8484*</b>", st["tablecopy_c"]),
            Paragraph("<b>Diterima (+2,59 poin pada Cendra)</b>", st["tablecopy"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL III",
        "HASIL STUDI ABLASI BLOK FITUR PADA LIPATAN VALIDASI TERKUNCI (OUTPUT SEL 9 NOTEBOOK)",
        t3_data,
        [66, 26, 27, 27, 30, 31, 36.9],
        st,
        footnote_text="*Catatan: Pada evaluasi awal bertipe presisi float32 (Sel 9) model mencatat Macro-F1 0,8484; saat dievaluasi menggunakan presisi float64 pada Sel 10–11 bernilai 0,8508."
    ))

    story.append(Paragraph(
        "Penggunaan 64 fitur spektrum kejadian saja menghasilkan Macro-F1 yang rendah (0,6795), terutama disebabkan oleh "
        "anjloknya F1 Cendrawasih ke 0,3082 akibat hilangnya konteks durasi dan variasi modulasi temporal global. Sebaliknya, "
        "penggabungan blok statistik PCEN (320 dimensi) dan blok spektrum kejadian (64 dimensi) meningkatkan Macro-F1 dari 0,8393 "
        "menjadi <b>0,8484</b> (+0,0091). Peningkatan performa ini didorong kuat oleh lonjakan F1 pada kelas minoritas Cendrawasih, "
        "yakni naik dari 0,6215 ke <b>0,6474</b> (+0,0259 atau <b>+2,59 poin persentase</b>). Vektor gabungan 384 dimensi resmi "
        "kami tetapkan sebagai representasi final seluruh eksperimen pemodelan.",
        st["BodyText"]
    ))

    # =========================================================================
    # IV. PEMODELAN DAN DEKOPLING KONSENSUS
    # =========================================================================
    story.append(Paragraph("IV. PEMODELAN DAN DEKOPLING KONSENSUS", st["Heading1"]))
    story.append(Paragraph("A. Rasional Pemilihan Algoritma dan Sifat Ruang Keputusan", st["Heading2"]))
    story.append(Paragraph(
        "Dalam klasifikasi akustik lingkungan terbuka, model pembelajaran mesin menghadapi dua tuntutan yang kerap saling "
        "bertolak belakang: memisahkan spesies yang berkerabat dekat pada ruang tertutup (<i>closed-set discrimination</i>) dan "
        "mengenali batas sebaran data latih untuk menolak sampel asing (<i>open-set rejection</i>). Untuk mengatasi tantangan ini, "
        "kami mengevaluasi tiga keluarga model dengan karakteristik geometris bidang keputusan yang berbeda:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Regresi Logistik Terstandardisasi (v2_current — Pembanding Linier)</i>: Sebagai tolok ukur dasar, kami menerapkan "
        "model linier menggunakan <i>StandardScaler</i> dan <i>LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, "
        "random_state=42)</i>. Pemisah hiperbidang linier memberikan interpretabilitas tinggi, namun memiliki keterbatasan mendasar "
        "dalam memodelkan interaksi nonlinier antar-pita energi frekuensi, menghasilkan Macro-F1 OOF sebesar 0,8508 dan akurasi 0,0000 "
        "pada kelompok rekaman Cendrawasih terkecil (<i>d7bc3d5b...</i>).",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>LightGBM (C1 — Pohon Keputusan Gradient Boosting)</i>: Kami memilih LightGBM (<i>LGBMClassifier</i>) [4] karena "
        "keunggulannya dalam menangani data tabular hasil ekstraksi fitur statistik. Pohon keputusan membagi ruang fitur secara "
        "ortogonal menggunakan ambang batas pada fitur individual, sangat efektif dalam menangkap kombinasi profil energi dan puncak "
        "spektrum kicauan. Pada validasi OOF, C1 mencatatkan Macro-F1 tertinggi sebesar 0,8766 dan F1 Cendrawasih sebesar 0,7308. Akan "
        "tetapi, partisi ruang ortogonal membentang tanpa batas hingga ke daerah kosong (<i>unbounded partition</i>), membuat "
        "probabilitas <i>softmax</i> pohon keputusan cenderung memberikan keyakinan palsu yang tinggi (<i>overconfident</i>) pada "
        "sampel anomali atau spesies asing (AUROC deteksi Unknown rata-rata 0,8690; minimum 0,8370).",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Support Vector Classifier Kernel RBF (C2 — Pendukung Lokal Spasial)</i>: Untuk mengimbangi kelemahan pohon keputusan "
        "pada sampel terbuka, kami memilih Support Vector Machine dengan fungsi kernel basis radial (RBF) [5]:",
        st["bulletlist"]
    ))

    story.append(make_ieee_equation(
        "<i>K</i>(<b>x</b>, <b>x</b>') = exp(&minus;&gamma; ||<b>x</b> &minus; <b>x</b>'||<sup>2</sup>)",
        "(4)", st
    ))

    story.append(Paragraph(
        "Kernel Gaussian memiliki sifat dukungan lokal (<i>compact local support</i>): nilai kemiripan meluruh secara eksponensial "
        "menuju nol seiring bertambahnya jarak Euclidean dari titik-titik data latih. Karakteristik ini membuat SVC sangat peka dalam "
        "mengenali sampel yang berada di luar distribusi latih, menghasilkan AUROC deteksi Unknown yang tinggi (rata-rata 0,8855; minimum "
        "0,8666). Namun demikian, margin pemisah RBF yang halus kurang tajam dalam memisahkan kelas minoritas Cendrawasih yang "
        "bertetangga dekat dengan Kutilang, sehingga F1 Cendrawasih turun ke 0,6415 dan Macro-F1 tertutup menjadi 0,8450.",
        st["BodyTextNoIndent"]
    ))

    story.append(Paragraph("B. Transparansi Asal Hiperparameter", st["Heading2"]))
    story.append(Paragraph(
        "Sesuai komitmen keterbukaan ilmiah dan batasan kompetisi tanpa <i>AutoML</i>, seluruh hiperparameter model ditetapkan di "
        "muka (<i>a priori</i>) berdasarkan pertimbangan teoretis dan praktik rekayasa baku, bukan hasil dari pencarian otomatis "
        "(<i>hyperparameter tuning</i>) berulang kali:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>LightGBM (C1)</i>: Sebagaimana terdokumentasi dalam dokumen preregistrasi (<i>logs/step_06_07_prereg.md</i> Bab 3), "
        "konfigurasi <i>n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, "
        "class_weight='balanced', random_state=42</i> ditetapkan secara langsung tanpa pencarian grid (<i>untuned</i>). Nilai "
        "<i>num_leaves=15</i> sengaja dibatasi kecil (jauh di bawah nilai bawaan 31) guna mencegah pohon menghafal derau pada dataset "
        "berukuran 1.826 sampel. Parameter <i>colsample_bytree=0.5</i> memaksa setiap pemisahan pohon hanya mempertimbangkan 50% fitur "
        "acak, mendorong model mempelajari kombinasi lintas pita frekuensi, sementara <i>subsample=0.8</i> memberikan regularisasi tambahan.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>SVC RBF (C2)</i>: Konfigurasi <i>C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', "
        "random_state=42</i> ditetapkan langsung dari praktik umum SVM kernel. Nilai <i>C=3,0</i> memberikan penalti pelanggaran margin "
        "yang tegas untuk mengakomodasi ketimpangan kelas, sementara estimasi probabilitas menggunakan kalibrasi sigmoid Platt bawaan "
        "scikit-learn [5].",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Fusi Konvensional (C3)</i>: Pembobotan probabilitas fusi ditetapkan simetris 0,5 <b>p</b><sub>LGBM</sub> + 0,5 "
        "<b>p</b><sub>SVC</sub> secara tetap, tanpa dilakukan pencarian bobot optimal di himpunan validasi.",
        st["bulletlist"]
    ))

    story.append(Paragraph("C. Kriteria Keputusan Preregistrasi dan Eksperimen yang Ditolak", st["Heading2"]))
    story.append(Paragraph(
        "Untuk menjaga integritas ilmiah dan menghindari bias konfirmasi (<i>p-hacking</i>), kami menetapkan kriteria keputusan "
        "tertulis pada 20 Oktober 2026 (<i>logs/step_06_07_prereg.md</i> Bab 4) sebelum menjalankan eksperimen tahap lanjut. Sebuah model "
        "atau fitur baru hanya dapat menggantikan baseline jika memenuhi tiga syarat sekaligus: (1) Macro-F1 pooled OOF (3 kelas) "
        "meningkat &ge; 0,02 (+2 poin persentase vs baseline 0,8508); (2) akurasi kelompok sumber terburuk (<i>Worst SG</i>) tidak "
        "mengalami penurunan; serta (3) nilai AUROC penolakan <i>Unknown</i> pada simulasi LOSO tidak mengalami penurunan. Semua "
        "konfigurasi yang tidak memenuhi kriteria tersebut ditolak dan dilaporkan secara transparan pada Tabel IV.",
        st["BodyText"]
    ))

    t4_data = [
        [
            Paragraph("<b>Konfigurasi Eksperimen</b>", st["tablecolhead"]),
            Paragraph("<b>Dim</b>", st["tablecolhead"]),
            Paragraph("<b>Macro F1</b>", st["tablecolhead"]),
            Paragraph("<b>Cendra</b>", st["tablecolhead"]),
            Paragraph("<b>Worst SG</b>", st["tablecolhead"]),
            Paragraph("<b>AUROC Mean</b>", st["tablecolhead"]),
            Paragraph("<b>Public LB</b>", st["tablecolhead"]),
            Paragraph("<b>Alasan Penolakan</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("W1 (Windowing 4s/2s)", st["tablecopy"]),
            Paragraph("384", st["tablecopy_c"]),
            Paragraph("0,8150", st["tablecopy_c"]),
            Paragraph("0,5529", st["tablecopy_c"]),
            Paragraph("0,0000", st["tablecopy_c"]),
            Paragraph("0,7575", st["tablecopy_c"]),
            Paragraph("—", st["tablecopy_c"]),
            Paragraph("Gagal di 3 kriteria; Macro-F1 turun 0,0358, AUROC anjlok 0,0887", st["tablecopy"]),
        ],
        [
            Paragraph("C2 (SVC_RBF Saja)", st["tablecopy"]),
            Paragraph("384", st["tablecopy_c"]),
            Paragraph("0,8450", st["tablecopy_c"]),
            Paragraph("0,6415", st["tablecopy_c"]),
            Paragraph("0,3125", st["tablecopy_c"]),
            Paragraph("0,8855", st["tablecopy_c"]),
            Paragraph("—", st["tablecopy_c"]),
            Paragraph("Macro-F1 OOF turun; pemisah RBF kurang tajam pada Cendrawasih", st["tablecopy"]),
        ],
        [
            Paragraph("C3 (Fusi Rata-rata 0,5+0,5)", st["tablecopy"]),
            Paragraph("384", st["tablecopy_c"]),
            Paragraph("0,8646", st["tablecopy_c"]),
            Paragraph("0,6968", st["tablecopy_c"]),
            Paragraph("0,3125", st["tablecopy_c"]),
            Paragraph("0,9067", st["tablecopy_c"]),
            Paragraph("—", st["tablecopy_c"]),
            Paragraph("Kenaikan Macro-F1 (+0,0138) di bawah syarat minimal &ge; 0,02", st["tablecopy"]),
        ],
        [
            Paragraph("v3_512 (Ekspansi 512 Dim)", st["tablecopy"]),
            Paragraph("512", st["tablecopy_c"]),
            Paragraph("0,8907", st["tablecopy_c"]),
            Paragraph("0,7586", st["tablecopy_c"]),
            Paragraph("0,4268", st["tablecopy_c"]),
            Paragraph("0,9073", st["tablecopy_c"]),
            Paragraph("0,64067", st["tablecopy_c"]),
            Paragraph("Skor OOF naik namun Public LB anjlok; rentan overfit open-set", st["tablecopy"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL IV",
        "RINGKASAN EKSPERIMEN YANG DITOLAK BERDASARKAN KRITERIA PREREGISTRASI",
        t4_data,
        [52, 17, 24, 24, 25, 27, 24, 50.9],
        st,
        footnote_text="Catatan: Nilai F1 per-kelas W1: Bondol=0,9506, Kutilang=0,9414 (outputs/step_07_prereg_results.csv). Nilai F1 per-kelas v3_512: Bondol=0,9636, Kutilang=0,9499 (outputs/step_06_08c_comparison.csv)."
    ))

    story.append(Paragraph(
        "Temuan pada eksperimen <b>v3_512</b> sangat krusial: penambahan 128 fitur kontras latar-depan dan modulasi delta temporal "
        "berhasil mendongkrak performa OOF tertutup secara signifikan (Macro-F1 0,8907; F1 Cendrawasih 0,7586; Worst SG 0,4268). "
        "Namun, saat diuji pada Public Leaderboard, skornya merosot tajam menjadi 0,64067 (turun 0,0392 dibanding model berbasis "
        "fitur v2). Kami belum menguji penyebab penurunan ini secara terisolasi melalui eksperimen ablasi tambahan; dugaan kami "
        "mencakup risiko <i>overfitting</i> representasi berdimensi tinggi pada kelas minoritas di bawah kontaminasi sampel asing, "
        "atau pergeseran distribusi <i>open-set</i> pada data uji. Demi kehati-hatian metodologis, representasi 512 dimensi kami "
        "tolak dan sistem dikunci pada fitur v2 384 dimensi.",
        st["BodyText"]
    ))

    story.append(Paragraph("D. Formulasi Dekopling Konsensus dan Bukti Analitis Batas Penolakan", st["Heading2"]))
    story.append(Paragraph(
        "Untuk menyatukan ketajaman klasifikasi LightGBM dengan kepekaan batas spasial SVC tanpa saling melemahkan, kami merancang "
        "arsitektur <b>D1_Consensus</b> yang memisahkan (<i>decouple</i>) mekanisme inferensi menjadi dua peran:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Pemilihan Label Kelas Dikenal (y<sub>known</sub>)</i>: Label spesies dikenal ditentukan secara eksklusif oleh "
        "probabilitas LightGBM:",
        st["BodyText"]
    ))

    story.append(make_ieee_equation(
        "<i>y</i><sub>known</sub>(<b>x</b>) = arg max<sub><i>c</i> &isin; {1, 2, 3}</sub> <i>P</i><sub>LGBM</sub>(<i>y = c</i> | <b>x</b>)",
        "(5)", st
    ))

    story.append(Paragraph(
        "Mekanisme ini memastikan bahwa kelemahan SVC pada kelas minoritas Cendrawasih tidak mengorbankan ketajaman klasifikasi "
        "tertutup (mempertahankan Macro-F1 OOF 0,8766).",
        st["BodyTextNoIndent"]
    ))
    story.append(Paragraph(
        "2) <i>Penentuan Skor Keyakinan Open-Set (s<sub>Cons</sub>)</i>: Skor penerimaan dihitung dari probabilitas konsensus kelas "
        "bersama antara LightGBM dan SVC:",
        st["BodyText"]
    ))

    story.append(make_ieee_equation(
        "<i>s</i><sub>Cons</sub>(<b>x</b>) = max<sub><i>c</i> &isin; {1, 2, 3}</sub> [ 0,5 <i>P</i><sub>LGBM</sub>(<i>c</i> | <b>x</b>) + 0,5 <i>P</i><sub>SVC</sub>(<i>c</i> | <b>x</b>) ]",
        "(6)", st
    ))
    story.append(make_ieee_equation(
        "<i>y</i><sub>final</sub>(<b>x</b>) = <i>y</i><sub>known</sub>(<b>x</b>) jika <i>s</i><sub>Cons</sub>(<b>x</b>) &ge; &tau;; &nbsp; selain itu <b>Unknown</b>",
        "(7)", st
    ))

    story.append(Paragraph(
        "dengan ambang batas penolakan optimal &tau; = 0,9076 yang diperoleh dari kalibrasi kuantil <i>q*</i> = 0,10.",
        st["BodyTextNoIndent"]
    ))

    story.append(Paragraph(
        "<i>Bukti Analitis Batas Skor Penolakan Kontradiksi (s<sub>Cons</sub> &le; 0,75)</i>: Pada arsitektur D1 terdahulu, skor "
        "dihitung dari rata-rata nilai maksimum terpisah: <i>s</i><sub>D1</sub>(<b>x</b>) = 0,5 max<sub><i>c</i></sub> <i>P</i><sub>LGBM</sub>(<i>c</i> | <b>x</b>) "
        "+ 0,5 max<sub><i>c'</i></sub> <i>P</i><sub>SVC</sub>(<i>c'</i> | <b>x</b>). Jika sebuah sampel bising memicu LightGBM menebak "
        "spesies A dengan keyakinan 0,95 dan SVC menebak spesies B dengan keyakinan 0,95 (A &ne; B), arsitektur D1 tetap menghasilkan "
        "skor 0,95 (&ge; &tau;), sehingga sampel kontradiktif tersebut gagal ditolak.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Sebaliknya, pada formula konsensus, berlaku teorema analitis berikut: jika LightGBM dan SVC mengalami ketidaksepakatan total "
        "pada kelas puncak, yakni arg max<sub><i>c</i></sub> <i>P</i><sub>LGBM</sub>(<i>c</i> | <b>x</b>) = <i>c</i><sub>1</sub> dan "
        "arg max<sub><i>c</i></sub> <i>P</i><sub>SVC</sub>(<i>c</i> | <b>x</b>) = <i>c</i><sub>2</sub> dengan <i>c</i><sub>1</sub> &ne; <i>c</i><sub>2</sub>, "
        "maka skor konsensus dijamin memenuhi batas atas teoretis <b><i>s</i><sub>Cons</sub>(<b>x</b>) &le; 0,75</b>. Hal ini dapat "
        "dibuktikan secara lugas: karena <i>c</i><sub>2</sub> adalah puncak SVC, maka probabilitas SVC untuk kelas <i>c</i><sub>1</sub> "
        "dibatasi oleh <i>P</i><sub>SVC</sub>(<i>c</i><sub>1</sub>) &le; 0,5 (mengingat jumlah total probabilitas ketiga kelas adalah 1). "
        "Sehingga skor untuk kandidat <i>c</i><sub>1</sub> dibatasi oleh 0,5(1,0) + 0,5(0,5) = 0,75. Secara simetris, skor kandidat "
        "<i>c</i><sub>2</sub> juga dibatasi oleh 0,75, sedangkan kelas ketiga dibatasi oleh &le; 0,333 &ll; 0,75. Diperoleh hasil analitis:",
        st["BodyText"]
    ))

    story.append(make_ieee_equation(
        "<i>s</i><sub>Cons</sub>(<b>x</b>) = max { skor(<i>c</i><sub>1</sub>), skor(<i>c</i><sub>2</sub>), skor(<i>c</i><sub>3</sub>) } &le; 0,75",
        "(8)", st
    ))

    story.append(Paragraph(
        "Karena ambang batas penolakan optimal berada pada <b>&tau; = 0,9076</b>, maka batas analitis <i>s</i><sub>Cons</sub>(<b>x</b>) "
        "&le; 0,75 menjamin secara matematis bahwa seluruh sampel yang memicu kontradiksi kelas puncak antara LightGBM dan SVC pasti "
        "berada di bawah ambang batas (&le; 0,75 &lt; 0,9076) dan otomatis ditolak sebagai <b>Unknown</b>. Bukti analitis ini "
        "menjelaskan mengapa pada evaluasi empiris sampel uji (Tabel VII), ketiga sampel yang saling bertentangan mencatat skor "
        "konsensus di rentang 0,5228–0,5775 dan berhasil disaring secara konsisten.",
        st["BodyTextNoIndent"]
    ))

    story.append(Paragraph("E. Protokol Reprodusibilitas dan Integritas Validasi", st["Heading2"]))
    story.append(Paragraph(
        "Untuk memastikan hasil pemodelan dapat direplikasi secara identik tanpa kebocoran data (<i>anti-leakage</i>): (1) nilai "
        "<i>seed = 42</i> diterapkan pada semua modul yang melibatkan komponen acak (pembagian data, inisialisasi LightGBM, inisialisasi "
        "SVC, dan pencuplikan acak simulasi LOSO); (2) seluruh transformasi data—termasuk penaksiran rata-rata dan simpangan baku "
        "pada <i>StandardScaler</i> serta kalibrasi probabilitas model—dilakukan secara ketat hanya pada data latih di masing-masing "
        "lipatan (<i>fit on training fold only</i>); (3) partisi lipatan validasi silang disimpan permanen dalam berkas <i>outputs/folds.csv</i> "
        "dengan tanda tangan <i>hash</i> MD5 terverifikasi: <b>4fbbbd8a8453a89f017384527e783b36</b>; serta (4) eksperimen dijalankan "
        "pada lingkungan Python dengan pustaka terverifikasi: <i>numpy==2.1.3</i>, <i>scikit-learn==1.6.1</i>, <i>librosa==0.11.0</i>, "
        "dan <i>lightgbm==4.5.0</i>.",
        st["BodyText"]
    ))

    # =========================================================================
    # V. EVALUASI, VALIDASI, DAN HASIL EKSPERIMEN
    # =========================================================================
    story.append(Paragraph("V. EVALUASI, VALIDASI, DAN HASIL EKSPERIMEN", st["Heading1"]))
    story.append(Paragraph("A. Perbandingan Kinerja Enam Konfigurasi Model", st["Heading2"]))
    story.append(Paragraph(
        "Untuk menguji hipotesis perancangan arsitektur pemodelan secara terstruktur, kami mengevaluasi enam konfigurasi pengklasifikasi "
        "pada ruang fitur 384 dimensi yang sama. Evaluasi closed-set diukur menggunakan metrik Macro-F1 pooled OOF pada tiga kelas "
        "dikenal, akurasi kelompok sumber terburuk (<i>Worst SG</i>), serta median akurasi kelompok sumber (<i>Median SG</i>). "
        "Sementara itu, kepekaan penolakan <i>open-set</i> diukur menggunakan nilai rata-rata (<i>AUROC Mean</i>) dan nilai terendah "
        "(<i>AUROC Min</i>) kurva ROC dari skor keyakinan saat satu spesies disembunyikan sebagai <i>Unknown</i> melalui protokol "
        "simulasi LOSO. Hasil evaluasi disajikan pada Tabel V dan Gambar 3.",
        st["BodyText"]
    ))

    t5_data = [
        [
            Paragraph("<b>Konfigurasi Model</b>", st["tablecolhead"]),
            Paragraph("<b>Closed<br/>Macro-F1</b>", st["tablecolhead"]),
            Paragraph("<b>F1<br/>Cendra</b>", st["tablecolhead"]),
            Paragraph("<b>Worst<br/>SG</b>", st["tablecolhead"]),
            Paragraph("<b>AUROC<br/>Mean</b>", st["tablecolhead"]),
            Paragraph("<b>AUROC<br/>Min</b>", st["tablecolhead"]),
            Paragraph("<b>Public<br/>LB</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("v2_current (LR_C1)", st["tablecopy"]),
            Paragraph("0,8508", st["tablecopy_c"]),
            Paragraph("0,6552", st["tablecopy_c"]),
            Paragraph("0,0000", st["tablecopy_c"]),
            Paragraph("0,8462", st["tablecopy_c"]),
            Paragraph("0,8388", st["tablecopy_c"]),
            Paragraph("—", st["tablecopy_c"]),
        ],
        [
            Paragraph("C1 (LGBM)", st["tablecopy"]),
            Paragraph("<b>0,8766</b>", st["tablecopy_c"]),
            Paragraph("<b>0,7308</b>", st["tablecopy_c"]),
            Paragraph("<b>0,3750</b>", st["tablecopy_c"]),
            Paragraph("0,8690", st["tablecopy_c"]),
            Paragraph("0,8370", st["tablecopy_c"]),
            Paragraph("0,67251", st["tablecopy_c"]),
        ],
        [
            Paragraph("C2 (SVC_RBF_C3)", st["tablecopy"]),
            Paragraph("0,8450", st["tablecopy_c"]),
            Paragraph("0,6415", st["tablecopy_c"]),
            Paragraph("0,3125", st["tablecopy_c"]),
            Paragraph("0,8855", st["tablecopy_c"]),
            Paragraph("0,8666", st["tablecopy_c"]),
            Paragraph("—", st["tablecopy_c"]),
        ],
        [
            Paragraph("C3 (Fusi 0,5+0,5)", st["tablecopy"]),
            Paragraph("0,8646", st["tablecopy_c"]),
            Paragraph("0,6968", st["tablecopy_c"]),
            Paragraph("0,3125", st["tablecopy_c"]),
            Paragraph("0,9067", st["tablecopy_c"]),
            Paragraph("0,8878", st["tablecopy_c"]),
            Paragraph("—", st["tablecopy_c"]),
        ],
        [
            Paragraph("D1 (Max Score)", st["tablecopy"]),
            Paragraph("<b>0,8766</b>", st["tablecopy_c"]),
            Paragraph("<b>0,7308</b>", st["tablecopy_c"]),
            Paragraph("<b>0,3750</b>", st["tablecopy_c"]),
            Paragraph("<b>0,9077</b>", st["tablecopy_c"]),
            Paragraph("<b>0,8938</b>", st["tablecopy_c"]),
            Paragraph("0,67993", st["tablecopy_c"]),
        ],
        [
            Paragraph("<b>D1_Consensus</b>", st["tablecopy"]),
            Paragraph("<b>0,8766</b>", st["tablecopy_c"]),
            Paragraph("<b>0,7308</b>", st["tablecopy_c"]),
            Paragraph("<b>0,3750</b>", st["tablecopy_c"]),
            Paragraph("0,9067", st["tablecopy_c"]),
            Paragraph("0,8878", st["tablecopy_c"]),
            Paragraph("<b>0,68053</b>", st["tablecopy_c"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL V",
        "PERBANDINGAN METRIK CLOSED-SET OOF 3 KELAS, AUROC DETEKSI UNKNOWN (LOSO), DAN SKOR KAGGLE PUBLIC LEADERBOARD",
        t5_data,
        [60.9, 27, 30, 26, 34, 33, 33],
        st,
        footnote_text="Catatan: Untuk C1, D1, dan D1_Consensus, F1 Bondol Jawa = 0,9588, F1 Kutilang = 0,9402, dan Median SG = 0,9655."
    ))

    story.append(add_ieee_figure(
        "report/images/fig3_model_ablation_comparison.png",
        "Gambar 3. Perbandingan Closed-Set Macro-F1 (biru) dan Open-Set Unknown AUROC (oranye) pada 6 konfigurasi "
        "model sesuai Sel 10 notebook. D1_Consensus menyatukan Macro-F1 tertinggi (0,8766) dan AUROC tinggi (0,9067).",
        st, width=COL_W, height=135
    ))

    story.append(Paragraph(
        "Dari perbandingan di atas, pemilihan model final kami dasarkan sepenuhnya pada karakteristik OOF dan mekanisme "
        "inferensi, bukan semata-mata mengandalkan umpan balik Public Leaderboard:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Keunggulan Partisi Ruang Fitur LightGBM (C1)</i>: Dibandingkan model dasar Regresi Logistik (v2_current), "
        "LightGBM meningkatkan Macro-F1 OOF dari 0,8508 menjadi 0,8766. Peningkatan ini terutama ditopang oleh kenaikan F1 kelas "
        "minoritas Cendrawasih dari 0,6552 menjadi 0,7308 (+7,56 poin persentase) serta peningkatan akurasi pada kelompok sumber "
        "terburuk dari 0,0000 menjadi 0,3750. Kemampuan pohon keputusan gradient boosting dalam membentuk bidang batas nonlinier "
        "tampak lebih efektif menangani persebaran akustik yang timpang.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Keterbatasan Kepekaan Open-Set pada C1</i>: Meskipun tajam membedakan kelas dikenal, C1 mencatat nilai AUROC penolakan "
        "<i>Unknown</i> yang relatif moderat (rata-rata 0,8690; minimum 0,8370). Pohon keputusan mempartisi ruang fitur secara ortogonal "
        "yang membentang tak terbatas pada daerah kosong di luar sebaran data latih, sehingga probabilitas <i>softmax</i> LightGBM "
        "kerap menghasilkan tingkat keyakinan yang terlalu tinggi (<i>overconfident</i>) pada sampel asing.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Karakteristik Dukungan Lokal Kernel RBF (C2)</i>: Sebaliknya, Support Vector Classifier dengan kernel RBF (C2) menghasilkan "
        "batas keputusan berbasis jarak Euclidean yang meluruh menuju nol ketika sampel uji berada jauh dari kluster data latih. "
        "Karakteristik ini memberikan kepekaan deteksi <i>Unknown</i> yang stabil (AUROC rata-rata 0,8855; minimum 0,8666). Namun demikian, "
        "kehalusan margin RBF kurang tajam dalam memisahkan kelas minoritas Cendrawasih (F1 turun ke 0,6415; Macro-F1 menjadi 0,8450).",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "4) <i>Masalah Penyatuan Konvensional (C3)</i>: Menggabungkan probabilitas kedua model secara rata-rata sederhana pada C3 menghasilkan "
        "kompromi yang kurang menguntungkan: Macro-F1 tertutup turun menjadi 0,8646 karena terbebani performa SVC pada Cendrawasih.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "5) <i>Rasional Pemilihan D1_Consensus</i>: Arsitektur terdekoplasi memecahkan pertentangan ini secara elegan. Dengan menetapkan "
        "LightGBM sebagai penentu tunggal label kelas dikenal (<i>y</i><sub>known</sub>), Macro-F1 OOF tetap berada pada angka tertinggi "
        "0,8766. Sementara itu, penghitungan skor keyakinan open-set melalui posterior konsensus (<i>s</i><sub>Cons</sub>) memanfaatkan "
        "kepekaan spasial kernel RBF tanpa menurunkan ketajaman prediksi spesies. Nilai Public Leaderboard (0,68053) sejalan dengan "
        "rasional mekanisme ini dan mengonfirmasi bahwa penyaringan sampel kontradiktif memberikan dampak positif pada data uji.",
        st["bulletlist"]
    ))

    story.append(Paragraph("B. Evaluasi Diagnostik Per Kelas dan Per Kelompok Sumber", st["Heading2"]))
    story.append(Paragraph(
        "Untuk memahami pola keberhasilan maupun kegagalan model terpilih D1_Consensus, kami melakukan evaluasi diagnostik mendalam "
        "terhadap seluruh 1.826 sampel latih melalui prediksi OOF (Gambar 4). Secara agregat, D1_Consensus mencapai akurasi keseluruhan "
        "sebesar 94,25% (1.721 sampel terprediksi dengan benar). Rata-rata makro presisi tercatat sebesar 0,8875, <i>recall</i> sebesar "
        "0,8688, dan Macro-F1 sebesar 0,8766.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Rincian metrik performa untuk masing-masing spesies adalah: (1) <i>Bondol Jawa</i> meraih presisi 0,9760, <i>recall</i> 0,9422 "
        "(1.059 dari 1.124 klip benar), dan F1 0,9588; (2) <i>Kutilang</i> meraih presisi 0,9057, <i>recall</i> 0,9774 (605 dari 619 "
        "klip benar), dan F1 0,9402; serta (3) <i>Cendrawasih</i> meraih presisi 0,7808, <i>recall</i> 0,6867 (57 dari 83 klip benar), "
        "dan F1 0,7308. Pemeriksaan matriks konfusi OOF mengungkap dinamika kesalahan klasifikasi: dari 1.124 klip Bondol Jawa, 51 klip "
        "terkeliru sebagai Kutilang dan 14 klip sebagai Cendrawasih; dari 619 klip Kutilang, hanya 12 klip terkeliru sebagai Bondol Jawa "
        "dan 2 klip sebagai Cendrawasih; serta dari 83 klip Cendrawasih, 14 klip salah diprediksi sebagai Bondol Jawa dan 12 klip "
        "sebagai Kutilang. Penyebaran kesalahan Cendrawasih yang relatif berimbang ke dua kelas lainnya menunjukkan bahwa model tidak "
        "condong secara sepihak ke salah satu kelas mayoritas tertentu, melainkan mengalami ketidakpastian pada klip-klip dengan rasio "
        "sinyal terhadap derau yang rendah.",
        st["BodyText"]
    ))

    story.append(add_ieee_figure(
        "report/images/fig4_confusion_matrix_and_source_acc.png",
        "Gambar 4. Diagnostik OOF pada Sel 11 notebook. (a) Matriks konfusi 3 kelas dikenal pada 1.826 klip latih. "
        "(b) Akurasi OOF D1_Consensus pada seluruh 15 source_group yang diurutkan dari 100% hingga 37,50%.",
        st, width=COL_W, height=212
    ))

    story.append(Paragraph(
        "Evaluasi per kelompok sumber rekaman (<i>source_group</i>) memberikan gambaran objektif mengenai variasi lingkungan akustik: "
        "<b>11 kelompok sumber (73,3%)</b> mencapai akurasi tinggi di atas 93,7%, dengan median akurasi kelompok sebesar <b>96,55%</b>. "
        "Enam kelompok di antaranya bahkan mencatat akurasi di atas 99,1% (kelompok <i>100f6ca5...</i> dan <i>feb85101...</i> mencapai "
        "akurasi 100%). Namun demikian, terdapat <b>4 kelompok sumber (26,7%)</b> yang mencatat akurasi relatif rendah di bawah 67%:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>d7bc3d5b...</i> (Cendrawasih, 3 klip di Lipatan 0): Akurasi 66,67% (2 benar, 1 salah). Walaupun meningkat dari baseline "
        "Regresi Logistik (0,00%), ukuran kelompok yang hanya 3 klip membuat estimasi akurasi sangat rentan fluktuasi.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>8a3900e6...</i> (Cendrawasih, 35 klip di Lipatan 3): Akurasi 60,00% (21 benar, 14 salah).",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>347254a6...</i> (Bondol Jawa, 82 klip di Lipatan 2): Akurasi 43,90% (36 benar, 46 salah). Rendahnya akurasi pada "
        "kelompok ini mengindikasikan adanya interferensi akustik spesifik di lokasi perekaman tersebut yang belum sepenuhnya dinormalisasi oleh PCEN.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "4) <i>660c17c0...</i> (Cendrawasih, 16 klip di Lipatan 1): Akurasi 37,50% (6 benar, 10 salah). Kelompok ini merupakan kelompok "
        "dengan akurasi terendah di seluruh dataset latih.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "Fakta bahwa tiga dari empat kelompok sumber Cendrawasih berada di kelompok performa rendah menegaskan bahwa keterbatasan "
        "jumlah lokasi perekaman pada spesies langka merupakan tantangan utama generalisasi model bioakustik ini.",
        st["BodyText"]
    ))

    story.append(Paragraph("C. Kalibrasi Ambang Unknown via Simulasi LOSO", st["Heading2"]))
    story.append(Paragraph(
        "Karena data latih sama sekali tidak memuat contoh suara kelas <i>Unknown</i>, penentuan ambang batas penolakan open-set "
        "(&tau;) tidak dapat dilakukan melalui pemisahan data biasa. Untuk mengatasi kendala ini, kami menerapkan protokol simulasi "
        "<i>Leave-One-Species-Out</i> (LOSO). Pada setiap iterasi, satu dari tiga spesies disembunyikan sebagai representasi kelas asing "
        "(<i>pseudo-unknown</i>), sementara model dilatih ulang hanya menggunakan dua spesies lainnya dengan tetap mempertahankan partisi "
        "4-lipatan kelompok yang sama.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Pengujian dilakukan melintasi barisan kuantil <i>q</i> &isin; {0,05; 0,10; 0,15; 0,20; 0,25; 0,30} dari distribusi skor "
        "keyakinan OOF kelas dikenal. Untuk mengantisipasi variasi proporsi kelas asing di alam bebas, kami mengevaluasi tiga skenario "
        "pangsa <i>Unknown</i> (<i>share</i> = 10%, 20%, dan 30%), di mana tiap skenario dirata-ratakan sepanjang 20 kali pencuplikan acak "
        "berulang. Tabel VI dan Gambar 5(a) merangkum hasil simulasi tersebut.",
        st["BodyText"]
    ))

    t6_data = [
        [
            Paragraph("<b>Kuantil q</b>", st["tablecolhead"]),
            Paragraph("<b>LR_C1<br/>Mean</b>", st["tablecolhead"]),
            Paragraph("<b>C1<br/>Mean</b>", st["tablecolhead"]),
            Paragraph("<b>Cons<br/>(0,1)</b>", st["tablecolhead"]),
            Paragraph("<b>Cons<br/>(0,2)</b>", st["tablecolhead"]),
            Paragraph("<b>Cons<br/>(0,3)</b>", st["tablecolhead"]),
            Paragraph("<b>Cons<br/>Mean</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("0,05", st["tablecopy_c"]),
            Paragraph("0,6646", st["tablecopy_c"]),
            Paragraph("0,6772", st["tablecopy_c"]),
            Paragraph("0,7014", st["tablecopy_c"]),
            Paragraph("0,7010", st["tablecopy_c"]),
            Paragraph("0,6828", st["tablecopy_c"]),
            Paragraph("0,6951", st["tablecopy_c"]),
        ],
        [
            Paragraph("<b>0,10 (q*)</b>", st["tablecopy_c"]),
            Paragraph("0,6796", st["tablecopy_c"]),
            Paragraph("<b>0,7154</b>", st["tablecopy_c"]),
            Paragraph("<b>0,7213</b>", st["tablecopy_c"]),
            Paragraph("<b>0,7494</b>", st["tablecopy_c"]),
            Paragraph("0,7528", st["tablecopy_c"]),
            Paragraph("<b>0,7412</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("0,15", st["tablecopy_c"]),
            Paragraph("<b>0,6801</b>", st["tablecopy_c"]),
            Paragraph("0,7023", st["tablecopy_c"]),
            Paragraph("0,7022", st["tablecopy_c"]),
            Paragraph("0,7478", st["tablecopy_c"]),
            Paragraph("<b>0,7652</b>", st["tablecopy_c"]),
            Paragraph("0,7384", st["tablecopy_c"]),
        ],
        [
            Paragraph("0,20", st["tablecopy_c"]),
            Paragraph("0,6598", st["tablecopy_c"]),
            Paragraph("0,6693", st["tablecopy_c"]),
            Paragraph("0,6737", st["tablecopy_c"]),
            Paragraph("0,7274", st["tablecopy_c"]),
            Paragraph("0,7525", st["tablecopy_c"]),
            Paragraph("0,7178", st["tablecopy_c"]),
        ],
        [
            Paragraph("0,25", st["tablecopy_c"]),
            Paragraph("0,6410", st["tablecopy_c"]),
            Paragraph("0,6432", st["tablecopy_c"]),
            Paragraph("0,6447", st["tablecopy_c"]),
            Paragraph("0,7027", st["tablecopy_c"]),
            Paragraph("0,7335", st["tablecopy_c"]),
            Paragraph("0,6936", st["tablecopy_c"]),
        ],
        [
            Paragraph("0,30", st["tablecopy_c"]),
            Paragraph("0,6181", st["tablecopy_c"]),
            Paragraph("0,6016", st["tablecopy_c"]),
            Paragraph("0,6099", st["tablecopy_c"]),
            Paragraph("0,6702", st["tablecopy_c"]),
            Paragraph("0,7048", st["tablecopy_c"]),
            Paragraph("0,6616", st["tablecopy_c"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL VI",
        "HASIL SIMULASI KALIBRASI KUANTIL OPEN-SET LOSO 3 KELAS (OUTPUT SEL 12 NOTEBOOK)",
        t6_data,
        [37.9, 34, 34, 34, 34, 34, 36],
        st
    ))

    story.append(Paragraph(
        "Kurva rata-rata Macro-F1 4-kelas (<i>mean_all</i>) pada D1_Consensus mencapai puncak global pada kuantil "
        "<b><i>q*</i> = 0,10</b> dengan skor <b>0,7412</b>, mengungguli puncak C1 tunggal (0,7154 pada <i>q</i>=0,10) maupun "
        "Regresi Logistik (0,6801 pada <i>q</i>=0,15). Dengan menetapkan <i>q*</i> = 0,10 pada distribusi skor konsensus OOF data latih, "
        "kami memperoleh nilai ambang batas final: <b>&tau; = 0,9076</b>.",
        st["BodyText"]
    ))

    story.append(add_ieee_figure(
        "report/images/fig5_openset_score_distribution_and_contradiction.png",
        "Gambar 5. Analisis open-set dari Sel 12–13 notebook. (a) Kurva Macro-F1 simulasi LOSO terhadap kuantil q "
        "yang mencapai puncak pada q* = 0,10 (tau = 0,9076). (b) Perbandingan skor keyakinan pada 5 klip uji yang "
        "berubah label antara D1 dan D1_Consensus.",
        st, width=COL_W, height=205
    ))

    story.append(Paragraph("D. Analisis 5 Klip Uji yang Berubah dan Verifikasi Prediksi Final", st["Heading2"]))
    story.append(Paragraph(
        "Perbandingan langsung antara arsitektur D1 awal (&tau;<sub>D1</sub> = 0,9089) dan arsitektur D1_Consensus "
        "(&tau; = 0,9076) pada ke-814 rekaman uji menunjukkan bahwa kedua model menghasilkan prediksi yang identik pada "
        "<b>809 klip (99,39%)</b> dan hanya berbeda label pada tepat <b>5 klip uji (0,61%)</b>, sebagaimana dirinci pada "
        "Tabel VII dan Gambar 5(b):",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Penyaringan Sampel Kontradiktif (3 Klip Menjadi Unknown)</i>: Pada klip indeks 14, 293, dan 531, LightGBM dan "
        "SVC sama-sama menghasilkan nilai keyakinan puncak yang tinggi di atas 0,91, namun menunjuk pada spesies yang bertolak "
        "belakang. Pada arsitektur D1 lama, pengambilan rata-rata skor puncak secara terpisah mempertahankan nilai keyakinan di "
        "atas ambang (&ge; 0,9089), sehingga sampel ambigu tersebut lolos sebagai spesies dikenal. Sebaliknya, pada D1_Consensus, "
        "ketidaksepakatan label menurunkan skor posterior konsensus ke rentang 0,5228–0,5775 (jauh di bawah ambang &tau; = 0,9076), "
        "sehingga klip tersebut ditolak sebagai <b>Unknown</b>.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Pemulihan Klip yang Disepakati (2 Klip Menjadi Bondol Jawa)</i>: Peredaan skor pada sampel kontradiktif di himpunan "
        "OOF sedikit menggeser nilai kuantil persentil ke-10 dari 0,9089 ke 0,9076 (selisih 0,0013). Pergeseran minor ini "
        "menyelamatkan dua klip (indeks 332 dan 794) yang sepenuhnya disepakati oleh kedua model sebagai Bondol Jawa, sehingga "
        "tidak tereliminasi secara keliru menjadi <i>Unknown</i>.",
        st["bulletlist"]
    ))

    t7_data = [
        [
            Paragraph("<b>file_id (Prefix)</b>", st["tablecolhead"]),
            Paragraph("<b>Prediksi LGBM</b>", st["tablecolhead"]),
            Paragraph("<b>Prediksi SVC</b>", st["tablecolhead"]),
            Paragraph("<b>Skor D1</b>", st["tablecolhead"]),
            Paragraph("<b>Skor Cons</b>", st["tablecolhead"]),
            Paragraph("<b>Label D1</b>", st["tablecolhead"]),
            Paragraph("<b>Label Cons</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("698540dda3c0 (14)", st["tablecopy"]),
            Paragraph("Cendrawasih", st["tablecopy"]),
            Paragraph("Bondol Jawa", st["tablecopy"]),
            Paragraph("0,9157", st["tablecopy_c"]),
            Paragraph("0,5636", st["tablecopy_c"]),
            Paragraph("Cendrawasih", st["tablecopy_c"]),
            Paragraph("<b>Unknown</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("91645f626e7d (293)", st["tablecopy"]),
            Paragraph("Kutilang", st["tablecopy"]),
            Paragraph("Bondol Jawa", st["tablecopy"]),
            Paragraph("0,9102", st["tablecopy_c"]),
            Paragraph("0,5775", st["tablecopy_c"]),
            Paragraph("Kutilang", st["tablecopy_c"]),
            Paragraph("<b>Unknown</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("cb437feb0c5f (332)", st["tablecopy"]),
            Paragraph("Bondol Jawa", st["tablecopy"]),
            Paragraph("Bondol Jawa", st["tablecopy"]),
            Paragraph("0,9081", st["tablecopy_c"]),
            Paragraph("0,9081", st["tablecopy_c"]),
            Paragraph("Unknown", st["tablecopy_c"]),
            Paragraph("<b>Bondol Jawa</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("0e33ee0e52dc (531)", st["tablecopy"]),
            Paragraph("Kutilang", st["tablecopy"]),
            Paragraph("Cendrawasih", st["tablecopy"]),
            Paragraph("0,9441", st["tablecopy_c"]),
            Paragraph("0,5228", st["tablecopy_c"]),
            Paragraph("Kutilang", st["tablecopy_c"]),
            Paragraph("<b>Unknown</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("a7ef7b80f470 (794)", st["tablecopy"]),
            Paragraph("Bondol Jawa", st["tablecopy"]),
            Paragraph("Bondol Jawa", st["tablecopy"]),
            Paragraph("0,9088", st["tablecopy_c"]),
            Paragraph("0,9088", st["tablecopy_c"]),
            Paragraph("Unknown", st["tablecopy_c"]),
            Paragraph("<b>Bondol Jawa</b>", st["tablecopy_c"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL VII",
        "RINCIAN 5 KLIP UJI YANG BERUBAH ANTARA D1 DAN D1_CONSENSUS (OUTPUT SEL 13 NOTEBOOK)",
        t7_data,
        [66.9, 36, 36, 26, 26, 26, 27],
        st
    ))

    story.append(Paragraph(
        "Kami menegaskan bahwa analisis kelima klip uji ini disajikan murni sebagai kajian pasca-eksperimen untuk memahami cara "
        "kerja formula konsensus. Tidak ada satu pun keputusan pemodelan, pemilihan fitur, maupun penyetelan ambang batas yang "
        "diubah atau disesuaikan berdasarkan inspeksi visual terhadap sampel uji tersebut.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Penerapan model final D1_Consensus pada 814 rekaman data uji menghasilkan sebaran prediksi: <b>Unknown = 351 klip (43,12%)</b>, "
        "<b>Bondol Jawa = 230 klip (28,26%)</b>, <b>Kutilang = 182 klip (22,36%)</b>, dan <b>Cendrawasih = 51 klip (6,27%)</b>. "
        "Distribusi prediksi <i>Unknown</i> yang dihasilkan oleh model dari masing-masing lipatan menunjukkan konsistensi yang stabil, "
        "yakni [364, 359, 312, 360]. Berkas submission final tersimpan dengan tanda tangan hash SHA-256: "
        "<b>abe68d049e20565675986cf47c2eea1c16f64352bfd5984ee8fe7ea4776a8249</b>. Uji perturbasi numerik dengan derau acak "
        "10<sup>&minus;7</sup> &times; <i>N</i>(0, 1) menunjukkan bahwa <b>809 dari 814 prediksi (99,39%) tetap identik</b>, "
        "menegaskan stabilitas numerik pipeline inferensi.",
        st["BodyText"]
    ))

    story.append(Paragraph("E. Keterbatasan Metodologi Validasi dan Pemodelan", st["Heading2"]))
    story.append(Paragraph(
        "Sebagai wujud pertanggungjawaban ilmiah, kami mengidentifikasi sejumlah keterbatasan mendasar dalam protokol validasi "
        "dan desain sistem yang kami bangun:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Optimisme Ambang Batas Akibat Optimasi pada Data OOF yang Sama</i>: Ambang penolakan &tau; dikalibrasi pada skor OOF "
        "yang dihasilkan dari data latih yang sama dengan pemilihan hiperparameter model. Meskipun partisi lipatan dijaga ketat tanpa "
        "kebocoran kelompok, ketiadaan himpunan validasi penahan (<i>held-out calibration set</i>) yang sepenuhnya terpisah dapat "
        "menimbulkan sedikit bias optimisme pada penentuan nilai <i>q*</i>.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Keterbatasan Spesies pada Simulasi LOSO</i>: Protokol simulasi <i>Leave-One-Species-Out</i> hanya melibatkan 3 spesies "
        "burung yang ada di data latih. Karakteristik akustik spesies <i>Unknown</i> di habitat alami (maupun pada data uji kompetisi) "
        "bisa sangat bervariasi—mulai dari spesies burung lain dengan frekuensi berbeda, serangga nokturnal, mamalia, hingga derau angin "
        "kencang—yang perilakunya belum tentu terwakili secara sempurna oleh rotasi 3 spesies latih.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Populasi Cendrawasih yang Sangat Terbatas</i>: Dataset latih hanya menyediakan 83 rekaman Cendrawasih yang terkonsentrasi "
        "pada 4 kelompok sumber (satu kelompok bahkan hanya berisi 3 klip). Keterbatasan sampel ini menyebabkan estimasi parameter kovarians "
        "dan pemisahan fitur untuk spesies ini memiliki variansi yang tinggi.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "4) <i>Variasi Kualitas Lintas Kelompok Rekaman</i>: Evaluasi OOF menunjukkan bahwa 4 dari 15 kelompok sumber mencatat akurasi di "
        "bawah 67% (terburuk 37,50%). Hal ini menunjukkan bahwa normalisasi PCEN belum sepenuhnya mampu menghapus jejak distorsi perangkat "
        "perekam dan derau lingkungan spesifik pada lokasi-lokasi tertentu.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "5) <i>Ketidakpastian Distribusi Data Uji</i>: Proporsi sebenarnya dari kelas <i>Unknown</i> pada 814 rekaman uji tidak dapat "
        "diverifikasi secara independen sebelum babak kompetisi berakhir. Evaluasi pada Public Leaderboard hanya merepresentasikan porsi "
        "minoritas (~30% data uji atau sekitar 244 klip), sehingga skor Public LB memiliki margin kesalahan statistik dan penentu sesungguhnya "
        "tetap berada pada Private Leaderboard (~70% data uji).",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "6) <i>Diskrepansi Antara Validasi OOF dan Skor Publik pada Fitur Dimensi Tinggi</i>: Pada eksperimen awal representasi audio v3 "
        "(512 dimensi), skor Macro-F1 OOF sempat melonjak ke 0,8907 (dengan F1 Cendrawasih 0,7586), namun saat diuji pada Public LB, "
        "skornya merosot tajam menjadi 0,64067. Temuan ini menjadi pengingat penting bahwa penambahan fitur berlebihan pada kelas minoritas "
        "di bawah keberadaan kelas terbuka sangat rentan terhadap <i>overfitting</i> representasional, yang mendasari keputusan kami untuk "
        "mengunci pipeline pada fitur v2 384 dimensi yang lebih bersahaja dan teruji.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "7) <i>Asumsi Skala Amplitudo PCEN</i>: Implementasi fungsi <i>librosa.pcen</i> secara teknis mengasumsikan sinyal audio pada "
        "skala bilangan bulat (orde magnitudo besar), sedangkan kami memuat sinyal audio pada skala amplitudo riil [&minus;1,0, +1,0]. "
        "Dampak matematis dari interaksi parameter kompresi default terhadap sinyal skala kecil ini tidak diablasi secara terpisah dalam penelitian ini.",
        st["bulletlist"]
    ))

    # =========================================================================
    # VI. KESIMPULAN DAN SARAN
    # =========================================================================
    story.append(Paragraph("VI. KESIMPULAN DAN SARAN", st["Heading1"]))
    story.append(Paragraph("A. Kesimpulan Utama", st["Heading2"]))
    story.append(Paragraph(
        "Berdasarkan seluruh tahapan perancangan, validasi silang deterministik, dan evaluasi empiris yang kami lakukan, diperoleh empat kesimpulan utama:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Urgensi Validasi Berbasis Kelompok Sumber</i>: Fakta bahwa seluruh 15 kelompok sumber rekaman (<i>source_group</i>) pada data "
        "latih bersifat 100% homogen satu spesies menegaskan bahwa evaluasi wajib dilakukan secara utuh lintas kelompok (<i>cross-source evaluation</i>). "
        "Skema deterministik <i>4-Fold Group-Balanced Split</i> yang kami terapkan berhasil mencegah kebocoran derau latar belakang "
        "(<i>background noise leakage</i>) sekaligus menjaga kehadiran kelas minoritas Cendrawasih di setiap lipatan validasi.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Efektivitas Representasi 384 Fitur Bioakustik</i>: Ekstraksi fitur pada laju sampel 22.050 Hz yang memadukan 320 statistik "
        "waktu Per-Channel Energy Normalization (PCEN) dan 64 spektrum kejadian (<i>event spectrum</i> pada 15% kerangka waktu aktif di pita "
        "1–9 kHz) menghasilkan representasi yang saling melengkapi. Studi ablasi menunjukkan bahwa penggabungan kedua blok meningkatkan "
        "F1 Cendrawasih dari 0,6215 menjadi 0,6474 (+2,59 poin persentase) dibandingkan blok PCEN saja, serta melampaui blok spektrum "
        "kejadian saja (Macro-F1 0,6795).",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Keunggulan Arsitektur Terdekoplasi D1_Consensus</i>: Memisahkan peran penentuan label spesies dikenal (eksklusif menggunakan "
        "LightGBM) dari perhitungan skor keyakinan penolakan terbuka (menggunakan probabilitas konsensus bersama RBF-SVC) berhasil menyatukan "
        "ketajaman batas keputusan ortogonal dengan kepekaan spasial kernel jarak.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "4) <i>Kalibrasi Ambang Terbuka dan Penolakan Sampel Kontradiktif</i>: Simulasi <i>Leave-One-Species-Out</i> (LOSO) menghasilkan "
        "kuantil optimal <i>q*</i> = 0,10 dengan nilai ambang &tau; = 0,9076. Penurunan analitis memperlihatkan bahwa setiap sampel uji "
        "yang memicu pertentangan label puncak antara LightGBM dan SVC dijamin menghasilkan skor konsensus <i>s</i><sub>Cons</sub> &le; 0,75, "
        "sehingga secara matematis berada di bawah ambang &tau; dan otomatis ditolak sebagai <i>Unknown</i>.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "Secara keseluruhan, sistem yang kami bangun meraih performa <b>Closed-Set Macro-F1 OOF (3 kelas dikenal) sebesar 0,8766</b> serta "
        "mencatat skor <b>Kaggle Public Leaderboard (Open-Set 4 kelas) sebesar 0,68053</b>.",
        st["BodyText"]
    ))

    story.append(Paragraph("B. Keterbatasan Penelitian", st["Heading2"]))
    story.append(Paragraph(
        "Penelitian ini memiliki sejumlah keterbatasan metodologis yang perlu dicatat secara objektif: hiperparameter model dan ambang "
        "batas penolakan open-set (&tau;) dioptimasi pada data OOF yang sama; simulasi LOSO hanya mengevaluasi rotasi dari 3 spesies data "
        "latih; sampel Cendrawasih sangat terbatas (83 klip dari 4 kelompok sumber), di mana evaluasi diagnostik menunjukkan bahwa 4 dari "
        "15 kelompok sumber data latih mencatat akurasi di bawah 67% (terendah 37,50%); proporsi dan distribusi sebenarnya dari kelas "
        "<i>Unknown</i> pada 814 rekaman data uji tidak dapat diverifikasi secara langsung; serta terdapat selisih presisi numerik minor pada "
        "lingkungan komputasi yang berbeda.",
        st["BodyText"]
    ))

    story.append(Paragraph("C. Saran Pengembangan", st["Heading2"]))
    story.append(Paragraph(
        "Untuk meningkatkan keandalan model klasifikasi bioakustik open-set pada masa mendatang, kami mengusulkan beberapa arah penelitian lanjutan:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Augmentasi Derau Latar Lintas Kelompok (Cross-Group Background Noise Mixup)</i>: Kami mengusulkan pencampuran segmen derau "
        "latar antar-lokasi perekaman secara sintetis pada data latih, guna melatih ketahanan model terhadap variasi interferensi lingkungan "
        "lokal yang dominan pada kelompok-kelompok bising (seperti kelompok <i>660c17c0...</i>).",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Kalibrasi Ambang Penolakan Spesifik per Kelas (Class-Specific Thresholds)</i>: Mengingat sebaran ketidakpastian pada kelas "
        "minoritas Cendrawasih berbeda dari kelas mayoritas, kami menyarankan pengembangan ambang batas penolakan adaptif (&tau;<sub><i>c</i></sub>) "
        "untuk masing-masing kelas dikenal alih-alih menggunakan satu nilai &tau; global.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Kajian Sistematis Skala Amplitudo PCEN</i>: Perlu dilakukan evaluasi empiris terisolasi mengenai pengaruh skala amplitudo "
        "masukan audio (skala riil [&minus;1, 1] versus skala bilangan bulat PCM) terhadap perilaku parameter kompresi dinamis PCEN bawaan, "
        "guna memastikan transfer representasi fitur yang optimal.",
        st["bulletlist"]
    ))

    # =========================================================================
    # REFERENSI
    # =========================================================================
    story.append(Paragraph("REFERENSI", st["Heading5"]))
    refs = [
        "[1] W. J. Scheirer, A. de Rezende Rocha, A. Sapkota, and T. E. Boult, “Toward open set recognition,” <i>IEEE Trans. Pattern Anal. Mach. Intell.</i>, vol. 35, no. 7, pp. 1757–1772, Jul. 2013.",
        "[2] B. McFee <i>et al.</i>, “librosa: Audio and music signal analysis in Python,” in <i>Proc. 14th Python in Science Conf. (SciPy)</i>, 2015, pp. 18–25.",
        "[3] V. Lostanlen <i>et al.</i>, “Per-channel energy normalization: Why and how,” <i>IEEE Signal Process. Lett.</i>, vol. 26, no. 1, pp. 39–43, Jan. 2019.",
        "[4] G. Ke <i>et al.</i>, “LightGBM: A highly efficient gradient boosting decision tree,” in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 30, 2017, pp. 3146–3154.",
        "[5] J. C. Platt, “Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,” in <i>Advances in Large Margin Classifiers</i>, MIT Press, 1999, pp. 61–74.",
    ]
    for r in refs:
        story.append(Paragraph(r, st["references"]))

    doc.build(story)
    print(f"Primary IEEE PDF Report successfully generated at: {primary_path}")

    for extra_path in output_paths[1:]:
        os.makedirs(os.path.dirname(os.path.abspath(extra_path)), exist_ok=True)
        shutil.copyfile(primary_path, extra_path)
        print(f"Copied IEEE PDF Report to: {extra_path}")


if __name__ == "__main__":
    targets = [
        "output/DatSci_NPC Masih Mikir_Laporan_FINAL.pdf",
        "DatSci_NPC Masih Mikir_Laporan.pdf",
        "DatSci_NamaTim_Laporan.pdf",
        "laporan_revisi/DatSci_NamaTim_Laporan.pdf",
    ]
    generate_pdf(targets)

    # Verify generated PDF
    reader = PdfReader("DatSci_NamaTim_Laporan.pdf")
    pages = len(reader.pages)
    sz_mb = os.path.getsize("DatSci_NamaTim_Laporan.pdf") / (1024 * 1024)
    print(f"\n[VERIFIKASI PDF AKHIR]")
    print(f"  Berkas: DatSci_NamaTim_Laporan.pdf")
    print(f"  Jumlah Halaman: {pages} halaman")
    print(f"  Ukuran Berkas: {sz_mb:.3f} MB")
    assert pages <= 15, f"ERROR: Halaman {pages} melebihi batas 15 halaman!"
    assert sz_mb <= 10.0, f"ERROR: Ukuran {sz_mb:.2f} MB melebihi batas 10 MB!"
    print("  Status: LULUS seluruh kriteria panitia (<= 15 halaman, <= 10 MB, font Times New Roman).")
