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

# Exact dimensions from template/Docx/conference-template-a4.docx (twips converted to points: 1 pt = 20 twips)
PAGE_W, PAGE_H = A4  # 595.2756 pt x 841.8898 pt (11906 x 16838 twips)
MARGIN_L = 893 / 20.0   # 44.65 pt
MARGIN_R = 893 / 20.0   # 44.65 pt
MARGIN_T = 46.0         # Top margin
MARGIN_B = 1440 / 20.0  # 72.0 pt (bottom margin from docx template)
FOOTER_Y = 720 / 20.0   # 36.0 pt (footer position from docx template)

FULL_W = PAGE_W - MARGIN_L - MARGIN_R  # 505.9756 pt
COL_GAP = 360 / 20.0                   # 18.0 pt (column spacing from docx template cols space="360")
COL_W = (FULL_W - COL_GAP) / 2.0       # 243.9878 pt (~8.61 cm per column)


def on_first_page(canvas, doc):
    """Draws the exact first-page footer from template/Docx/conference-template-a4.docx (word/footer3.xml)."""
    canvas.saveState()
    canvas.setFont("TimesNewRoman", 8.0)
    canvas.setFillColor(BLACK)
    canvas.drawString(MARGIN_L, FOOTER_Y, "Schematics NPC Data Science Competition 2026")
    canvas.drawRightString(PAGE_W - MARGIN_R, FOOTER_Y, str(doc.page))
    canvas.restoreState()


def on_later_pages(canvas, doc):
    """Draws page number in 8pt Times New Roman on subsequent pages."""
    canvas.saveState()
    canvas.setFont("TimesNewRoman", 8.0)
    canvas.setFillColor(BLACK)
    canvas.drawRightString(PAGE_W - MARGIN_R, FOOTER_Y, str(doc.page))
    canvas.restoreState()


def build_ieee_styles():
    """Builds exact paragraph styles matching template/Docx/conference-template-a4.docx & IEEEtran.cls."""
    st = {}

    st["papertitle"] = ParagraphStyle(
        name="papertitle",
        fontName="TimesNewRoman",
        fontSize=19.5,
        leading=23.0,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=0,
        spaceAfter=6
    )

    st["Author"] = ParagraphStyle(
        name="Author",
        fontName="TimesNewRoman",
        fontSize=11.0,
        leading=13.5,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=0,
        spaceAfter=2
    )

    st["Affiliation"] = ParagraphStyle(
        name="Affiliation",
        fontName="TimesNewRoman-Italic",
        fontSize=9.8,
        leading=12.0,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=0,
        spaceAfter=0
    )

    st["Abstract"] = ParagraphStyle(
        name="Abstract",
        fontName="TimesNewRoman-Bold",
        fontSize=9.0,
        leading=11.2,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        firstLineIndent=13.6,
        spaceBefore=0,
        spaceAfter=6
    )

    st["Keywords"] = ParagraphStyle(
        name="Keywords",
        fontName="TimesNewRoman-BoldItalic",
        fontSize=9.0,
        leading=11.2,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        firstLineIndent=13.7,
        spaceBefore=0,
        spaceAfter=8
    )

    st["Heading1"] = ParagraphStyle(
        name="Heading1",
        fontName="TimesNewRoman",
        fontSize=10.0,
        leading=12.0,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    st["Heading2"] = ParagraphStyle(
        name="Heading2",
        fontName="TimesNewRoman-Italic",
        fontSize=10.0,
        leading=12.0,
        textColor=BLACK,
        alignment=TA_LEFT,
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True
    )

    st["Heading5"] = ParagraphStyle(
        name="Heading5",
        fontName="TimesNewRoman",
        fontSize=10.0,
        leading=12.0,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    st["BodyText"] = ParagraphStyle(
        name="BodyText",
        fontName="TimesNewRoman",
        fontSize=9.6,
        leading=11.6,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        firstLineIndent=14.4,
        spaceBefore=0,
        spaceAfter=3.5
    )

    st["BodyTextNoIndent"] = ParagraphStyle(
        name="BodyTextNoIndent",
        fontName="TimesNewRoman",
        fontSize=9.6,
        leading=11.6,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        firstLineIndent=0,
        spaceBefore=0,
        spaceAfter=3.5
    )

    st["bulletlist"] = ParagraphStyle(
        name="bulletlist",
        fontName="TimesNewRoman",
        fontSize=9.6,
        leading=11.6,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        leftIndent=14.4,
        firstLineIndent=-9.0,
        spaceBefore=0,
        spaceAfter=3.0
    )

    st["equation"] = ParagraphStyle(
        name="equation",
        fontName="TimesNewRoman",
        fontSize=9.0,
        leading=11.5,
        textColor=BLACK,
        alignment=TA_CENTER
    )

    st["eqnum"] = ParagraphStyle(
        name="eqnum",
        fontName="TimesNewRoman",
        fontSize=9.0,
        leading=11.5,
        textColor=BLACK,
        alignment=TA_RIGHT
    )

    st["figurecaption"] = ParagraphStyle(
        name="figurecaption",
        fontName="TimesNewRoman",
        fontSize=8.0,
        leading=10.0,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        spaceBefore=3,
        spaceAfter=7
    )

    st["tablehead"] = ParagraphStyle(
        name="tablehead",
        fontName="TimesNewRoman",
        fontSize=8.0,
        leading=9.8,
        textColor=BLACK,
        alignment=TA_CENTER,
        spaceBefore=5,
        spaceAfter=3,
        keepWithNext=True
    )

    st["tablecolhead"] = ParagraphStyle(
        name="tablecolhead",
        fontName="TimesNewRoman-Bold",
        fontSize=7.4,
        leading=9.0,
        textColor=BLACK,
        alignment=TA_CENTER
    )

    st["tablecopy"] = ParagraphStyle(
        name="tablecopy",
        fontName="TimesNewRoman",
        fontSize=7.3,
        leading=9.0,
        textColor=BLACK,
        alignment=TA_LEFT
    )

    st["tablecopy_c"] = ParagraphStyle(
        name="tablecopy_c",
        fontName="TimesNewRoman",
        fontSize=7.3,
        leading=9.0,
        textColor=BLACK,
        alignment=TA_CENTER
    )

    st["tablefootnote"] = ParagraphStyle(
        name="tablefootnote",
        fontName="TimesNewRoman",
        fontSize=7.0,
        leading=8.8,
        textColor=BLACK,
        alignment=TA_LEFT,
        spaceBefore=2,
        spaceAfter=5
    )

    st["references"] = ParagraphStyle(
        name="references",
        fontName="TimesNewRoman",
        fontSize=8.0,
        leading=9.8,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        leftIndent=14.0,
        firstLineIndent=-14.0,
        spaceBefore=0,
        spaceAfter=2.5
    )

    return st


def make_ieee_equation(formula_html, eq_num_str, st):
    """Formats an equation centered in the column with right-aligned equation number (1), per IEEE template."""
    data = [[Paragraph(formula_html, st["equation"]), Paragraph(eq_num_str, st["eqnum"])]]
    t = Table(data, colWidths=[COL_W - 20.0, 20.0])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "TimesNewRoman"),
        ("BACKGROUND", (0, 0), (-1, -1), WHITE),
        ("TEXTCOLOR", (0, 0), (-1, -1), BLACK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def make_ieee_bw_table(title_num, title_text, data, col_widths, st, footnote_text=None):
    """Creates a strictly black-and-white IEEE table inside a single column."""
    head_p = Paragraph(f"<b>{title_num}</b><br/>{title_text}", st["tablehead"])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "TimesNewRoman-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "TimesNewRoman"),
        ("BACKGROUND", (0, 0), (-1, -1), WHITE),
        ("TEXTCOLOR", (0, 0), (-1, -1), BLACK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.2),
        ("GRID", (0, 0), (-1, -1), 0.5, BLACK),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, BLACK),
    ]))
    items = [head_p, t]
    if footnote_text:
        items.append(Paragraph(footnote_text, st["tablefootnote"]))
    else:
        items.append(Spacer(1, 5))
    return KeepTogether(items)


def add_ieee_figure(img_path, caption_text, st, width=COL_W, height=160):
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

    # First Page: Top full-width title/author frame (130 pt) + 2 equal columns below
    TITLE_H = 130.0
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

    # Later Pages: 2 equal columns full height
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
        "Berkas Acuan: DatSci_NPC Masih Mikir_Notebook.ipynb &nbsp;|&nbsp; Skor Public Leaderboard Terverifikasi: 0,68053",
        st["Affiliation"]
    ))
    story.append(FrameBreak())

    # =========================================================================
    # ABSTRACT & KEYWORDS (Start of Left Column on Page 1)
    # =========================================================================
    story.append(Paragraph(
        "<i>Abstrak</i>—Klasifikasi suara burung di alam bebas dalam skenario open-set menuntut model untuk "
        "mengenali spesies yang terdapat pada data latih sekaligus menolak suara spesies asing atau derau "
        "lingkungan sebagai kelas Unknown. Pada dataset kompetisi Schematics NPC Data Science 2026 (1.826 "
        "rekaman latih dan 814 rekaman uji), kami menemukan tiga tantangan utama: (1) seluruh 15 kelompok "
        "sumber rekaman (source_group) pada data latih bersifat homogen karena masing-masing hanya berisi satu "
        "spesies tunggal, sehingga validasi silang acak biasa akan membocorkan informasi latar belakang; "
        "(2) ketimpangan jumlah sampel yang tajam pada kelas Cendrawasih (83 klip atau 4,55%); serta "
        "(3) perbedaan perilaku antara model pohon keputusan yang unggul membedakan kelas dikenal dan model "
        "berbasis kernel yang lebih peka menolak sampel di luar distribusi. Untuk menjawab tantangan tersebut, "
        "kami membangun alur pemodelan yang sepenuhnya deterministik sesuai notebook acuan. Pertama, kami "
        "merancang skema validasi 4-Fold Group-Balanced Split yang memisahkan ke-15 source_group tanpa tumpang "
        "tindih. Kedua, kami mengekstraksi 384 fitur audio pada laju sampel 22.050 Hz yang terdiri atas 320 "
        "fitur statistik Per-Channel Energy Normalization (PCEN) dan 64 fitur spektrum kejadian (event spectrum) "
        "dari 15% kerangka waktu berenergi tertinggi pada pita vokal 1.000–9.000 Hz. Ketiga, kami mengusulkan "
        "arsitektur D1_Consensus yang memisahkan (decouple) pemilihan label spesies menggunakan LightGBM dari "
        "perhitungan skor keyakinan open-set menggunakan probabilitas konsensus antara LightGBM dan RBF-SVC. "
        "Kalibrasi ambang penolakan melalui simulasi Leave-One-Species-Out (LOSO) menghasilkan kuantil optimal "
        "q* = 0,10 (ambang tau = 0,9076), meraih Macro-F1 tertutup sebesar 0,8766, AUROC deteksi Unknown "
        "rata-rata 0,9067, dan skor tertinggi Kaggle Public Leaderboard sebesar 0,68053.",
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
        "Pemantauan keanekaragaman hayati secara otomatis menggunakan perekam suara pasif di hutan maupun "
        "kawasan konservasi mengharuskan model pembelajaran mesin bekerja dalam kondisi terbuka (<i>open-set "
        "recognition</i>) [1]. Di dunia nyata, alat perekam tidak hanya menangkap suara burung target yang "
        "sudah dipelajari model, melainkan juga suara spesies burung lain, serangga, amfibi, angin, hujan, "
        "hingga aktivitas manusia. Oleh karena itu, sistem klasifikasi yang baik tidak boleh memaksakan setiap "
        "rekaman asing ke dalam salah satu label spesies yang dikenal.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Dalam kompetisi Schematics NPC Data Science 2026, peserta diberikan data latih sebanyak 1.826 berkas "
        "audio (<i>.flac</i>) yang seluruhnya berasal dari tiga spesies burung yang dikenal, yaitu "
        "<i>Y</i><sub>known</sub> = {<i>Bondol Jawa</i>, <i>Cendrawasih</i>, <i>Kutilang</i>}. Sebaliknya, pada "
        "data uji sebanyak 814 berkas audio, model harus memprediksi satu dari empat kemungkinan label, yaitu "
        "<i>Y</i><sub>test</sub> = {<i>Bondol Jawa</i>, <i>Cendrawasih</i>, <i>Kutilang</i>, <i>Unknown</i>}. "
        "Kinerja prediksi dievaluasi menggunakan metrik <b>Macro-F1 4-kelas</b> yang memberikan bobot setara "
        "(masing-masing 25%) bagi ketiga spesies dikenal dan kelas <i>Unknown</i>.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Berdasarkan pemeriksaan menyeluruh pada Sel 1 hingga Sel 4 di dalam notebook "
        "<i>DatSci_NPC Masih Mikir_Notebook.ipynb</i>, terdapat tiga masalah mendasar yang harus diselesaikan "
        "secara berurutan:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Kebocoran Derau Latar (Background Leakage)</i>: Setiap rekaman pada <i>train/metadata.csv</i> "
        "memiliki penanda kelompok sumber rekaman (<i>source_group</i>) berupa kode <i>hash</i> SHA-256. "
        "Pemeriksaan pada Sel 4 menunjukkan bahwa terdapat 15 <i>source_group</i> unik dan <b>0 kelompok yang "
        "memuat lebih dari satu spesies</b>. Artinya, setiap kelompok sumber 100% hanya berisi satu spesies "
        "burung. Apabila validasi dilakukan dengan pembagian acak biasa (<i>Stratified K-Fold</i>), potongan "
        "audio dari sesi atau lokasi rekaman yang sama akan masuk ke data latih dan data validasi sekaligus. "
        "Model akan menghafal derau latar mikrofon sehingga menghasilkan skor validasi semu yang sangat tinggi, "
        "tetapi gagal mengenali rekaman dari lokasi baru.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Ketimpangan Kelas Ekstrem pada Cendrawasih</i>: Jumlah rekaman <i>Bondol Jawa</i> mencapai "
        "1.124 klip (61,56%) dan <i>Kutilang</i> mencapai 619 klip (33,90%), sedangkan <i>Cendrawasih</i> "
        "hanya memiliki 83 klip (4,55%) yang tersebar pada 4 kelompok sumber saja.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>Ketidakpastian Ambang Penolakan Unknown</i>: Karena tidak ada satu pun contoh kelas "
        "<i>Unknown</i> di dalam data latih, penentuan ambang batas keyakinan (&tau;) serta arsitektur "
        "penolakan sampel asing harus dirancang melalui simulasi yang tidak membocorkan data uji.",
        st["bulletlist"]
    ))

    # =========================================================================
    # II. EKSPLORASI DATA (EDA) DAN STRATEGI VALIDASI
    # =========================================================================
    story.append(Paragraph("II. EKSPLORASI DATA DAN STRATEGI VALIDASI", st["Heading1"]))
    story.append(Paragraph("A. Karakteristik Distribusi Kelas dan Kelompok Sumber", st["Heading2"]))
    story.append(Paragraph(
        "Tahap eksplorasi data pada Sel 2 hingga Sel 4 difokuskan pada struktur pengelompokan rekaman dan "
        "keseimbangan antar-kelas. Seperti diperlihatkan pada Gambar 1(a) dan Gambar 1(b), rasio ketimpangan "
        "antara kelas mayoritas (<i>Bondol Jawa</i>, 1.124 klip) dan kelas minoritas (<i>Cendrawasih</i>, "
        "83 klip) mencapai 13,5 : 1. Lebih jauh lagi, ukuran dari ke-15 <i>source_group</i> juga sangat "
        "bervariasi, mulai dari kelompok terbesar <i>d20bbb9d...</i> yang memuat 336 klip <i>Bondol Jawa</i> "
        "hingga kelompok terkecil <i>d7bc3d5b...</i> yang hanya memuat 3 klip <i>Cendrawasih</i>.",
        st["BodyText"]
    ))

    story.append(add_ieee_figure(
        "report/images/fig1_eda_distribution.png",
        "Gambar 1. Eksplorasi metadata data latih (1.826 klip). (a) Perbandingan jumlah sampel antar spesies. "
        "(b) Ukuran 15 source_group yang masing-masing murni terdiri atas satu spesies. (c) Kurva kumulatif "
        "konsentrasi sampel per kelompok sumber. (d) Distribusi sampel per kelas pada skema 4-Fold Group-Balanced Split.",
        st, width=COL_W, height=196
    ))

    story.append(Paragraph(
        "Kurva konsentrasi kumulatif pada Gambar 1(c) memperlihatkan bahwa 5 kelompok sumber terbesar sudah "
        "mencakup lebih dari 60% keseluruhan data latih. Fakta bahwa setiap <i>source_group</i> bersifat murni "
        "satu spesies menegaskan bahwa evaluasi model wajib dilakukan lintas kelompok sumber (<i>cross-source "
        "evaluation</i>), bukan lintas potongan klip acak.",
        st["BodyText"]
    ))

    story.append(Paragraph("B. Skema Validasi: Deterministic 4-Fold Group-Balanced Split", st["Heading2"]))
    story.append(Paragraph(
        "Untuk menjamin tidak adanya kebocoran latar belakang sekaligus menjaga agar kelas minoritas "
        "<i>Cendrawasih</i> selalu hadir di setiap lipatan validasi, kami menetapkan pemetaan deterministik "
        "<b>4-Fold Group-Balanced Split</b> pada Sel 3 di notebook (disimpan ke berkas <i>outputs/folds.csv</i> "
        "dengan tanda tangan <i>hash</i> MD5: <i>4fbbbd8a8453a89f017384527e783b36</i>). Ke-15 kelompok sumber "
        "dibagi ke dalam 4 <i>fold</i> tanpa ada satu pun kelompok yang terbelah antara himpunan latih dan "
        "validasi. Keempat kelompok <i>Cendrawasih</i> ditempatkan tepat satu kelompok pada masing-masing "
        "<i>fold</i> (3 klip di Fold 0, 16 klip di Fold 1, 29 klip di Fold 2, dan 35 klip di Fold 3), sementara "
        "jumlah total rekaman per <i>fold</i> dijaga seimbang antara 449 hingga 471 klip sebagaimana dirinci "
        "pada Tabel I dan Gambar 1(d).",
        st["BodyText"]
    ))

    t1_data = [
        [
            Paragraph("<b>Fold</b>", st["tablecolhead"]),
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
        "DISTRIBUSI SAMPEL DAN KELOMPOK SUMBER PADA 4-FOLD GROUP-BALANCED SPLIT (SEL 3 &amp; 4 NOTEBOOK)",
        t1_data,
        [26, 94.9, 30, 30, 36, 27],
        st
    ))

    # =========================================================================
    # III. PREPROCESSING AUDIO DAN REKAYASA FITUR (384 DIMENSI)
    # =========================================================================
    story.append(Paragraph("III. PREPROCESSING AUDIO DAN REKAYASA FITUR", st["Heading1"]))
    story.append(Paragraph("A. Pembersihan Sinyal dan Normalisasi Spektrogram PCEN", st["Heading2"]))
    story.append(Paragraph(
        "Pada Sel 6 di dalam notebook (fungsi <i>extract_features_v2</i>), setiap berkas audio dimuat menggunakan "
        "pustaka <i>librosa</i> [2] dengan laju sampel (<i>sampling rate</i>) yang diseragamkan pada "
        "<b><i>sr</i> = 22.050 Hz</b> dan kanal tunggal (<i>mono = True</i>), sehingga batas frekuensi "
        "<i>Nyquist</i> berada pada <b>11.025 Hz</b>. Untuk menjaga keandalan ekstraksi terhadap sinyal yang "
        "sangat pendek, apabila panjang sinyal kurang dari <i>hop_length</i> (256 sampel), sinyal diberi "
        "bantalan nol (<i>zero-padding</i>) hingga mencapai 256 sampel.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Selanjutnya, sinyal waktu diubah menjadi spektrogram Mel magnitudo linier (bukan energi kuadrat) "
        "dengan parameter: ukuran jendela FFT <b><i>n_fft</i> = 2.048</b> (~92,9 ms), langkah pergeseran "
        "<b><i>hop_length</i> = 256</b> (~11,6 ms), jumlah kanal frekuensi <b><i>n_mels</i> = 64</b> pada "
        "rentang 0–11.025 Hz, dan eksponen <b><i>power</i> = 1,0</b>. Pada rekaman lapangan, penggunaan "
        "spektrogram <i>Log-Mel</i> biasa sering gagal karena derau latar stasioner (seperti suara serangga "
        "atau desis angin) mendominasi energi kanal frekuensi rendah-menengah. Oleh sebab itu, kami menerapkan "
        "transformasi <b>PCEN</b> (<i>Per-Channel Energy Normalization</i>) [3] melalui fungsi "
        "<i>librosa.pcen(S, sr=22050, hop_length=256)</i>:",
        st["BodyText"]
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
        "dengan <i>S</i>(<i>t, f</i>) menyatakan magnitudo linier pada kerangka waktu <i>t</i> dan pita Mel "
        "<i>f</i>, serta <i>M</i>(<i>t, f</i>) adalah tapis perata autoregresif yang menaksir aras derau latar "
        "stasioner pada masing-masing kanal frekuensi. Pembagian energi terhadap <i>M</i>(<i>t, f</i>) "
        "berfungsi sebagai kontrol penguatan otomatis (<i>automatic gain control</i>) yang memampatkan derau "
        "konstan dan menonjolkan transien kicauan burung, sebagaimana terlihat pada Gambar 2.",
        st["BodyTextNoIndent"]
    ))

    story.append(add_ieee_figure(
        "report/images/fig2_spectrogram_pcen_bioacoustics.png",
        "Gambar 2. Spektrogram PCEN yang diekstraksi pada sr = 22.050 Hz, n_mels = 64, n_fft = 2.048, "
        "hop_length = 256, dan power = 1,0 untuk (a) Bondol Jawa, (b) Cendrawasih, (c) Kutilang, serta "
        "(d) sampel uji. Garis putus-putus putih menandai pita vokal 1.000–9.000 Hz.",
        st, width=COL_W, height=184
    ))

    story.append(Paragraph("B. Komposisi Vektor 384 Fitur: 320 Statistik PCEN + 64 Spektrum Kejadian", st["Heading2"]))
    story.append(Paragraph(
        "Kicauan burung di dalam rekaman berdurasi beberapa detik sering kali hanya muncul pada sebagian kecil "
        "kerangka waktu, sedangkan sisa durasi rekaman berisi keheningan atau suara hutan. Agar ciri akustik "
        "kicauan tidak tenggelam ketika dirata-ratakan sepanjang waktu, fungsi <i>extract_features_v2</i> "
        "pada Sel 6 menggabungkan dua blok fitur menjadi vektor berdimensi <b>384 fitur</b> (bertipe "
        "<i>float32</i>) sebagaimana dirinci pada Tabel II:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Blok Ringkasan Statistik PCEN (320 Fitur, Indeks 0–319)</i>: Untuk masing-masing dari 64 pita "
        "Mel pada matriks PCEN berukuran (64, <i>T</i>), dihitung lima statistik sepanjang sumbu waktu "
        "(<i>axis = 1</i>), yakni nilai rata-rata (<i>mean</i>), simpangan baku (<i>std</i>), persentil ke-90 "
        "(<i>p90</i>), persentil ke-99 (<i>p99</i>), dan nilai maksimum (<i>max</i>). Kelima vektor berdimensi "
        "64 ini digabungkan menjadi 64 &times; 5 = <b>320 fitur</b>. Kehadiran persentil tinggi (<i>p90</i> "
        "dan <i>p99</i>) memastikan puncak energi suku kata kicauan tetap tertangkap meskipun burung hanya "
        "berkicau sesaat.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Blok Spektrum Kejadian / Event Spectrum (64 Fitur, Indeks 320–383)</i>: Pertama, dihitung "
        "frekuensi tengah ke-64 pita Mel menggunakan <i>librosa.mel_frequencies(n_mels=64, fmin=0, fmax=11025)</i>, "
        "lalu dipilih pita yang berada pada rentang frekuensi vokal burung <b>1.000 Hz hingga 9.000 Hz (1–9 kHz)</b>. "
        "Kedua, energi PCEN pada pita 1–9 kHz tersebut dijumlahkan untuk setiap kerangka waktu <i>t</i>:",
        st["bulletlist"]
    ))

    story.append(make_ieee_equation(
        "<i>E</i><sub>1–9k</sub>(<i>t</i>) = &Sigma;<sub><i>f</i> &le; 9 kHz, <i>f</i> &ge; 1 kHz</sub> PCEN(<i>f, t</i>)",
        "(3)", st
    ))

    story.append(Paragraph(
        "Ketiga, dipilih <b>15% kerangka waktu dengan energi <i>E</i><sub>1–9k</sub>(<i>t</i>) tertinggi</b>, "
        "yaitu sebanyak <i>K</i> = max(1, ceil(0,15 &times; <i>T</i>)) kerangka waktu teratas "
        "(<i>top_frame_idx</i>). Akhirnya, nilai PCEN pada seluruh 64 pita Mel dirata-ratakan khusus pada "
        "himpunan kerangka waktu aktif tersebut untuk menghasilkan <b>64 fitur spektrum kejadian</b>:",
        st["BodyTextNoIndent"]
    ))

    story.append(make_ieee_equation(
        "<b>e</b><sub>evt</sub> = (1 / <i>K</i>) &Sigma;<sub><i>t</i> (Top 15%)</sub> PCEN(:, <i>t</i>) &nbsp; (64 dim)",
        "(4)", st
    ))

    t2_data = [
        [
            Paragraph("<b>Blok Fitur</b>", st["tablecolhead"]),
            Paragraph("<b>Indeks</b>", st["tablecolhead"]),
            Paragraph("<b>Dim</b>", st["tablecolhead"]),
            Paragraph("<b>Definisi pada Kode (Sel 6 Notebook)</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("PCEN Mean", st["tablecopy"]),
            Paragraph("0–63", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.mean(pcen_S, axis=1); profil energi rata-rata", st["tablecopy"]),
        ],
        [
            Paragraph("PCEN Std", st["tablecopy"]),
            Paragraph("64–127", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.std(pcen_S, axis=1); variasi modulasi temporal", st["tablecopy"]),
        ],
        [
            Paragraph("PCEN P90", st["tablecopy"]),
            Paragraph("128–191", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.percentile(pcen_S, 90, axis=1); energi vokal aktif", st["tablecopy"]),
        ],
        [
            Paragraph("PCEN P99", st["tablecopy"]),
            Paragraph("192–255", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.percentile(pcen_S, 99, axis=1); puncak tahan pencilan", st["tablecopy"]),
        ],
        [
            Paragraph("PCEN Max", st["tablecopy"]),
            Paragraph("256–319", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("np.max(pcen_S, axis=1); intensitas maksimum kanal", st["tablecopy"]),
        ],
        [
            Paragraph("Event Spectrum", st["tablecopy"]),
            Paragraph("320–383", st["tablecopy_c"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("Rata-rata 64 pita Mel pada 15% frame terkuat di 1–9 kHz", st["tablecopy"]),
        ],
        [
            Paragraph("<b>Total Vektor</b>", st["tablecopy"]),
            Paragraph("<b>0–383</b>", st["tablecopy_c"]),
            Paragraph("<b>384</b>", st["tablecopy_c"]),
            Paragraph("<b>sr=22.050 Hz, n_fft=2.048, hop=256, n_mels=64</b>", st["tablecopy"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL II",
        "KOMPOSISI 384 FITUR AUDIO PADA FUNGSI EXTRACT_FEATURES_V2 (SEL 6 NOTEBOOK)",
        t2_data,
        [52, 34, 22, 135.9],
        st
    ))

    story.append(Paragraph("C. Verifikasi Determinisme dan Studi Ablasi Blok Fitur", st["Heading2"]))
    story.append(Paragraph(
        "Ekstraksi paralel terhadap 1.826 berkas latih dan 814 berkas uji pada Sel 7 selesai dalam waktu "
        "<b>62,31 detik</b>, menghasilkan matriks <i>feats2_train</i> berukuran (1.826, 384) dan "
        "<i>feats2_test</i> berukuran (814, 384) dengan <b>0 nilai NaN dan 0 nilai Inf</b>. Pengujian "
        "ekstraksi ulang terhadap 20 berkas acak (<i>SEED = 42</i>) menghasilkan selisih absolut maksimum "
        "sebesar <b>1,19 &times; 10<sup>&minus;7</sup></b> (jauh di bawah ambang batas 10<sup>&minus;5</sup>). "
        "Pemeriksaan diagnostik pada Sel 10 juga mengonfirmasi bahwa ke-64 kolom <i>Event Spectrum</i> "
        "memiliki simpangan baku positif (0 kolom konstan) dengan korelasi maksimum terhadap blok statistik "
        "PCEN sebesar <b>0,9231</b>.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Pada Sel 10 di notebook, kami melakukan studi ablasi resmi pada lipatan terkunci menggunakan "
        "<i>Pipeline(StandardScaler, LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))</i>. "
        "Seperti ditunjukkan pada Tabel III, penggabungan blok PCEN (320 dimensi) dan blok spektrum kejadian "
        "(64 dimensi) meningkatkan Macro-F1 dari 0,8393 menjadi <b>0,8484</b> (atau <b>0,8508</b> pada "
        "evaluasi <i>float64</i> Sel 11), yang didorong oleh kenaikan F1 kelas minoritas <i>Cendrawasih</i> "
        "dari 0,6215 menjadi <b>0,6474</b> (+2,59 poin persentase). Sebaliknya, eksperimen pemotongan audio "
        "menjadi jendela 4 detik dengan pergeseran 2 detik (<i>W1</i>, 8.231 jendela) justru menurunkan "
        "Macro-F1 ke <b>0,8150</b> karena banyak potongan jendela yang hanya berisi derau latar tanpa suara "
        "burung. Demikian pula, penambahan fitur hingga 512 dimensi (<i>v3_512</i>) memicu <i>overfitting</i> "
        "pada 83 klip <i>Cendrawasih</i> dan menjatuhkan skor Kaggle Public Leaderboard ke <b>0,64067</b>.",
        st["BodyText"]
    ))

    t3_data = [
        [
            Paragraph("<b>Konfigurasi Fitur</b>", st["tablecolhead"]),
            Paragraph("<b>Dim</b>", st["tablecolhead"]),
            Paragraph("<b>Bondol</b>", st["tablecolhead"]),
            Paragraph("<b>Cendra</b>", st["tablecolhead"]),
            Paragraph("<b>Kutilang</b>", st["tablecolhead"]),
            Paragraph("<b>Macro-F1</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("PCEN Saja (Sel 10)", st["tablecopy"]),
            Paragraph("320", st["tablecopy_c"]),
            Paragraph("0,9537", st["tablecopy_c"]),
            Paragraph("0,6215", st["tablecopy_c"]),
            Paragraph("0,9426", st["tablecopy_c"]),
            Paragraph("0,8393", st["tablecopy_c"]),
        ],
        [
            Paragraph("Kejadian Saja (Sel 10)", st["tablecopy"]),
            Paragraph("64", st["tablecopy_c"]),
            Paragraph("0,8716", st["tablecopy_c"]),
            Paragraph("0,3082", st["tablecopy_c"]),
            Paragraph("0,8588", st["tablecopy_c"]),
            Paragraph("0,6795", st["tablecopy_c"]),
        ],
        [
            Paragraph("<b>Gabungan v2 (Sel 9–10)</b>", st["tablecopy"]),
            Paragraph("<b>384</b>", st["tablecopy_c"]),
            Paragraph("<b>0,9586</b>", st["tablecopy_c"]),
            Paragraph("<b>0,6474</b>", st["tablecopy_c"]),
            Paragraph("<b>0,9391</b>", st["tablecopy_c"]),
            Paragraph("<b>0,8484*</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("Jendela 4d/2d W1 (Ditolak)", st["tablecopy"]),
            Paragraph("384", st["tablecopy_c"]),
            Paragraph("0,9438", st["tablecopy_c"]),
            Paragraph("0,5529", st["tablecopy_c"]),
            Paragraph("0,9482", st["tablecopy_c"]),
            Paragraph("0,8150", st["tablecopy_c"]),
        ],
        [
            Paragraph("Ekspansi v3_512 (LB 0,64067)", st["tablecopy"]),
            Paragraph("512", st["tablecopy_c"]),
            Paragraph("0,9601", st["tablecopy_c"]),
            Paragraph("0,7692", st["tablecopy_c"]),
            Paragraph("0,9428", st["tablecopy_c"]),
            Paragraph("0,8907", st["tablecopy_c"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL III",
        "HASIL STUDI ABLASI BLOK FITUR (SEL 10 NOTEBOOK) DAN EKSPERIMEN REPRESENTASI",
        t3_data,
        [81.9, 23, 31, 31, 37, 40],
        st,
        footnote_text="*Pada presisi float32 (Sel 9–10) LR mencatat Macro-F1 0,8484; pada presisi float64 (Sel 11) bernilai 0,8508."
    ))

    # =========================================================================
    # IV. METODOLOGI PEMODELAN DAN DEKOPLING KONSENSUS
    # =========================================================================
    story.append(Paragraph("IV. PEMODELAN DAN DEKOPLING KONSENSUS", st["Heading1"]))
    story.append(Paragraph("A. Spesifikasi Tiga Keluarga Pengklasifikasi Dasar", st["Heading2"]))
    story.append(Paragraph(
        "Pada Sel 11 di notebook (fungsi <i>fit_predict_all_models</i>), matriks fitur terlebih dahulu "
        "distandardisasi menggunakan <i>StandardScaler</i> yang dihitung murni dari sampel latih pada tiap "
        "lipatan (anti-<i>leakage</i>). Di atas fitur terstandardisasi tersebut, kami melatih tiga algoritma "
        "klasifikasi dengan karakteristik bidang batas keputusan yang saling melengkapi:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>v2_current (LR_C1 — Regresi Logistik Linier)</i>: Menggunakan "
        "<i>LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=42)</i> sebagai "
        "tolok ukur pemisah linier.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>C1 (LightGBM — Pohon Keputusan Gradient Boosting)</i> [4]: Menggunakan "
        "<i>LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, "
        "subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=42)</i>. Pembatasan "
        "jumlah daun (<i>num_leaves=15</i>) dan pencuplikan fitur per pohon (<i>colsample_bytree=0.5</i>) "
        "memaksa model mempelajari kombinasi lintas pita frekuensi tanpa menghafal satu kanal derau tertentu.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) <i>C2 (SVC_RBF_C3 — Support Vector Classifier Kernel RBF)</i> [5]: Menggunakan "
        "<i>SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', "
        "random_state=42)</i> yang mengukur kemiripan lokal berbasis jarak Euclidean di ruang fitur.",
        st["bulletlist"]
    ))

    story.append(Paragraph("B. Motivasi Dekopling dan Formulasi D1_Consensus", st["Heading2"]))
    story.append(Paragraph(
        "Pengujian validasi silang pada Sel 11 mengungkap sifat komplementer yang sangat jelas antara "
        "<b>C1 (LightGBM)</b> dan <b>C2 (RBF-SVC)</b>. Pada satu sisi, LightGBM unggul dalam membedakan "
        "ketiga spesies dikenal dengan <b>Macro-F1 tertutup mencapai 0,8766</b> (F1 <i>Cendrawasih</i> "
        "meningkat tajam dari 0,6552 menjadi <b>0,7308</b>). Akan tetapi, karena pohon keputusan membagi "
        "ruang fitur menggunakan bidang-bidang sejajar sumbu yang membentang tak terbatas ke ruang kosong, "
        "probabilitas <i>softmax</i> LightGBM cenderung terlalu yakin terhadap sampel asing (AUROC deteksi "
        "<i>Unknown</i> rata-rata 0,8690; AUROC minimum 0,8370).",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Pada sisi lain, kernel Gaussian RBF pada SVC memiliki sifat dukungan lokal: nilai "
        "exp(&minus;&gamma;||<b>x</b> &minus; <b>x</b><sub><i>i</i></sub>||<sup>2</sup>) meluruh menuju nol "
        "ketika vektor uji <b>x</b> berada jauh dari seluruh titik latih. Sifat ini membuat RBF-SVC jauh "
        "lebih andal dalam mendeteksi sampel <i>Unknown</i> (AUROC rata-rata naik ke <b>0,8855</b>; AUROC "
        "minimum <b>0,8666</b>), namun batas keputusannya yang halus kurang tajam untuk memisahkan kelas "
        "minoritas <i>Cendrawasih</i> (F1 0,6415; Macro-F1 turun ke 0,8450). Apabila probabilitas kedua model "
        "digabung secara konvensional (konfigurasi <b>C3</b>: <b>p</b><sub>fusi</sub> = 0,5 <b>p</b><sub>LGBM</sub> "
        "+ 0,5 <b>p</b><sub>SVC</sub>) dan dipakai sekaligus untuk memilih kelas, kelemahan SVC pada "
        "<i>Cendrawasih</i> menurunkan Macro-F1 tertutup menjadi <b>0,8646</b>.",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Untuk mendapatkan ketajaman klasifikasi LightGBM sekaligus kepekaan penolakan <i>open-set</i> dari "
        "RBF-SVC, kami memisahkan (<i>decouple</i>) aturan pemilihan label kelas dikenal dari aturan "
        "perhitungan skor keyakinan <i>open-set</i>. Kandidat label kelas dikenal selalu ditentukan murni "
        "oleh probabilitas LightGBM:",
        st["BodyText"]
    ))

    story.append(make_ieee_equation(
        "<i>y</i><sub>known</sub>(<b>x</b>) = arg max<sub><i>c</i></sub> <i>P</i><sub>LGBM</sub>(<i>y = c</i> | <b>x</b>)",
        "(5)", st
    ))

    story.append(Paragraph(
        "Selanjutnya, pada varian awal <b>D1</b>, skor keyakinan dihitung dari rata-rata probabilitas "
        "maksimum masing-masing model secara terpisah: <i>s</i><sub>D1</sub>(<b>x</b>) = 0,5 max<sub><i>c</i></sub> "
        "<i>P</i><sub>LGBM</sub>(<i>c</i> | <b>x</b>) + 0,5 max<sub><i>c'</i></sub> <i>P</i><sub>SVC</sub>(<i>c'</i> | <b>x</b>). "
        "Kelemahan rumusan D1 adalah mengabaikan apakah <i>c</i> dan <i>c'</i> merujuk pada spesies yang sama. "
        "Jika sebuah klip bising membuat LightGBM menebak <i>Bondol Jawa</i> dengan keyakinan 0,92 sedangkan "
        "SVC menebak <i>Kutilang</i> dengan keyakinan 0,92, varian D1 tetap memberikan skor 0,92 dan gagal "
        "menolak klip tersebut. Oleh karena itu, pada model final <b>D1_Consensus</b>, kami menghitung "
        "<b>probabilitas konsensus kelas</b> terlebih dahulu sebelum mengambil nilai maksimumnya:",
        st["BodyTextNoIndent"]
    ))

    story.append(make_ieee_equation(
        "<i>s</i><sub>Cons</sub>(<b>x</b>) = max<sub><i>c</i></sub> [ 0,5 <i>P</i><sub>LGBM</sub>(<i>c</i> | <b>x</b>) + 0,5 <i>P</i><sub>SVC</sub>(<i>c</i> | <b>x</b>) ]",
        "(6)", st
    ))
    story.append(make_ieee_equation(
        "<i>y</i><sub>final</sub>(<b>x</b>) = <i>y</i><sub>known</sub>(<b>x</b>) jika <i>s</i><sub>Cons</sub>(<b>x</b>) &ge; &tau;; &nbsp; selain itu <b>Unknown</b>",
        "(7)", st
    ))

    story.append(Paragraph(
        "Berdasarkan ketaksamaan segitiga fungsi maksimum, selalu berlaku <i>s</i><sub>Cons</sub>(<b>x</b>) "
        "&le; <i>s</i><sub>D1</sub>(<b>x</b>), di mana kesamaan hanya terjadi apabila LightGBM dan SVC mencapai "
        "puncak probabilitas pada spesies yang sama. Ketika kedua model saling bertentangan pada sinyal "
        "anomali, skor <i>s</i><sub>Cons</sub>(<b>x</b>) otomatis jatuh ke kisaran &le; 0,58 (jauh di bawah "
        "ambang &tau;), sehingga sampel tersebut langsung ditolak sebagai <b>Unknown</b>.",
        st["BodyTextNoIndent"]
    ))

    # =========================================================================
    # V. EVALUASI, VALIDASI, DAN HASIL EKSPERIMEN
    # =========================================================================
    story.append(Paragraph("V. EVALUASI, VALIDASI, DAN HASIL EKSPERIMEN", st["Heading1"]))
    story.append(Paragraph("A. Perbandingan Kinerja Enam Konfigurasi Model (Sel 11)", st["Heading2"]))
    story.append(Paragraph(
        "Tabel IV dan Gambar 3 merangkum hasil evaluasi 4-Fold OOF dan simulasi <i>open-set</i> dari keenam "
        "konfigurasi model pada Sel 11 di notebook (disimpan di <i>outputs/step_06_08b_results.csv</i>), "
        "dilengkapi dengan skor terverifikasi pada Kaggle Public Leaderboard.",
        st["BodyText"]
    ))

    t4_data = [
        [
            Paragraph("<b>Konfigurasi Model</b>", st["tablecolhead"]),
            Paragraph("<b>Macro<br/>F1</b>", st["tablecolhead"]),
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
        "TABEL IV",
        "PERBANDINGAN METRIK OOF 3 KELAS, AUROC DETEKSI UNKNOWN (LOSO), DAN SKOR KAGGLE PUBLIC LEADERBOARD (SEL 11)",
        t4_data,
        [60.9, 27, 30, 26, 34, 33, 33],
        st,
        footnote_text="Catatan: Untuk C1, D1, dan D1_Consensus, F1 Bondol Jawa = 0,9588, F1 Kutilang = 0,9402, dan Median SG = 0,9655."
    ))

    story.append(add_ieee_figure(
        "report/images/fig3_model_ablation_comparison.png",
        "Gambar 3. Perbandingan Closed-Set Macro-F1 (biru) dan Open-Set Unknown AUROC (oranye) pada 6 konfigurasi "
        "model sesuai Sel 11 notebook. D1_Consensus menyatukan Macro-F1 tertinggi (0,8766) dan AUROC tinggi (0,9067).",
        st, width=COL_W, height=136
    ))

    story.append(Paragraph("B. Evaluasi Diagnostik Per Kelas dan Per Kelompok Sumber (Sel 12)", st["Heading2"]))
    story.append(Paragraph(
        "Berdasarkan laporan klasifikasi OOF pada Sel 12 di notebook, model terpilih <b>D1_Consensus</b> "
        "mencapai akurasi keseluruhan sebesar <b>94,25%</b> (1.721 benar dari 1.826 klip; rata-rata makro "
        "presisi = 0,8875; <i>recall</i> = 0,8688; F1 = 0,8766). Rincian per spesies menunjukkan: "
        "(1) <i>Bondol Jawa</i> meraih presisi 0,9760, <i>recall</i> 0,9422 (1.059/1.124), dan F1 <b>0,9588</b>; "
        "(2) <i>Kutilang</i> meraih presisi 0,9057, <i>recall</i> 0,9774 (605/619), dan F1 <b>0,9402</b>; serta "
        "(3) <i>Cendrawasih</i> meraih presisi 0,7808, <i>recall</i> 0,6867 (57/83), dan F1 <b>0,7308</b>. "
        "Matriks konfusi pada Gambar 4(a) memperlihatkan bahwa kesalahan pada kelas minoritas <i>Cendrawasih</i> "
        "terbagi secara seimbang antara <i>Bondol Jawa</i> (14 klip) dan <i>Kutilang</i> (12 klip).",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Evaluasi per kelompok sumber pada Gambar 4(b) membuktikan ketahanan model terhadap perbedaan lokasi "
        "dan alat perekam: <b>11 dari 15 source_group mencapai akurasi di atas 93,7%</b>, dengan median "
        "akurasi kelompok sebesar <b>96,55%</b>. Dibandingkan tolok ukur Regresi Logistik pada Sel 9, "
        "penggunaan LightGBM pada D1_Consensus meningkatkan akurasi pada kelompok-kelompok tersulit: kelompok "
        "<i>d7bc3d5b...</i> (<i>Cendrawasih</i>, 3 klip di Fold 0) meningkat dari 0,00% menjadi <b>66,67%</b>; "
        "kelompok <i>660c17c0...</i> (<i>Cendrawasih</i>, 16 klip di Fold 1) meningkat dari 31,25% menjadi "
        "<b>37,50%</b>; dan kelompok <i>347254a6...</i> (<i>Bondol Jawa</i>, 82 klip di Fold 2) meningkat dari "
        "36,59% menjadi <b>43,90%</b>.",
        st["BodyText"]
    ))

    story.append(add_ieee_figure(
        "report/images/fig4_confusion_matrix_and_source_acc.png",
        "Gambar 4. Diagnostik OOF pada Sel 12 notebook. (a) Matriks konfusi 3 kelas dikenal pada 1.826 klip latih. "
        "(b) Akurasi OOF D1_Consensus pada seluruh 15 source_group yang diurutkan dari 100% hingga 37,50%.",
        st, width=COL_W, height=216
    ))

    story.append(Paragraph("C. Kalibrasi Ambang Unknown via Simulasi LOSO (Sel 13)", st["Heading2"]))
    story.append(Paragraph(
        "Untuk menentukan nilai ambang batas penolakan &tau; secara objektif tanpa melihat data uji, Sel 11 "
        "dan Sel 13 di notebook menjalankan protokol <b>Leave-One-Species-Out (LOSO) Retrained</b>. Secara "
        "bergiliran, satu spesies dari ketiga kelas latih disembunyikan dan diperlakukan sebagai kelas "
        "<i>Unknown</i>, sementara model dilatih ulang hanya menggunakan dua spesies lainnya pada pembagian "
        "4-<i>fold</i> yang sama. Kami kemudian menguji barisan kuantil <i>Q_GRID</i> = {0,05; 0,10; 0,15; "
        "0,20; 0,25; 0,30} dari distribusi skor keyakinan kelas dikenal pada tiga tingkat proporsi kemunculan "
        "<i>Unknown</i> (<i>SHARES</i> = 10%, 20%, dan 30%, masing-masing dirata-ratakan selama 20 kali "
        "pencuplikan acak dengan <i>SEED = 42</i>).",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "Sebagaimana ditunjukkan pada Tabel V dan Gambar 5(a), kurva rata-rata Macro-F1 4-kelas "
        "(<i>mean_all</i>) untuk <b>D1_Consensus</b> mencapai titik puncak pada kuantil <b><i>q*</i> = 0,10</b> "
        "dengan nilai <b>0,7412</b>, mengungguli C1 tunggal (0,7154) maupun Regresi Logistik (0,6801). "
        "Penerapan kuantil <i>q*</i> = 0,10 pada distribusi skor konsensus OOF 3-kelas menghasilkan nilai "
        "ambang batas final <b>&tau; = 0,9076</b>.",
        st["BodyText"]
    ))

    t5_data = [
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
        "TABEL V",
        "HASIL SIMULASI KALIBRASI KUANTIL OPEN-SET LOSO 3 KELAS (KELUARAN SEL 13 NOTEBOOK)",
        t5_data,
        [37.9, 34, 34, 34, 34, 34, 36],
        st
    ))

    story.append(Paragraph("D. Analisis 5 Klip Uji yang Berubah dan Prediksi Final (Sel 14–15)", st["Heading2"]))
    story.append(Paragraph(
        "Perbandingan langsung antara prediksi varian <b>D1</b> (Public LB: 0,67993) dan <b>D1_Consensus</b> "
        "(Public LB: <b>0,68053</b>) pada ke-814 berkas uji menunjukkan bahwa kedua model memberikan label "
        "yang identik pada 809 klip (99,39%) dan <b>hanya berbeda pada tepat 5 klip uji</b> sebagaimana "
        "diperlihatkan pada Gambar 5(b) dan Tabel VI:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) <i>Koreksi 3 Klip Kontradiktif menjadi Unknown</i>: Pada berkas uji <i>698540dda3c0</i> (indeks 14, "
        "LGBM=<i>Cendrawasih</i> vs. SVC=<i>Bondol Jawa</i>), <i>91645f626e7d</i> (indeks 293, LGBM=<i>Kutilang</i> "
        "vs. SVC=<i>Bondol Jawa</i>), dan <i>0e33ee0e52dc</i> (indeks 531, LGBM=<i>Kutilang</i> vs. "
        "SVC=<i>Cendrawasih</i>), kedua model sama-sama menghasilkan probabilitas puncak di atas 0,91 tetapi "
        "menunjuk pada spesies yang berbeda. Akibatnya, skor rata-rata puncak pada D1 tetap tinggi (0,9157; "
        "0,9102; dan 0,9441 &ge; &tau;<sub>D1</sub> = 0,9089) sehingga ketiganya lolos sebagai spesies dikenal. "
        "Sebaliknya, dengan Persamaan (6) pada <b>D1_Consensus</b>, ketidaksepakatan kelas antara kedua model "
        "menjatuhkan skor konsensus ke <b>0,5636</b>, <b>0,5775</b>, dan <b>0,5228</b> (&lt;&lt; &tau; = 0,9076), "
        "sehingga ketiga rekaman ambigu ini berhasil ditolak menjadi <b>Unknown</b>.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) <i>Pemulihan 2 Klip Bondol Jawa yang Disepakati Kedua Model</i>: Penurunan skor pada sampel-sampel "
        "kontradiktif di himpunan OOF menggeser persentil ke-10 (&tau;) dari 0,9089 (pada D1) menjadi "
        "0,9076 (pada D1_Consensus). Pergeseran 0,0013 ini memulihkan dua berkas uji yang disepakati sepenuhnya "
        "oleh LightGBM dan SVC sebagai <i>Bondol Jawa</i>—yakni <i>cb437feb0c5f</i> (skor 0,9081) dan "
        "<i>a7ef7b80f470</i> (skor 0,9088)—sehingga tidak terbuang menjadi <i>Unknown</i>.",
        st["bulletlist"]
    ))

    story.append(add_ieee_figure(
        "report/images/fig5_openset_score_distribution_and_contradiction.png",
        "Gambar 5. Analisis open-set dari Sel 13–14 notebook. (a) Kurva Macro-F1 simulasi LOSO terhadap kuantil q "
        "yang mencapai puncak pada q* = 0,10 (tau = 0,9076). (b) Perbandingan skor keyakinan pada 5 klip uji yang "
        "berubah label antara D1 dan D1_Consensus.",
        st, width=COL_W, height=210
    ))

    t6_data = [
        [
            Paragraph("<b>file_id (Indeks)</b>", st["tablecolhead"]),
            Paragraph("<b>Skor D1</b>", st["tablecolhead"]),
            Paragraph("<b>Skor Cons</b>", st["tablecolhead"]),
            Paragraph("<b>Label D1</b>", st["tablecolhead"]),
            Paragraph("<b>Label Cons</b>", st["tablecolhead"]),
        ],
        [
            Paragraph("698540dda3c0 (14)", st["tablecopy"]),
            Paragraph("0,9157", st["tablecopy_c"]),
            Paragraph("<b>0,5636</b>", st["tablecopy_c"]),
            Paragraph("Cendrawasih", st["tablecopy_c"]),
            Paragraph("<b>Unknown</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("91645f626e7d (293)", st["tablecopy"]),
            Paragraph("0,9102", st["tablecopy_c"]),
            Paragraph("<b>0,5775</b>", st["tablecopy_c"]),
            Paragraph("Kutilang", st["tablecopy_c"]),
            Paragraph("<b>Unknown</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("0e33ee0e52dc (531)", st["tablecopy"]),
            Paragraph("0,9441", st["tablecopy_c"]),
            Paragraph("<b>0,5228</b>", st["tablecopy_c"]),
            Paragraph("Kutilang", st["tablecopy_c"]),
            Paragraph("<b>Unknown</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("cb437feb0c5f (332)", st["tablecopy"]),
            Paragraph("0,9081", st["tablecopy_c"]),
            Paragraph("<b>0,9081</b>", st["tablecopy_c"]),
            Paragraph("Unknown", st["tablecopy_c"]),
            Paragraph("<b>Bondol Jawa</b>", st["tablecopy_c"]),
        ],
        [
            Paragraph("a7ef7b80f470 (794)", st["tablecopy"]),
            Paragraph("0,9088", st["tablecopy_c"]),
            Paragraph("<b>0,9088</b>", st["tablecopy_c"]),
            Paragraph("Unknown", st["tablecopy_c"]),
            Paragraph("<b>Bondol Jawa</b>", st["tablecopy_c"]),
        ],
    ]
    story.append(make_ieee_bw_table(
        "TABEL VI",
        "RINCIAN 5 KLIP UJI YANG BERUBAH ANTARA D1 DAN D1_CONSENSUS (SEL 14 NOTEBOOK)",
        t6_data,
        [71.9, 35, 37, 48, 52],
        st
    ))

    story.append(Paragraph(
        "Pada Sel 14 di notebook, model final <b>D1_Consensus</b> menghasilkan berkas <i>submission.csv</i> "
        "(814 baris unik, SHA-256: <i>abe68d049e20565675986cf47c2eea1c16f64352bfd5984ee8fe7ea4776a8249</i>) "
        "dengan proporsi prediksi: <b>Unknown = 351 klip (43,12%)</b>, <b>Bondol Jawa = 230 klip (28,26%)</b>, "
        "<b>Kutilang = 182 klip (22,36%)</b>, dan <b>Cendrawasih = 51 klip (6,27%)</b>. Jumlah prediksi "
        "<i>Unknown</i> pada masing-masing model <i>fold</i> juga sangat stabil ([364, 359, 312, 360]). "
        "Terakhir, pengujian ketahanan numerik (<i>perturbation test</i>) pada Sel 15 dengan gangguan relatif "
        "10<sup>&minus;7</sup> &times; <i>N</i>(0, 1) membuktikan bahwa <b>809 dari 814 label uji (99,39%) "
        "tetap identik</b> (hanya 5 klip tepat di sekitar ambang &tau; yang bergeser).",
        st["BodyText"]
    ))

    # =========================================================================
    # VI. KESIMPULAN DAN SARAN PENGEMBANGAN
    # =========================================================================
    story.append(Paragraph("VI. KESIMPULAN DAN SARAN", st["Heading1"]))
    story.append(Paragraph(
        "Berdasarkan hasil eksperimen dan verifikasi menyeluruh pada notebook, diperoleh empat kesimpulan utama:",
        st["BodyText"]
    ))
    story.append(Paragraph(
        "1) Pemisahan validasi <b>4-Fold Group-Balanced Split</b> berbasis <i>source_group</i> mutlak "
        "diperlukan karena ke-15 kelompok sumber pada data latih masing-masing hanya berisi satu spesies.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "2) Ekstraksi <b>384 fitur</b> pada <b>22.050 Hz</b> (320 statistik PCEN + 64 spektrum kejadian pada "
        "15% <i>frame</i> terkuat di pita 1–9 kHz) secara nyata meningkatkan F1 kelas minoritas "
        "<i>Cendrawasih</i> dan menghindari <i>overfitting</i> yang terjadi pada ekspansi 512 fitur maupun "
        "segmentasi jendela 4 detik.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "3) Arsitektur <b>D1_Consensus</b> berhasil menggabungkan ketajaman klasifikasi LightGBM (Macro-F1 "
        "OOF <b>0,8766</b>) dengan kemampuan penolakan sampel asing dari konsensus LightGBM–SVC (AUROC "
        "<b>0,9067</b>), serta menyaring sampel uji yang memicu kontradiksi antarmodel.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "4) Kalibrasi ambang penolakan <i>Unknown</i> menggunakan simulasi <b>LOSO</b> pada <i>q*</i> = 0,10 "
        "(&tau; = 0,9076) mengantarkan model meraih skor <b>0,68053</b> pada Kaggle Public Leaderboard.",
        st["bulletlist"]
    ))
    story.append(Paragraph(
        "Sebagai arah pengembangan selanjutnya, kinerja pada kelompok rekaman <i>Cendrawasih</i> yang bising "
        "(seperti <i>660c17c0...</i>) dapat ditingkatkan melalui pencampuran derau latar lintas kelompok "
        "(<i>cross-group background mixup</i>) serta kalibrasi ambang penolakan <i>Unknown</i> yang adaptif "
        "untuk setiap kelas (<i>class-specific rejection threshold</i>).",
        st["BodyText"]
    ))

    # =========================================================================
    # REFERENSI (IEEE Style, 8pt Times New Roman)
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
    generate_pdf([
        "output/DatSci_NPC Masih Mikir_Laporan_FINAL.pdf",
        "outputs/DatSci_NPC Masih Mikir_Laporan_FINAL.pdf",
        "DatSci_NPC Masih Mikir_Laporan_FINAL.pdf",
        "DatSci_NPC Masih Mikir_Laporan.pdf",
    ])
