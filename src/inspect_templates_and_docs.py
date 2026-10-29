import os
import shutil
from pypdf import PdfReader

print("=== 1. CHECKING AVAILABLE COMPILERS ===")
for cmd in ["pdflatex", "xelatex", "lualatex", "typst", "pandoc", "soffice"]:
    print(f"  {cmd:10s}: {shutil.which(cmd)}")

print("\n=== 2. CHECKING TEMPLATE DIRECTORY ===")
for root, dirs, files in os.walk("template"):
    for f in files:
        p = os.path.join(root, f)
        print(f"  {p} ({os.path.getsize(p)} bytes)")

print("\n=== 3. EXTRACTING REPORT RULES FROM GUIDEBOOK ===")
reader_gb = PdfReader("NPC Guidebook - Data Science REVISED.pdf")
print(f"Guidebook pages: {len(reader_gb.pages)}")
for i, page in enumerate(reader_gb.pages):
    txt = page.extract_text() or ""
    if any(k in txt.lower() for k in ["laporan", "template", "paper", "pdf", "halaman", "10 mb", "ieee", "bab", "struktur"]):
        print(f"\n--- Guidebook Page {i+1} ---")
        print(txt)

print("\n=== 4. EXTRACTING REPORT RULES FROM PPT TM ===")
reader_tm = PdfReader("PPT TM DatSci.pdf")
print(f"PPT TM pages: {len(reader_tm.pages)}")
for i, page in enumerate(reader_tm.pages):
    txt = page.extract_text() or ""
    if any(k in txt.lower() for k in ["laporan", "template", "paper", "pdf", "halaman", "ieee", "submit", "pengumpulan", "berkas"]):
        print(f"\n--- PPT TM Page {i+1} ---")
        print(txt)
