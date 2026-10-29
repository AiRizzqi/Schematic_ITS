import os
import json
from pypdf import PdfReader

nb = json.loads(open("DatSci_NPC Masih Mikir_Notebook.ipynb", encoding="utf-8").read())
print(f"=== VERIFYING NOTEBOOK: DatSci_NPC Masih Mikir_Notebook.ipynb ===")
print(f"  Total cells: {len(nb['cells'])}")
img_cells = []
for i, c in enumerate(nb["cells"]):
    for out in c.get("outputs", []):
        if "data" in out and "image/png" in out["data"]:
            img_cells.append(i + 1)
print(f"  Cells with embedded PNG figures: {img_cells} (Total = {len(img_cells)} figures)")

for pdf_path in [
    "output/DatSci_NPC Masih Mikir_Laporan_FINAL.pdf",
    "DatSci_NPC Masih Mikir_Laporan_FINAL.pdf",
    "DatSci_NPC Masih Mikir_Laporan.pdf",
]:
    size_mb = os.path.getsize(pdf_path) / (1024 * 1024)
    reader = PdfReader(pdf_path)
    n_pages = len(reader.pages)
    fonts = set()
    for page in reader.pages:
        res = page.get("/Resources", {})
        f_dict = res.get("/Font", {})
        for k, v in f_dict.items():
            obj = v.get_object()
            fonts.add(str(obj.get("/BaseFont", "")))
    print(f"=== VERIFYING PDF: {pdf_path} ===")
    print(f"  Size: {size_mb:.3f} MB | Pages: {n_pages} | Fonts: {sorted(fonts)}")
