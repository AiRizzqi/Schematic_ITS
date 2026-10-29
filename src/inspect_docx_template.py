import zipfile
import xml.etree.ElementTree as ET

docx_path = "template/Docx/conference-template-a4.docx"
with zipfile.ZipFile(docx_path, "r") as z:
    print("Files in docx:", z.namelist())
    doc_xml = z.read("word/document.xml")
    styles_xml = z.read("word/styles.xml")

root = ET.fromstring(doc_xml)
ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

print("\n=== SECTION PROPERTIES (MARGINS & COLUMNS) ===")
for sectPr in root.findall(".//w:sectPr", ns):
    pgSz = sectPr.find("w:pgSz", ns)
    pgMar = sectPr.find("w:pgMar", ns)
    cols = sectPr.find("w:cols", ns)
    print("  pgSz :", pgSz.attrib if pgSz is not None else None)
    print("  pgMar:", pgMar.attrib if pgMar is not None else None)
    if cols is not None:
        print("  cols :", cols.attrib)
        for col in cols.findall("w:col", ns):
            print("    col:", col.attrib)

print("\n=== FIRST 25 PARAGRAPHS IN DOCX TEMPLATE ===")
for i, p in enumerate(root.findall(".//w:p", ns)[:25]):
    pStyle = p.find(".//w:pStyle", ns)
    style_val = pStyle.attrib.get(f"{{{ns['w']}}}val") if pStyle is not None else "Normal"
    texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
    full_txt = "".join(texts).strip()
    if full_txt:
        print(f"  [{i:02d}] ({style_val}): {full_txt[:100]}")
