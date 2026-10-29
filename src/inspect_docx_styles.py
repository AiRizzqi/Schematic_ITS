import sys
import zipfile
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding="utf-8")

docx_path = "template/Docx/conference-template-a4.docx"
with zipfile.ZipFile(docx_path, "r") as z:
    styles_xml = z.read("word/styles.xml")
    doc_xml = z.read("word/document.xml")
    f1 = z.read("word/footer1.xml")
    f2 = z.read("word/footer2.xml")
    f3 = z.read("word/footer3.xml")

ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
sroot = ET.fromstring(styles_xml)
print("=== DETAILED STYLES IN conference-template-a4.docx ===")
for st in sroot.findall("w:style", ns):
    sid = st.attrib.get(f"{{{ns['w']}}}styleId")
    if sid in ["Normal", "papertitle", "Author", "Affiliation", "Abstract", "Keywords", "Heading1", "Heading2", "Heading3", "Heading4", "Heading5", "BodyText", "bulletlist", "figurecaption", "tablehead", "tablecolhead", "tablecopy", "references"]:
        print(f"--- {sid} ---")
        print(ET.tostring(st, encoding="unicode"))

print("\n=== FOOTERS ===")
for idx, fx in enumerate([f1, f2, f3], 1):
    froot = ET.fromstring(fx)
    ftxt = "".join([t.text for t in froot.findall(".//w:t", ns) if t.text])
    print(f"Footer {idx}: {ftxt!r}")
