import sys
import zipfile
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding="utf-8")

try:
    import docx
    print("python-docx installed:", docx.__version__)
except ImportError:
    print("python-docx NOT installed")

try:
    import win32com.client
    print("pywin32 installed")
except ImportError:
    print("pywin32 NOT installed (can use PowerShell Word.Application COM)")

docx_path = "template/Docx/conference-template-a4.docx"
with zipfile.ZipFile(docx_path, "r") as z:
    doc_xml = z.read("word/document.xml").decode("utf-8")
    num_xml = z.read("word/numbering.xml").decode("utf-8")
    rels_xml = z.read("word/_rels/document.xml.rels").decode("utf-8")

print("\n=== document.xml.rels ===")
print(rels_xml)

droot = ET.fromstring(doc_xml)
ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
body = droot.find("w:body", ns)
print(f"\nTotal direct children of w:body: {len(body)}")
for idx, child in enumerate(body):
    tag = child.tag.split("}")[-1]
    sectPr = child.find(".//w:sectPr", ns)
    pStyle = child.find(".//w:pStyle", ns)
    st = pStyle.attrib.get(f"{{{ns['w']}}}val") if pStyle is not None else ""
    txt = "".join(t.text for t in child.findall(".//w:t", ns) if t.text).strip()
    if sectPr is not None or tag == "tbl" or idx < 18 or idx > len(body) - 10:
        print(f"  [{idx:02d}] tag={tag:6s} style={st:15s} has_sectPr={sectPr is not None} | {txt[:80]}")
        if sectPr is not None:
            print("       sectPr:", ET.tostring(sectPr, encoding="unicode"))
