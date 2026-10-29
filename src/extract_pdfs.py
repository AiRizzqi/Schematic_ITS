import pypdf
from pathlib import Path

out = []
for fn in ["NPC Guidebook - Data Science REVISED.pdf", "PPT TM DatSci.pdf"]:
    r = pypdf.PdfReader(fn)
    out.append(f"================ {fn} ({len(r.pages)} pages) ================")
    for i, p in enumerate(r.pages):
        txt = p.extract_text() or ""
        if txt.strip():
            out.append(f"--- Page {i+1} ---\n{txt.strip()}")

Path("outputs/official_rules_extracted.txt").write_text("\n\n".join(out), encoding="utf-8")
print("Done! Total chars:", sum(len(x) for x in out))
