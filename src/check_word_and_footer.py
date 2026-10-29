import sys
import zipfile
import xml.etree.ElementTree as ET
import subprocess

sys.stdout.reconfigure(encoding="utf-8")

docx_path = "template/Docx/conference-template-a4.docx"
with zipfile.ZipFile(docx_path, "r") as z:
    for name in ["word/footer1.xml", "word/footer2.xml", "word/footer3.xml", "word/numbering.xml"]:
        print(f"=== {name} ===")
        print(z.read(name).decode("utf-8")[:1500])

print("\n=== CHECKING MS WORD COM AVAILABILITY ===")
res = subprocess.run(
    ["powershell", "-NoProfile", "-Command", "try { $w = New-Object -ComObject Word.Application; $v = $w.Version; $w.Quit(); Write-Output \"WORD_OK:$v\" } catch { Write-Output \"WORD_ERR:$_\" }"],
    capture_output=True, text=True
)
print(res.stdout.strip())
