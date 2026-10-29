import json

with open("DatSci_NPC Masih Mikir_Notebook.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for idx in [10, 11, 12, 13, 14]:
    outputs = nb["cells"][idx].get("outputs", [])
    print(f"Cell {idx} output count: {len(outputs)}")
    for out in outputs:
        if "text" in out:
            txt = "".join(out["text"])
            print(f"   [text preview]: {txt[:120].strip()}")
