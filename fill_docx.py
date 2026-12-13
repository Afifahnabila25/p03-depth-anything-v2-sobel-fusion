"""Mengisi kunci [X.y.z] di naskah .docx dengan angka dari report.py.

python -m p03.fill_docx naskah.docx results/angka_tahap3.json naskah_terisi.docx

Kunci yang tidak ditemukan di JSON dibiarkan apa adanya dan dicetak, supaya
mudah dicek sebelum naskah diekspor ke PDF.
"""
import json
import re
import sys
import zipfile
from xml.sax.saxutils import escape

KEY = re.compile(r"\[((?:V|T|G|F|H1|H2|H3|VH1|VH2|VH3|meta|dmeta)\.[^\[\]<>\s]+?)\]")


def main():
    src, keys_path, dst = sys.argv[1:4]
    keys = json.load(open(keys_path, encoding="utf-8"))
    missing, n = set(), 0
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.startswith("word/") and item.filename.endswith(".xml"):
                text = data.decode("utf-8")

                def sub(m):
                    nonlocal n
                    k = m.group(1)
                    if k in keys:
                        n += 1
                        return escape(str(keys[k]))
                    missing.add(k)
                    return m.group(0)

                data = KEY.sub(sub, text).encode("utf-8")
            zout.writestr(item, data)
    print(f"{n} kunci diganti -> {dst}")
    if missing:
        print("Belum ada nilainya:", ", ".join(sorted(missing)))


if __name__ == "__main__":
    main()
