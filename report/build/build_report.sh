#!/usr/bin/env bash
# Two-pass build of the technical report: pass 1 renders, page numbers of headings are read
# from the PDF, pass 2 writes them into the static table of contents.
set -e
cd "$(dirname "$0")/../.."
rm -f report/build/toc_pages.json
for pass in 1 2; do
  node report/build/final_report.js
  (cd report && zip -d technical_report.docx '*/' >/dev/null 2>&1 || true; soffice --headless --convert-to pdf technical_report.docx >/dev/null 2>&1)
  python3 - <<'PY'
import json, subprocess
heads = json.load(open("report/build/toc_headings.json"))
n = int([l for l in subprocess.run(["pdfinfo", "report/technical_report.pdf"], capture_output=True, text=True).stdout.splitlines() if l.startswith("Pages")][0].split()[-1])
pages = {}
for pg in range(4, n + 1):   # skip cover, abstract, contents
    txt = subprocess.run(["pdftotext", "-f", str(pg), "-l", str(pg), "-layout", "report/technical_report.pdf", "-"], capture_output=True, text=True).stdout
    lines = {l.strip() for l in txt.splitlines()}
    for h in heads:
        if h not in pages and h in lines:
            pages[h] = pg
missing = [h for h in heads if h not in pages]
json.dump(pages, open("report/build/toc_pages.json", "w"), indent=1)
print(f"pages: {n}; headings located {len(pages)}/{len(heads)}; missing: {missing}")
PY
done
