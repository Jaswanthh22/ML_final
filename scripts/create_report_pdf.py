"""Convert reports/project_report.md to PDF (uses Google Chrome to print)."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import mistune

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CSS = """@page{size:A4;margin:18mm 17mm}table{break-inside:avoid}body{font-variant-numeric:lining-nums;font:10.5pt/1.5 Charter,Georgia,serif;color:#191919}h1{font-size:22pt;line-height:1.2;margin:0 0 8pt}
h2{font-size:13.5pt;margin:18pt 0 6pt;break-after:avoid}h1,h2,table{font-family:Helvetica,Arial,sans-serif}table{border-collapse:collapse;width:100%;font-size:8.8pt;margin:8pt 0}
th,td{border-bottom:.6pt solid #c8ccd0;padding:3.5pt 6pt;text-align:left;vertical-align:top}th{background:#f1f3f5}tr{break-inside:avoid}img{max-width:100%;max-height:80mm;display:block;margin:8pt auto 4pt}
p:has(img){break-inside:avoid;break-after:avoid}code{font-size:9pt}"""
chrome = next((c for c in ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome") or "", shutil.which("chromium") or ""] if c and Path(c).exists()), None)
if chrome is None:
    raise SystemExit("Google Chrome or Chromium is required to print the PDF.")
body = mistune.create_markdown(plugins=["table"])((REPORTS / "project_report.md").read_text())
with tempfile.TemporaryDirectory() as tmp:
    page = Path(tmp) / "report.html"
    page.write_text(f"<!doctype html><meta charset=utf-8><base href='{REPORTS.as_uri()}/'><title>ClaimGuard report</title><style>{CSS}</style>{body}")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={REPORTS / 'project_report.pdf'}", page.as_uri()], check=True, capture_output=True)
print("Wrote reports/project_report.pdf")
