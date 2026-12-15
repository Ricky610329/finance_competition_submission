"""把白話版報告（docs/report/index.html）轉成 PDF：docs/report/report.pdf。

列印版的調整：所有「展開細節」打開、固定淺色、每章從新的一頁開始、表格與卡片盡量不跨頁、頁尾加頁碼。
用本機的 Chrome 無頭模式列印（不呼叫任何 API）；頁碼用 pypdf 與 reportlab 疊上去。

uv run --with pypdf --with reportlab python scripts/build_pdf.py [--html docs/report/index.html] [--out docs/report/report.pdf]
先跑 scripts/build_report.py 產生最新的 HTML。
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chromium-browser",
]

PRINT_CSS = """
<style id="print-overrides">
@page { size: A4; margin: 16mm 13mm 18mm 13mm; }
@media print {
  html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  nav.toc, .tabs, .theme, .scrollhint, .hint { display: none !important; }
  body { font-size: 13px; }
  main.in { max-width: none; padding: 0; }
  :root { --page: #fff !important; }
  html, body { background: #fff !important; }
  article h2 { margin-top: 0 !important; padding-top: 0 !important; border-top: 0 !important; }
  h2 ~ h2 { break-before: page; }
  h2, h3 { break-after: avoid; }
  blockquote, .wcard, details, figure, tr, .tile, .kn, svg { break-inside: avoid; }
  .tbl { overflow: visible; }
  .arch { overflow: visible !important; }
  .arch svg { min-width: 0 !important; width: 100% !important; }
  .pcols, .cols2 { grid-template-columns: 1fr !important; }
  .widget[data-widget="events"] .chart { zoom: 0.85; }
  .tbl table { min-width: 0 !important; }
  details > summary { pointer-events: none; }
  article details > summary::before, article details > summary::after { content: none !important; }
  a { color: inherit; text-decoration: none; }
}
</style>
<script>
document.documentElement.dataset.theme = 'light';
window.addEventListener('load', () => {
  document.querySelectorAll('details').forEach((d) => { d.open = true; });
});
</script>
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if Path(c).exists() or shutil.which(c):
            return c
    raise SystemExit("找不到 Chrome；請安裝 Google Chrome 或改用瀏覽器的「列印成 PDF」")


def chrome_print(page_html: str, pdf: Path) -> None:
    """用無頭 Chrome 把一份完整的 HTML 文字印成 PDF（版面由 HTML 內的 @page 決定）。"""
    if pdf.exists():
        pdf.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "print.html"
        page.write_text(page_html, encoding="utf-8")
        cmd = [find_chrome(), "--headless=new", "--disable-gpu", f"--user-data-dir={Path(tmp) / 'profile'}",
               "--no-pdf-header-footer", "--virtual-time-budget=15000", f"--print-to-pdf={pdf}", page.as_uri()]
        subprocess.run(cmd, check=True, capture_output=True)
    if not pdf.exists() or pdf.stat().st_size == 0:
        raise SystemExit("Chrome 沒有產生 PDF")


def print_html(html: Path, pdf: Path) -> None:
    text = html.read_text(encoding="utf-8")
    if "</head>" not in text:
        raise SystemExit(f"{html} 不是完整的 HTML")
    chrome_print(text.replace("</head>", PRINT_CSS + "</head>", 1), pdf)


def add_page_numbers(pdf: Path, title: str, skip: int = 0, subject: str = "finance_competition 白話版總整理") -> int:
    """在頁尾置中蓋「頁碼 / 總頁數」；前 skip 頁（例如封面）不蓋。"""
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen import canvas

    writer = PdfWriter(clone_from=str(pdf))
    total = len(writer.pages)
    for i, page in enumerate(writer.pages, 1):
        if i <= skip:
            continue
        w, h = float(page.mediabox.width), float(page.mediabox.height)
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=(w, h))
        c.setFont("Helvetica", 8)
        c.setFillGray(0.45)
        c.drawCentredString(w / 2, 22, f"{i} / {total}")
        c.save()
        buf.seek(0)
        page.merge_page(PdfReader(buf).pages[0])
    writer.add_metadata({"/Title": title, "/Subject": subject})
    tmp = pdf.with_suffix(".tmp.pdf")
    with tmp.open("wb") as f:
        writer.write(f)
    os.replace(tmp, pdf)
    return total


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", default=str(ROOT / "docs" / "report" / "index.html"))
    parser.add_argument("--out", default=str(ROOT / "docs" / "report" / "report.pdf"))
    parser.add_argument("--title", default="用 AI 模擬台灣人的想法：做了什麼、做到哪、哪裡還不行")
    args = parser.parse_args()
    html, pdf = Path(args.html), Path(args.out)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    print_html(html, pdf)
    pages = add_page_numbers(pdf, args.title)
    print(f"寫入 {pdf}（{pages} 頁，{pdf.stat().st_size / 1e6:.1f} MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
