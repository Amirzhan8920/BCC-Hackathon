"""Вспомогательный скрипт: Markdown → PDF (для проверки PDF-входа агента).

python tools/md2pdf.py examples/requirements.md examples/requirements.pdf
"""
import sys
from pathlib import Path

import markdown
import pymupdf

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts", "/Library/Fonts", "/System/Library/Fonts/Supplemental"]

CSS = """
@font-face {font-family: base; src: url(DejaVuSans.ttf);}
@font-face {font-family: base; src: url(DejaVuSans-Bold.ttf); font-weight: bold;}
@font-face {font-family: mono; src: url(DejaVuSansMono.ttf);}
* {font-family: base; font-size: 10pt;}
h1 {font-size: 18pt;} h2 {font-size: 15pt;} h3 {font-size: 13pt;} h4 {font-size: 11.5pt;}
code, pre {font-family: mono; font-size: 8.5pt;}
table {border-collapse: collapse;} td, th {border: 1px solid #888; padding: 2px;}
"""


def main(src: str, dst: str) -> None:
    html = markdown.markdown(Path(src).read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    font_dir = next((d for d in FONT_DIRS if Path(d, "DejaVuSans.ttf").exists()), None)
    if font_dir is None:
        sys.exit("Не найден шрифт DejaVuSans.ttf")
    story = pymupdf.Story(html=html, user_css=CSS, archive=pymupdf.Archive(font_dir))
    writer = pymupdf.DocumentWriter(dst)
    rect = pymupdf.paper_rect("a4")
    where = rect + (40, 40, -40, -40)
    more = True
    while more:
        dev = writer.begin_page(rect)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    print(f"PDF: {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
