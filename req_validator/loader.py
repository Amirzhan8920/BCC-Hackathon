"""Чтение документа требований: PDF, DOCX, Markdown, TXT.

Всё приводится к «markdown-подобному» тексту: заголовки с #, маркеры списков,
таблицы в виде строк `| a | b |`. Так нарезчик работает одинаково для всех форматов.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .models import Document, Page

BULLETS = "•●▪◦‣∙·–-*"


def load_document(path: str | Path) -> Document:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Файл не найден: {p}")
    ext = p.suffix.lower()
    if ext == ".pdf":
        pages = _load_pdf(p)
        fmt = "pdf"
    elif ext == ".docx":
        pages = [Page(1, _load_docx(p))]
        fmt = "docx"
    elif ext in (".md", ".markdown", ".txt", ""):
        pages = [Page(1, p.read_text(encoding="utf-8"))]
        fmt = "markdown" if ext in (".md", ".markdown") else "text"
    else:
        raise ValueError(f"Неподдерживаемый формат: {ext}. Поддерживаются .pdf, .docx, .md, .txt")
    pages = [Page(pg.number, _normalize(pg.text)) for pg in pages]
    if not any(pg.text.strip() for pg in pages):
        raise ValueError(
            "Из документа не извлечён текст. Если это скан, распознайте его (OCR) и запустите снова."
        )
    return Document(path=str(p), fmt=fmt, title=_guess_title(pages, p), pages=pages)


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace(" ", " ").replace(" ", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _guess_title(pages: list[Page], p: Path) -> str:
    for line in pages[0].text.splitlines():
        s = line.strip().lstrip("#").strip().strip("*").strip()
        if s and not s.startswith("|"):
            return s[:200]
    return p.stem


# ---------------------------------------------------------------- PDF

def _load_pdf(path: Path) -> list[Page]:
    import pymupdf

    doc = pymupdf.open(str(path))
    sizes: Counter = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for s in line["spans"]:
                    if s["text"].strip():
                        sizes[round(s["size"], 1)] += len(s["text"])
    body = sizes.most_common(1)[0][0] if sizes else 10.0
    heading_sizes = sorted({sz for sz in sizes if sz >= body * 1.12}, reverse=True)

    pages: list[Page] = []
    cont_cols: list[tuple[float, float]] | None = None  # столбцы таблицы, оборванной концом прошлой страницы
    for page in doc:
        items: list[tuple[float, str]] = []
        tables = []
        try:
            tables = list(page.find_tables().tables)
        except Exception:  # noqa: BLE001 — таблицы опциональны
            tables = []
        boxes = [pymupdf.Rect(t.bbox) for t in tables]
        for t in tables:
            rows = _table_rows(page, t)
            md = _rows_to_md(rows)
            if md:
                items.append((t.bbox[1], md))
        # продолжение таблицы из одной строки: find_tables её не видит, но рамки ячеек нарисованы
        if cont_cols and not any(t.bbox[1] < 80 for t in tables):
            row, box = _continuation_row(page, cont_cols)
            if row:
                items.append((-1.0, row))
                boxes.append(box)
        cont_cols = None
        if tables and tables[-1].bbox[3] > page.rect.height - 80:
            try:
                cont_cols = [(c[0], c[2]) for c in tables[-1].rows[-1].cells if c]
            except Exception:  # noqa: BLE001
                cont_cols = None
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            r = pymupdf.Rect(b["bbox"])
            if any(_mostly_inside(r, bx) for bx in boxes):
                continue
            items.append((b["bbox"][1], _block_to_md(b, body, heading_sizes)))
        items.sort(key=lambda x: x[0])
        pages.append(Page(page.number + 1, "\n\n".join(t for _, t in items if t.strip())))
    return pages


def _continuation_row(page, cols: list[tuple[float, float]]):
    """Строка таблицы вверху страницы, продолжающая таблицу прошлой страницы: слова раскладываем по столбцам."""
    import pymupdf

    x0, x1 = cols[0][0], cols[-1][1]
    rects = [g["rect"] for g in page.get_drawings() if g["rect"].y0 < 80 and g["rect"].x0 >= x0 - 2 and g["rect"].x1 <= x1 + 2]
    if not rects:
        return "", None
    y_bot = max(r.y1 for r in rects)
    cells = [""] * len(cols)
    for w in page.get_text("words"):
        if w[3] > y_bot + 1 or w[0] < x0 - 2 or w[2] > x1 + 2:
            continue
        xc = (w[0] + w[2]) / 2
        idx = next((i for i, (a, b) in enumerate(cols) if a <= xc < b), None)
        if idx is not None:
            cells[idx] = (cells[idx] + " " + w[4]).strip()
    if sum(bool(c) for c in cells) < 2:
        return "", None
    return "| " + " | ".join(cells) + " |", pymupdf.Rect(x0 - 2, 0, x1 + 2, y_bot + 1)


def _table_rows(page, table) -> list[list[str]]:
    """Текст ячеек берём по их рамкам: так сохраняется порядок слов и знаков препинания."""
    import pymupdf

    try:
        rows = []
        for row in table.rows:
            rows.append([
                page.get_text("text", clip=pymupdf.Rect(c)).strip() if c else "" for c in row.cells
            ])
        if rows and any(any(r) for r in rows):
            return rows
    except Exception:  # noqa: BLE001
        pass
    return table.extract()


def _mostly_inside(r, box) -> bool:
    inter = r & box
    return not inter.is_empty and inter.get_area() >= 0.6 * max(r.get_area(), 1e-6)


def _rows_to_md(rows: list[list]) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in row] for row in rows if row]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _block_to_md(block: dict, body: float, heading_sizes: list[float]) -> str:
    lines_out: list[str] = []
    for line in block.get("lines", []):
        spans = [s for s in line["spans"] if s["text"].strip()]
        if not spans:
            continue
        text = "".join(s["text"] for s in line["spans"]).strip()
        size = max(round(s["size"], 1) for s in spans)
        bold = all(s["flags"] & 16 for s in spans)
        lines_out.append((text, size, bold))
    if not lines_out:
        return ""
    # заголовок: весь блок крупным шрифтом или короткий жирный блок без точки в конце
    text_all = " ".join(t for t, _, _ in lines_out)
    max_size = max(sz for _, sz, _ in lines_out)
    if max_size in heading_sizes and len(text_all) < 160:
        level = min(heading_sizes.index(max_size) + 1, 4)
        return "#" * level + " " + text_all
    if all(b for _, _, b in lines_out) and len(text_all) < 90 and not text_all.endswith((".", ":", ";")):
        return "#### " + text_all
    # абзац / список: строки, начинающиеся с маркера, начинают новый пункт
    paras: list[str] = []
    for t, _, _ in lines_out:
        if t[0] in BULLETS and len(t) > 1 and t[1] == " " or re.match(r"^\d+[.)]\s", t):
            paras.append(("* " + t[2:]) if t[0] in BULLETS else t)
        elif paras:
            paras[-1] = paras[-1] + " " + t
        else:
            paras.append(t)
    return "\n".join(paras)


# ---------------------------------------------------------------- DOCX

def _load_docx(path: Path) -> str:
    import docx

    d = docx.Document(str(path))
    out: list[str] = []
    body = d.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = docx.text.paragraph.Paragraph(child, d)
            t = para.text.strip()
            if not t:
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            m = re.search(r"(heading|заголовок)\s*(\d)", style)
            if m:
                out.append("#" * int(m.group(2)) + " " + t)
            elif "list" in style or "спис" in style:
                out.append("* " + t)
            else:
                out.append(t)
        elif tag == "tbl":
            tbl = docx.table.Table(child, d)
            rows = [[c.text for c in r.cells] for r in tbl.rows]
            out.append(_rows_to_md(rows))
    return "\n\n".join(out)
