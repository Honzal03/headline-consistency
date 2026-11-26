"""Step 5: build the three PDFs for the prefinal package from the markdown sources.

    python scripts/05_build_submission.py

Reads   submission/report.md, submission/failure-journal.md, submission/contributions.md
Writes  submission/report.pdf, submission/failure-journal.pdf, submission/contributions.pdf
        (the PDFs are git-ignored; upload them to the team folder, not to the repository)

Supported markdown: # ## ### headings, paragraphs, **bold**, *italic*, `code`, bullet and numbered
lists, | tables |, images ![caption](path) (path relative to the .md file), <!-- comments --> are skipped.
Needs: pip install reportlab. Prints the page count of every PDF and the placeholders still left
in square brackets, e.g. [link], so that nothing unfinished is handed in.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
except ImportError:
    raise SystemExit("Install reportlab first: pip install reportlab")

LIMITS = {"report": (3, 5), "failure-journal": (1, 2), "contributions": (1, 1)}
FONT_CANDIDATES = [  # regular, bold, italic, bold-italic
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf", "C:/Windows/Fonts/arialbi.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf", "/Library/Fonts/Arial Italic.ttf", "/Library/Fonts/Arial Bold Italic.ttf"),
]


def register_fonts() -> str:
    for files in FONT_CANDIDATES:
        if all(Path(f).exists() for f in files):
            for name, path in zip(("Body", "Body-Bold", "Body-Italic", "Body-BoldItalic"), files):
                pdfmetrics.registerFont(TTFont(name, path))
            pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic")
            return "Body"
    print("WARNING: no Unicode font found, using Helvetica (accents and some symbols may be missing).")
    return "Helvetica"


def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?![*\w])", r"<i>\1</i>", text)
    return text


def build(md_path: Path, pdf_path: Path, font: str) -> int:
    text = re.sub(r"<!--.*?-->", "", md_path.read_text(encoding="utf-8"), flags=re.S)
    base = ParagraphStyle("base", fontName=font, fontSize=10, leading=13.4, spaceAfter=4)
    styles = {
        1: ParagraphStyle("h1", parent=base, fontName=font + "-Bold", fontSize=15, leading=18, spaceAfter=6),
        2: ParagraphStyle("h2", parent=base, fontName=font + "-Bold", fontSize=11.5, leading=14, spaceBefore=7, spaceAfter=3),
        3: ParagraphStyle("h3", parent=base, fontName=font + "-Bold", fontSize=10, leading=12.5, spaceBefore=4, spaceAfter=2),
    }
    cell = ParagraphStyle("cell", parent=base, fontSize=8.8, leading=11, spaceAfter=0)
    story, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip() or re.fullmatch(r"-{3,}", line.strip()):
            i += 1
        elif line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 3)
            story.append(Paragraph(inline(line.lstrip("#").strip()), styles[level]))
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            width = A4[0] - 3.6 * cm
            weights = [max(len(r[j]) if j < len(r) else 0 for r in rows) + 6 for j in range(len(rows[0]))]
            col_w = [width * w / sum(weights) for w in weights]
            data = [[Paragraph(inline(c), cell) for c in r] for r in rows]
            table = Table(data, colWidths=col_w, repeatRows=1)
            table.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]))
            story += [table, Spacer(1, 6)]
        elif re.match(r"(\s*[-*]\s+|\s*\d+\.\s+)", line):
            ordered = bool(re.match(r"\s*\d+\.", line))
            items = []
            while i < len(lines) and re.match(r"(\s*[-*]\s+|\s*\d+\.\s+)", lines[i]):
                items.append(ListItem(Paragraph(inline(re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i])), base)))
                i += 1
            story.append(ListFlowable(items, bulletType="1" if ordered else "bullet", bulletFontName=font, bulletFontSize=8, leftIndent=12))
        elif (m := re.match(r"!\[(.*?)\]\((.*?)\)", line.strip())):
            img_path = (md_path.parent / m.group(2)).resolve()
            if img_path.exists():
                from reportlab.lib.utils import ImageReader
                w, h = ImageReader(str(img_path)).getSize()
                width = min(12 * cm, A4[0] - 3.6 * cm)
                story += [Image(str(img_path), width=width, height=width * h / w),
                          Paragraph(inline(m.group(1)), ParagraphStyle("cap", parent=base, fontSize=8, alignment=1))]
            else:
                print(f"  (image not found, skipped: {img_path})")
            i += 1
        else:
            para = [line.strip()]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||!\[|\s*[-*]\s+|\s*\d+\.\s+)", lines[i]):
                para.append(lines[i].strip())
                i += 1
            story.append(Paragraph(inline(" ".join(para)), base))

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title=md_path.stem)
    doc.build(story)
    return doc.page

def main() -> None:
    font = register_fonts()
    folder = ROOT / "submission"
    for name, (lo, hi) in LIMITS.items():
        md = folder / f"{name}.md"
        if not md.exists():
            print(f"{md.name}: missing, skipped")
            continue
        pages = build(md, folder / f"{name}.pdf", font)
        flag = "" if lo <= pages <= hi or name == "contributions" else f"  <-- the assignment wants {lo}-{hi} pages"
        print(f"{name}.pdf: {pages} page(s){flag}")
        todo = re.findall(r"\[[A-Za-z][^\]\n]*\](?!\()", re.sub(r"<!--.*?-->", "", md.read_text(encoding='utf-8'), flags=re.S))
        if todo:
            print(f"  {len(todo)} placeholders still in {md.name}, e.g. {todo[:3]}")
    print("\nCheck the PDFs by eye, then upload them to the team folder.")


if __name__ == "__main__":
    main()