# -*- coding: UTF-8 -*-
"""Convert the course report Markdown subset to a styled Word document."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def set_run_font(run, east="宋体", ascii_font="Times New Roman", size=None, bold=None, color=None):
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def set_style_font(style, east, ascii_font, size, bold=False):
    style.font.name = ascii_font
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east)


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_inline(paragraph, text, size=12, bold_all=False):
    # Handle **bold**, `code`, and ordinary text.
    parts = re.split(r"(\*\*.+?\*\*|`.+?`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, size=size, bold=True)
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, east="Consolas", ascii_font="Consolas", size=size - 0.5)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, size=size, bold=bold_all)


def parse_table(lines, start):
    rows = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|"):
        line = lines[i].strip().strip("|")
        cells = [c.strip() for c in line.split("|")]
        if not all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in cells):
            rows.append(cells)
        i += 1
    return rows, i


def add_table(doc, rows):
    if not rows:
        return
    ncol = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    if ncol == 8 and rows[0][2] == "最佳轮次":
        widths = [0.96, 1.00, 0.68, 0.72, 0.68, 0.76, 0.66, 0.83]
    elif ncol == 8:
        widths = [1.20, 0.66, 0.66, 0.55, 0.78, 0.85, 0.78, 0.85]
    elif ncol == 7:
        widths = [1.42, 0.66, 0.66, 1.02, 0.93, 0.93, 0.73]
    else:
        widths = [6.35 / ncol] * ncol
    for ci, w in enumerate(widths):
        table.columns[ci].width = Inches(w)
    for ri, row in enumerate(rows):
        for ci in range(ncol):
            text = row[ci] if ci < len(row) else ""
            cell = table.cell(ri, ci)
            cell.width = Inches(widths[ci])
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            add_inline(p, text.replace("<br>", "\n"), size=9, bold_all=(ri == 0))
            if ri == 0:
                shade(cell, "E7ECF5")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    md = src.read_text(encoding="utf-8").replace("\r\n", "\n")
    lines = md.split("\n")

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.9)
    section.bottom_margin = Inches(0.9)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    set_style_font(normal, "宋体", "Times New Roman", 11.5)
    normal.paragraph_format.line_spacing = 1.42
    normal.paragraph_format.space_after = Pt(4)
    for name, size in [("Heading 1", 16), ("Heading 2", 13.5), ("Heading 3", 12)]:
        st = doc.styles[name]
        set_style_font(st, "黑体", "Times New Roman", size, bold=True)
        st.paragraph_format.space_before = Pt(10)
        st.paragraph_format.space_after = Pt(5)
        st.paragraph_format.line_spacing = 1.15

    i = 0
    first_heading = True
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if not line:
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                p = doc.add_paragraph()
                p.paragraph_format.first_line_indent = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                r = p.add_run(lines[i])
                set_run_font(r, east="Consolas", ascii_font="Consolas", size=9)
                i += 1
            i += 1
            continue
        if line.startswith("|"):
            rows, i = parse_table(lines, i)
            add_table(doc, rows)
            continue
        m = re.fullmatch(r"!\[(.*?)\]\((.+?)\)", line)
        if m:
            caption, rel = m.group(1), m.group(2)
            img = (src.parent / rel).resolve()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run()
            run.add_picture(str(img), width=Inches(6.35))
            cp = doc.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.first_line_indent = Pt(0)
            cp.paragraph_format.space_after = Pt(8)
            add_inline(cp, caption, size=9.5, bold_all=False)
            i += 1
            continue
        if line.startswith("# "):
            p = doc.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.text = ""
            r = p.add_run(line[2:])
            set_run_font(r, east="黑体", ascii_font="Times New Roman", size=20, bold=True, color=(0, 0, 0))
            i += 1
            continue
        if line.startswith("## "):
            p = doc.add_paragraph(style="Heading 1")
            r = p.add_run(line[3:])
            set_run_font(r, east="黑体", size=15, bold=True)
            i += 1
            continue
        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            r = p.add_run(line[4:])
            set_run_font(r, east="黑体", size=12.5, bold=True)
            i += 1
            continue
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.first_line_indent = Pt(0)
            add_inline(p, line[2:], size=11.5)
            i += 1
            continue
        if line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(18)
            p.paragraph_format.first_line_indent = Pt(0)
            add_inline(p, line[2:], size=10.5)
            for r in p.runs:
                r.italic = True
            i += 1
            continue
        if line.startswith("<!--") or line.startswith("---"):
            i += 1
            continue
        # Regular body paragraph: join consecutive non-empty non-special lines.
        buf = [line]
        j = i + 1
        while j < len(lines) and lines[j].strip() and not re.match(r"^(#|\!\[|\||- |```|> |<!--|---)", lines[j].strip()):
            buf.append(lines[j].strip())
            j += 1
        text = " ".join(buf)
        p = doc.add_paragraph()
        # Center metadata lines starting with a full-width marker.
        if text.startswith("【"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            add_inline(p, text, size=10.5)
        else:
            p.paragraph_format.first_line_indent = Pt(23)
            add_inline(p, text, size=11.5)
        i = j

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", md))
    print(f"Wrote {out}; Markdown CJK characters={cjk}")


if __name__ == "__main__":
    main()
