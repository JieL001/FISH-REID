from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
MD_PATH = next((ROOT / "docs").glob("*.md"))
DOCX_PATH = ROOT / "docs" / "项目介绍文档.docx"


def set_font(run, ascii_font: str = "Times New Roman", east_asia_font: str = "宋体", size: float | None = None) -> None:
    run.font.name = ascii_font
    if size is not None:
        run.font.size = Pt(size)
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), ascii_font)
    r_fonts.set(qn("w:hAnsi"), ascii_font)
    r_fonts.set(qn("w:eastAsia"), east_asia_font)


def set_style_font(document: Document, style_name: str, ascii_font: str, east_asia_font: str, size: float, bold: bool = False) -> None:
    style = document.styles[style_name]
    style.font.name = ascii_font
    style.font.size = Pt(size)
    style.font.bold = bold
    r_pr = style._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), ascii_font)
    r_fonts.set(qn("w:hAnsi"), ascii_font)
    r_fonts.set(qn("w:eastAsia"), east_asia_font)


def shade_paragraph(paragraph, fill: str = "F3F6FA") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("第 ")
    set_font(run, size=9)

    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)

    run = paragraph.add_run(" 页")
    set_font(run, size=9)


def add_toc(document: Document) -> None:
    heading = document.add_paragraph()
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = heading.add_run("目录")
    set_font(run, east_asia_font="黑体", size=14)
    run.bold = True

    paragraph = document.add_paragraph()
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = r'TOC \o "1-3" \h \z \u'
    fld_separate = OxmlElement("w:fldChar")
    fld_separate.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_separate)
    run._r.append(fld_end)
    note = document.add_paragraph("提示：在 Word 中右键目录并选择“更新域”即可刷新页码。")
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in note.runs:
        set_font(r, east_asia_font="宋体", size=9)
        r.font.color.rgb = RGBColor(100, 116, 139)


def add_cover(document: Document, title: str) -> None:
    for _ in range(5):
        document.add_paragraph()
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(title)
    set_font(run, east_asia_font="黑体", size=20)
    run.bold = True

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("工程项目说明书")
    set_font(run, east_asia_font="黑体", size=15)
    run.bold = True

    for _ in range(8):
        document.add_paragraph()

    meta_lines = [
        "项目类型：检测测量 + 个体重识别 + 新个体入库 + 持续学习",
        "适用场景：智慧渔业、精准养殖、鱼群长期监测",
        f"生成日期：{date.today().isoformat()}",
    ]
    for line in meta_lines:
        p = document.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(line)
        set_font(run, east_asia_font="宋体", size=11)
    document.add_page_break()


def add_code_block(document: Document, lines: list[str]) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.35)
    paragraph.paragraph_format.right_indent = Cm(0.35)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(6)
    shade_paragraph(paragraph)
    run = paragraph.add_run("\n".join(lines))
    set_font(run, ascii_font="Consolas", east_asia_font="Consolas", size=8.5)


def add_body_paragraph(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Cm(0.74)
    paragraph.paragraph_format.line_spacing = 1.25
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    set_font(run, size=10.5)


def format_document(document: Document) -> None:
    section = document.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.5)

    set_style_font(document, "Normal", "Times New Roman", "宋体", 10.5)
    set_style_font(document, "Title", "Times New Roman", "黑体", 20, bold=True)
    set_style_font(document, "Heading 1", "Times New Roman", "黑体", 14, bold=True)
    set_style_font(document, "Heading 2", "Times New Roman", "黑体", 12.5, bold=True)
    set_style_font(document, "Heading 3", "Times New Roman", "黑体", 11.5, bold=True)
    set_style_font(document, "List Bullet", "Times New Roman", "宋体", 10.5)
    set_style_font(document, "List Number", "Times New Roman", "宋体", 10.5)

    header = section.header.paragraphs[0]
    header.text = "工业鱼类检测测量与个体重识别联合系统"
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in header.runs:
        set_font(run, east_asia_font="宋体", size=9)
        run.font.color.rgb = RGBColor(100, 116, 139)

    footer = section.footer.paragraphs[0]
    add_page_number(footer)


def main() -> None:
    text = MD_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    title = next((line[2:].strip() for line in lines if line.startswith("# ")), "项目说明书")

    document = Document()
    format_document(document)
    add_cover(document, title)
    add_toc(document)
    document.add_page_break()

    in_code = False
    code_lines: list[str] = []
    for raw_line in lines:
        line = raw_line.rstrip()
        if line.startswith("```"):
            if in_code:
                add_code_block(document, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue
        if not line:
            continue
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            p = document.add_heading(line[3:].strip(), level=1)
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(6)
        elif line.startswith("### "):
            p = document.add_heading(line[4:].strip(), level=2)
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
        elif re.match(r"^\d+\. ", line):
            p = document.add_paragraph(line.split(". ", 1)[1].strip(), style="List Number")
            p.paragraph_format.line_spacing = 1.2
        elif line.startswith("- "):
            p = document.add_paragraph(line[2:].strip(), style="List Bullet")
            p.paragraph_format.line_spacing = 1.2
        else:
            add_body_paragraph(document, line)

    if code_lines:
        add_code_block(document, code_lines)

    document.save(DOCX_PATH)
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
