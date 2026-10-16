"""Export the research planning report to a readable, linked Word document."""

from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "research_routes_report_20261009.md"
OUTPUT = ROOT / "research_routes_report_20261009.docx"


def set_font(run, size=None, bold=None, color=None):
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def add_hyperlink(paragraph, label, target, bold=False):
    if not target.startswith("https://"):
        run = paragraph.add_run(label)
        set_font(run, bold=bold)
        return
    rel_id = paragraph.part.relate_to(target, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rel_id)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "225A84")
    props.append(color)
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Times New Roman")
    fonts.set(qn("w:hAnsi"), "Times New Roman")
    fonts.set(qn("w:eastAsia"), "宋体")
    props.append(fonts)
    if bold:
        props.append(OxmlElement("w:b"))
    run.append(props)
    text = OxmlElement("w:t")
    text.text = label
    run.append(text)
    link.append(run)
    paragraph._p.append(link)


def inline(paragraph, text):
    pattern = r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))"
    for part in re.split(pattern, text):
        if not part:
            continue
        if part.startswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_font(run, bold=True)
        elif part.startswith("`"):
            run = paragraph.add_run(part[1:-1])
            set_font(run, color="225A84")
        elif part.startswith("["):
            match = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part)
            if match:
                add_hyperlink(paragraph, *match.groups())
            else:
                set_font(paragraph.add_run(part))
        else:
            set_font(paragraph.add_run(part))


def mark_table_header(row):
    props = row._tr.get_or_add_trPr()
    props.append(OxmlElement("w:tblHeader"))
    for cell in row.cells:
        shade = OxmlElement("w:shd")
        shade.set(qn("w:fill"), "EAF0F5")
        cell._tc.get_or_add_tcPr().append(shade)


def render_table(doc, lines):
    rows = [[x.strip() for x in line.strip().strip("|").split("|")] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r":?-+:?", x) for x in row)]
    assert rows and len({len(row) for row in rows}) == 1, "Malformed table"
    table = doc.add_table(rows=0, cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    count = len(rows[0])
    if count == 2:
        fractions = [0.30, 0.70]
    elif count == 3:
        fractions = [0.22, 0.40, 0.38]
    elif count == 4 and rows[0][1].startswith("2015"):
        fractions = [0.38, 0.15, 0.14, 0.33]
    elif count == 4:
        fractions = [0.18, 0.32, 0.25, 0.25]
    else:
        fractions = [1 / count] * count
    for column, fraction in zip(table.columns, fractions):
        column.width = Cm(17 * fraction)
    for row_index, values in enumerate(rows):
        row = table.add_row()
        props = row._tr.get_or_add_trPr()
        props.append(OxmlElement("w:cantSplit"))
        for column_index, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Cm(17 * fractions[column_index])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(3)
            paragraph.paragraph_format.space_before = Pt(3)
            paragraph.paragraph_format.line_spacing = 1.1
            inline(paragraph, value)
            for run in paragraph.runs:
                set_font(run, size=9, bold=(row_index == 0))
        if row_index == 0:
            mark_table_header(row)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def main():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(2)
    section.right_margin = Cm(2)
    section.header_distance = Cm(0.8)
    section.footer_distance = Cm(0.8)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.2
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.widow_control = True
    for name, size in [("Title", 20), ("Heading 1", 15), ("Heading 2", 12)]:
        style = doc.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("203B53")
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(7)
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_font(header.add_run("铁路振动监测｜研究路线拓展报告"), size=8, color="667788")
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(footer.add_run("2026-10-09  ·  "), size=8, color="667788")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = "铁路振动监测的两条研究路线：多模块建模与小样本分析"
    doc.core_properties.subject = "DR-Train 研究拓展与实验规划"
    doc.core_properties.author = ""
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            render_table(doc, table_lines)
            continue
        heading = re.match(r"^(#{1,3}) (.+)$", line)
        if heading:
            level, title = len(heading.group(1)), heading.group(2)
            paragraph = doc.add_paragraph(style={1: "Title", 2: "Heading 1", 3: "Heading 2"}[level])
            paragraph.add_run(title)
        else:
            bullet = re.match(r"^- (.+)$", line)
            numbered = re.match(r"^\d+\. (.+)$", line)
            if bullet:
                paragraph = doc.add_paragraph(style="List Bullet")
                inline(paragraph, bullet.group(1))
            elif numbered:
                # Preserve each explicit number; Word may otherwise join separate lists.
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(0.5)
                paragraph.paragraph_format.first_line_indent = Cm(-0.5)
                inline(paragraph, line)
            else:
                paragraph = doc.add_paragraph()
                inline(paragraph, line)
        i += 1
    doc.save(OUTPUT)
    reopened = Document(OUTPUT)
    print(f"Saved {OUTPUT}")
    print(f"Paragraphs={len(reopened.paragraphs)}, tables={len(reopened.tables)}")
    print(f"External links={sum(rel.reltype == RT.HYPERLINK for rel in reopened.part.rels.values())}")


if __name__ == "__main__":
    main()
