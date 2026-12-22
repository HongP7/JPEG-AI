"""Build the formatted course report and defense deck from the checked-in Markdown."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as SlideColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches as SlideInches, Pt as SlidePt


BLUE = "1F4E79"


def set_table_borders(table) -> None:
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        item = OxmlElement(f"w:{edge}")
        item.set(qn("w:val"), "single")
        item.set(qn("w:sz"), "5")
        item.set(qn("w:color"), "808080")
        borders.append(item)
    table._tbl.tblPr.append(borders)


def md_table(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and not all(re.fullmatch(r"[:\- ]+", cell or " ") for cell in cells):
            rows.append(cells)
    return rows


def plain(text: str) -> str:
    text = text.replace(r"\mathrm{MS\text{-}SSIM}", "MS-SSIM")
    text = text.replace(r"\mathbb{R}", "R").replace(r"\in", "in")
    for variable in ("x", "y", "z"):
        text = text.replace(r"\hat{" + variable + "}", variable + "_hat")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"\*([^*]+)\*|`([^`]+)`", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"\\(?:mathrm|text)\{([^{}]*)\}", r"\1", text)
    return (text.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "")
            .replace(r"\]", "").replace(r"\times", "×").replace(r"\lambda", "λ")
            .replace(r"\cdot", "·").replace(r"\qquad", "    ")
            .replace("\\", "").replace("{", "").replace("}", ""))


def build_report(template: Path, source: Path, output: Path) -> None:
    doc = Document(template)
    cover = doc.paragraphs
    cover[13].text = "BÁO CÁO ĐỒ ÁN MÔN HỌC"
    cover[16].text = "KHẢO SÁT NGUYÊN LÝ JPEG AI THÔNG QUA LEARNED IMAGE COMPRESSION"
    cover[17].text = "Sử dụng Autoencoder và Hyperprior; PCA trên tập ảnh mặt ORL"
    cover[21].text = "Giảng viên hướng dẫn: Lý Quốc Ngọc"
    cover[23].text = "Thành viên thực hiện:"
    for index, size, bold in ((13, 14, True), (16, 16, True), (17, 12, False),
                              (21, 12, True), (23, 12, True)):
        p = doc.paragraphs[index]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in p.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(size)
            run.bold = bold
    members = doc.tables[0]
    members.rows[0].cells[0].text, members.rows[0].cells[1].text = "Họ và tên", "MSSV"
    members.rows[1].cells[0].text, members.rows[1].cells[1].text = "Lê Minh Nhật", "22127308"
    row = members.add_row()
    row.cells[0].text, row.cells[1].text = "Nguyễn Hồng Phúc", "22127333"
    members.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(members)

    body = doc._body._element
    elements = list(body)
    table_index = next(i for i, element in enumerate(elements) if element.tag == qn("w:tbl"))
    for element in elements[table_index + 1:]:
        if element.tag != qn("w:sectPr"):
            body.remove(element)
    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Cm(2.5)
    section.left_margin = section.right_margin = Cm(2.5)
    section.different_first_page_header_footer = True
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.line_spacing = 1.15
    for name, size in (("Heading 1", 15), ("Heading 2", 13), ("Heading 3", 11)):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(31, 78, 121)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    for tag, attr, value in (("w:fldChar", "w:fldCharType", "begin"),
                             ("w:instrText", "xml:space", " PAGE "),
                             ("w:fldChar", "w:fldCharType", "separate"),
                             ("w:t", None, "2"),
                             ("w:fldChar", "w:fldCharType", "end")):
        field = OxmlElement(tag)
        if attr:
            field.set(qn(attr), value)
        if tag == "w:instrText":
            field.text = value
        elif tag == "w:t":
            field.text = value
        run._r.append(field)

    doc.add_page_break()
    title = doc.add_paragraph("MỤC LỤC", style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    run = p.add_run()
    for tag, attr, value in (("w:fldChar", "w:fldCharType", "begin"),
                             ("w:instrText", "xml:space", ' TOC \\o "1-3" \\h \\z \\u '),
                             ("w:fldChar", "w:fldCharType", "separate")):
        field = OxmlElement(tag)
        if attr:
            field.set(qn(attr), value)
        if tag == "w:instrText":
            field.text = value
        run._r.append(field)
    fallback = OxmlElement("w:t")
    fallback.text = "Mở bằng Word và chọn Update Table để cập nhật mục lục."
    run._r.append(fallback)
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    doc.settings.element.append(update)
    doc.add_page_break()

    def add_table(lines: list[str]) -> None:
        rows = md_table(lines)
        if not rows:
            return
        table = doc.add_table(rows=1, cols=len(rows[0]))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(table)
        for i, value in enumerate(rows[0]):
            table.rows[0].cells[i].text = plain(value)
        header = OxmlElement("w:tblHeader")
        header.set(qn("w:val"), "true")
        table.rows[0]._tr.get_or_add_trPr().append(header)
        for values in rows[1:]:
            cells = table.add_row().cells
            for i, value in enumerate(values):
                if i < len(cells):
                    cells[i].text = plain(value)
        for r_index, table_row in enumerate(table.rows):
            for cell in table_row.cells:
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(1)
                    for run in paragraph.runs:
                        run.font.name = "Times New Roman"
                        run.font.size = Pt(7 if len(rows[0]) >= 5 else 8)
                        if r_index == 0:
                            run.bold = True
                            run.font.color.rgb = RGBColor(255, 255, 255)
                if r_index == 0:
                    shade = OxmlElement("w:shd")
                    shade.set(qn("w:fill"), BLUE)
                    cell._tc.get_or_add_tcPr().append(shade)

    lines = source.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if i > 2 and line.startswith("## "))
    lines = lines[start:]
    pending: list[str] = []
    tables: list[str] = []
    fenced = False
    skip_markdown_toc = False
    for line in lines + [""]:
        stripped = line.strip()
        if stripped == "## Mục lục":
            skip_markdown_toc = True
            continue
        if skip_markdown_toc:
            if stripped == "---":
                skip_markdown_toc = False
            continue
        if stripped.startswith("```"):
            if pending:
                doc.add_paragraph(plain(" ".join(pending))).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pending.clear()
            fenced = not fenced
            continue
        if fenced:
            p = doc.add_paragraph()
            run = p.add_run(line)
            run.font.name, run.font.size = "Consolas", Pt(8)
            continue
        if stripped.startswith("|"):
            tables.append(stripped)
            continue
        if tables:
            add_table(tables)
            tables.clear()
        image = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image:
            if pending:
                doc.add_paragraph(plain(" ".join(pending))).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pending.clear()
            image_path = (source.parent / image.group(2)).resolve()
            if image_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(image_path), width=Inches(5.7))
                caption = doc.add_paragraph(image.group(1))
                caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue
        if not stripped or stripped == "---":
            if pending:
                doc.add_paragraph(plain(" ".join(pending))).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pending.clear()
            continue
        if stripped.startswith("#"):
            if pending:
                doc.add_paragraph(plain(" ".join(pending))).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pending.clear()
            depth = min(len(stripped) - len(stripped.lstrip("#")), 3)
            heading = plain(stripped.lstrip("#").strip())
            p = doc.add_paragraph(heading, style=f"Heading {depth}")
            if depth == 1:
                p.paragraph_format.page_break_before = True
            continue
        if stripped.startswith("- "):
            if pending:
                doc.add_paragraph(plain(" ".join(pending))).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pending.clear()
            doc.add_paragraph("• " + plain(stripped[2:]), style="List Paragraph")
            continue
        numbered = re.match(r"^\d+\.\s+(.*)$", stripped)
        if numbered:
            if pending:
                doc.add_paragraph(plain(" ".join(pending))).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pending.clear()
            doc.add_paragraph(stripped.split(".", 1)[0] + ". " + plain(numbered.group(1)),
                              style="List Paragraph")
            continue
        pending.append(stripped)
    doc.core_properties.title = "Khảo sát nguyên lý JPEG AI thông qua Learned Image Compression"
    doc.core_properties.author = "Lê Minh Nhật; Nguyễn Hồng Phúc"
    doc.save(output)


def build_slides(source: Path, output: Path) -> None:
    lines = source.read_text(encoding="utf-8").splitlines()
    sections: list[tuple[str, list[str]]] = []
    title, content = None, []
    for line in lines:
        match = re.match(r"## Slide \d+ [—-]\s*(.*)", line)
        if match:
            if title is not None:
                sections.append((title, content))
            title, content = match.group(1), []
        elif title is not None:
            content.append(line)
    if title is not None:
        sections.append((title, content))

    prs = Presentation()
    prs.slide_width, prs.slide_height = SlideInches(13.333), SlideInches(7.5)
    blank = prs.slide_layouts[6]
    for index, (slide_title, body) in enumerate(sections):
        slide = prs.slides.add_slide(blank)
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = SlideColor(248, 250, 252)
        if index == 0:
            bg.fore_color.rgb = SlideColor(20, 42, 70)
        heading = slide.shapes.add_textbox(SlideInches(.65), SlideInches(.38),
                                           SlideInches(12), SlideInches(1.0))
        tf = heading.text_frame
        tf.text = plain(slide_title)
        p = tf.paragraphs[0]
        p.font.name, p.font.size, p.font.bold = "Aptos Display", SlidePt(30), True
        p.font.color.rgb = SlideColor(255, 255, 255) if index == 0 else SlideColor(31, 78, 121)
        if index == 0:
            subtitle = slide.shapes.add_textbox(SlideInches(.8), SlideInches(2.0),
                                                SlideInches(11.6), SlideInches(1.7))
            subtitle.text_frame.text = "Learned Image Compression · Autoencoder · Hyperprior · PCA"
            subtitle.text_frame.paragraphs[0].font.size = SlidePt(24)
            subtitle.text_frame.paragraphs[0].font.color.rgb = SlideColor(255, 255, 255)
            y = 4.25
        else:
            bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, SlideInches(.68), SlideInches(1.27),
                                         SlideInches(1.0), SlideInches(.06))
            bar.fill.solid()
            bar.fill.fore_color.rgb = SlideColor(0, 145, 180)
            bar.line.fill.background()
            y = 1.62

        table_rows: list[str] = []
        image_paths = []
        body_lines = []
        in_code = False
        for line in body:
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            image = re.search(r"`([^`]+\.png)`", line)
            if image:
                image_paths.append((source.parent / image.group(1)).resolve())
            if stripped.startswith("|"):
                table_rows.append(stripped)
            elif not stripped or stripped == "---" or stripped.startswith("**Hình"):
                continue
            elif stripped.startswith("- "):
                body_lines.append("• " + plain(stripped[2:]))
            elif re.match(r"^\d+\.\s+", stripped):
                body_lines.append(plain(stripped))
            else:
                body_lines.append(plain(stripped))
        if index == 0:
            body_lines = [
                "Lê Minh Nhật · 22127308    |    Nguyễn Hồng Phúc · 22127333",
                "Giảng viên hướng dẫn: Lý Quốc Ngọc",
                "Khảo sát và cài đặt nguyên mẫu học thuật; không tuyên bố JPEG AI conformance.",
            ]
        table_rows = md_table(table_rows)
        if table_rows and image_paths:
            body_top, body_height = 5.0, 1.55
            table_left, table_top, table_width = .8, 1.75, 5.95
        elif table_rows:
            body_top = y
            body_height = 1.55 if body_lines else 1.0
            table_left = .8
            table_top = 3.35 if body_lines else 2.0
            table_width = 11.7
        else:
            body_top, body_height = y, 2.4 if index == 0 else 4.75
        textbox = slide.shapes.add_textbox(SlideInches(.8), SlideInches(body_top),
                                           SlideInches(11.7), SlideInches(body_height))
        frame = textbox.text_frame
        frame.clear()
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = SlideInches(.08)
        frame.vertical_anchor = MSO_ANCHOR.TOP
        for text in body_lines:
            paragraph = frame.paragraphs[0] if not frame.paragraphs[0].text else frame.add_paragraph()
            paragraph.text = text
            paragraph.level = 0
            paragraph.font.name = "Aptos"
            paragraph.font.size = SlidePt(18 if len(body_lines) < 7 else 14)
            paragraph.font.color.rgb = SlideColor(255, 255, 255) if index == 0 else SlideColor(38, 50, 56)
            paragraph.space_after = SlidePt(12)
        if table_rows:
            row_heights = []
            for row in table_rows:
                row_lines = max(
                    1,
                    max(math.ceil(len(plain(value)) / max(12, table_width * 12 / len(row)))
                        for value in row),
                )
                row_heights.append(min(1.0, max(.38, .24 * row_lines)))
            table = slide.shapes.add_table(len(table_rows), len(table_rows[0]), SlideInches(table_left),
                                           SlideInches(table_top), SlideInches(table_width),
                                           SlideInches(sum(row_heights))).table
            for ri, row in enumerate(table_rows):
                table.rows[ri].height = SlideInches(row_heights[ri])
                for ci, value in enumerate(row[:len(table_rows[0])]):
                    cell = table.cell(ri, ci)
                    cell.text = plain(value)
                    cell.margin_left = cell.margin_right = SlideInches(.06)
                    cell.margin_top = cell.margin_bottom = SlideInches(.03)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = SlideColor(31, 78, 121) if ri == 0 else SlideColor(235, 241, 247)
                    for para in cell.text_frame.paragraphs:
                        para.font.size = SlidePt(12)
                        para.font.bold = ri == 0
                        para.font.color.rgb = SlideColor(255, 255, 255) if ri == 0 else SlideColor(35, 45, 55)
        for image_path in image_paths:
            if image_path.exists():
                slide.shapes.add_picture(str(image_path), SlideInches(7.05), SlideInches(1.65),
                                         width=SlideInches(5.1))
        footer = slide.shapes.add_textbox(SlideInches(.75), SlideInches(7.12),
                                          SlideInches(11.8), SlideInches(.22))
        footer.text_frame.text = f"JPEG AI · Đồ án môn học                                                {index + 1:02d} / {len(sections):02d}"
        footer.text_frame.paragraphs[0].font.size = SlidePt(9)
        footer.text_frame.paragraphs[0].font.color.rgb = SlideColor(110, 125, 140)
    prs.save(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("BAO_CAO.md"))
    parser.add_argument("--slides", type=Path, default=Path("SLIDES.md"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_report(args.template, args.report, args.out_dir / "BAO_CAO_DO_AN.docx")
    build_slides(args.slides, args.out_dir / "SLIDES_BAO_VE.pptx")
    print(f"Created {args.out_dir / 'BAO_CAO_DO_AN.docx'}")
    print(f"Created {args.out_dir / 'SLIDES_BAO_VE.pptx'}")


if __name__ == "__main__":
    main()
