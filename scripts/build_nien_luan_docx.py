#!/usr/bin/env python3
"""Build Nien Luan report (.docx) strictly following DThU Faculty of Engineering & Technology rules."""

from __future__ import annotations

import argparse
import copy
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docx
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Emu, Pt, RGBColor
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
FONT_NAME = "Times New Roman"


def _fmt_vn_float(val: Any, decimals: int = 2) -> str:
    try:
        d = Decimal(str(float(val)))
        q = Decimal("1") if decimals <= 0 else Decimal("1." + "0" * decimals)
        rounded = d.quantize(q, rounding=ROUND_HALF_UP)
        num = float(rounded)
    except Exception:
        return str(val)
    s = f"{num:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def _fmt_vn_int(val: Any) -> str:
    try:
        num = int(float(val))
    except (TypeError, ValueError):
        return str(val)
    return f"{num:,}".replace(",", ".")


def _clean_academic_text(text: str) -> str:
    """Normalize ASCII operators, superscripts, and stray UI emojis for clean Word typography."""
    s = str(text)
    s = s.replace("10^-6", "10⁻⁶")
    s = s.replace(">=", "≥").replace("<=", "≤").replace("!=", "≠").replace("->", "→")
    for em in ("📄 ", "📊 ", "🧭 ", "📄", "📊", "🧭"):
        s = s.replace(em, "")
    return s


def _add_formatted_runs(para, text: str, size_pt: float = 13.0, bold: bool = False, italic: bool = False) -> None:
    """Render inline backticked identifiers as clean italic Times New Roman without raw backticks."""
    cleaned = _clean_academic_text(text)
    parts = re.split(r"`([^`]+)`", cleaned)
    for idx_p, part in enumerate(parts):
        if not part:
            continue
        is_code = (idx_p % 2 == 1)
        r = para.add_run(part)
        _set_run_font(r, size_pt=size_pt, bold=bold, italic=(italic or is_code))


def _set_run_font(
    run,
    size_pt: float = 13.0,
    bold: bool = False,
    italic: bool = False,
    color: Optional[Tuple[int, int, int]] = None,
) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), FONT_NAME)


def _set_para_spacing(para, line_spacing: float = 1.3, after_pt: float = 6.0, before_pt: float = 0.0) -> None:
    pf = para.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_after = Pt(after_pt)
    pf.space_before = Pt(before_pt)


def _set_section_a4(sec, left_cm: float = 3.0, right_cm: float = 2.0, top_cm: float = 2.0, bottom_cm: float = 2.0) -> None:
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(left_cm)
    sec.right_margin = Cm(right_cm)
    sec.top_margin = Cm(top_cm)
    sec.bottom_margin = Cm(bottom_cm)


def _set_page_border(sec, enabled: bool) -> None:
    sectPr = sec._sectPr
    old = sectPr.find(qn("w:pgBorders"))
    if old is not None:
        sectPr.remove(old)
    if not enabled:
        return
    border_xml = f"""
    <w:pgBorders {nsdecls("w")} w:offsetFrom="page">
      <w:top w:val="double" w:sz="12" w:space="24" w:color="000000"/>
      <w:left w:val="double" w:sz="12" w:space="24" w:color="000000"/>
      <w:bottom w:val="double" w:sz="12" w:space="24" w:color="000000"/>
      <w:right w:val="double" w:sz="12" w:space="24" w:color="000000"/>
    </w:pgBorders>
    """
    sectPr.append(parse_xml(border_xml))


def _clear_footer(sec) -> None:
    sec.footer.is_linked_to_previous = False
    sec.header.is_linked_to_previous = False
    for p in list(sec.footer.paragraphs):
        p.text = ""
    for p in list(sec.header.paragraphs):
        p.text = ""
    old_pg = sec._sectPr.find(qn("w:pgNumType"))
    if old_pg is not None:
        sec._sectPr.remove(old_pg)


def _set_centered_page_number_footer(sec, start_at: int = 1) -> None:
    sec.footer.is_linked_to_previous = False
    sec.header.is_linked_to_previous = False
    for p in list(sec.header.paragraphs):
        p.text = ""
    old_pg = sec._sectPr.find(qn("w:pgNumType"))
    if old_pg is not None:
        sec._sectPr.remove(old_pg)
    pg_num_type = OxmlElement("w:pgNumType")
    pg_num_type.set(qn("w:start"), str(start_at))
    sec._sectPr.append(pg_num_type)

    fp = sec.footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = parse_xml(
        f'<w:fldSimple {nsdecls("w")} w:instr="PAGE">'
        f'<w:r><w:rPr><w:rFonts w:ascii="{FONT_NAME}" w:hAnsi="{FONT_NAME}" w:cs="{FONT_NAME}"/>'
        f'<w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr><w:t>1</w:t></w:r>'
        f'</w:fldSimple>'
    )
    fp._p.append(fld)


def _enable_update_fields(doc: Document) -> None:
    settings_el = doc.settings.element
    if settings_el.find(qn("w:updateFields")) is None:
        settings_el.append(parse_xml(f'<w:updateFields {nsdecls("w")} w:val="true"/>'))


def _attach_bookmark(para, bm_name: str, bm_id: int) -> None:
    p_el = para._p
    b_start = OxmlElement("w:bookmarkStart")
    b_start.set(qn("w:id"), str(bm_id))
    b_start.set(qn("w:name"), bm_name)
    b_end = OxmlElement("w:bookmarkEnd")
    b_end.set(qn("w:id"), str(bm_id))
    p_el.insert(0, b_start)
    p_el.append(b_end)


def _add_anchored_cover_frame(
    para,
    frame_path: Path,
    cx_emu: int,
    cy_emu: int,
    pos_h_emu: int,
    pos_v_emu: int,
    doc_pr_id: int,
) -> None:
    """Embed official DThU cover frame PNG anchored behind text at exact A4 page coordinates."""
    if not frame_path.is_file():
        raise FileNotFoundError(f"Missing official DThU cover frame: {frame_path}")
    run = para.add_run()
    inline_shape = run.add_picture(str(frame_path), width=Emu(cx_emu), height=Emu(cy_emu))
    inline = inline_shape._inline
    drawing = inline.getparent()

    wp_ns = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
    anchor = OxmlElement("wp:anchor")
    for k, v in (
        ("distT", "0"),
        ("distB", "0"),
        ("distL", "114300"),
        ("distR", "114300"),
        ("simplePos", "0"),
        ("relativeHeight", str(251658240 + doc_pr_id)),
        ("behindDoc", "1"),
        ("locked", "0"),
        ("layoutInCell", "1"),
        ("allowOverlap", "1"),
    ):
        anchor.set(k, v)

    simple_pos = OxmlElement("wp:simplePos")
    simple_pos.set("x", "0")
    simple_pos.set("y", "0")
    anchor.append(simple_pos)

    pos_h = OxmlElement("wp:positionH")
    pos_h.set("relativeFrom", "page")
    off_h = OxmlElement("wp:posOffset")
    off_h.text = str(pos_h_emu)
    pos_h.append(off_h)
    anchor.append(pos_h)

    pos_v = OxmlElement("wp:positionV")
    pos_v.set("relativeFrom", "page")
    off_v = OxmlElement("wp:posOffset")
    off_v.text = str(pos_v_emu)
    pos_v.append(off_v)
    anchor.append(pos_v)

    extent = OxmlElement("wp:extent")
    extent.set("cx", str(cx_emu))
    extent.set("cy", str(cy_emu))
    anchor.append(extent)

    eff = OxmlElement("wp:effectExtent")
    for side in ("l", "t", "r", "b"):
        eff.set(side, "0")
    anchor.append(eff)

    anchor.append(OxmlElement("wp:wrapNone"))

    for tag in ("docPr", "cNvGraphicFramePr"):
        el = inline.find(f"{{{wp_ns}}}{tag}")
        if el is not None:
            cloned = copy.deepcopy(el)
            if tag == "docPr":
                cloned.set("id", str(doc_pr_id))
                cloned.set("name", frame_path.stem)
            anchor.append(cloned)

    graphic = inline.find("{http://schemas.openxmlformats.org/drawingml/2006/main}graphic")
    if graphic is not None:
        anchor.append(copy.deepcopy(graphic))

    drawing.replace(inline, anchor)


def _set_cell_borders_and_bg(cell, fill_hex: Optional[str] = None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="475569"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="475569"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="475569"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="475569"/>'
        "</w:tcBorders>"
    )
    tcPr.append(borders)
    margins = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        '<w:top w:w="80" w:type="dxa"/>'
        '<w:bottom w:w="80" w:type="dxa"/>'
        '<w:left w:w="110" w:type="dxa"/>'
        '<w:right w:w="110" w:type="dxa"/>'
        "</w:tcMar>"
    )
    tcPr.append(margins)
    if fill_hex:
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
        tcPr.append(shd)


def _add_toc_line(
    doc: Document,
    label: str,
    page_str: str,
    indent_cm: float = 0.0,
    bold: bool = False,
    bookmark_name: Optional[str] = None,
) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_para_spacing(p, line_spacing=1.3, after_pt=4.0)
    if indent_cm:
        p.paragraph_format.left_indent = Cm(indent_cm)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    r1 = p.add_run(label)
    _set_run_font(r1, size_pt=13.0, bold=bold)
    rt = p.add_run("\t")
    _set_run_font(rt, size_pt=13.0, bold=bold)
    if bookmark_name:
        b_tag = "<w:b/>" if bold else ""
        fld = parse_xml(
            f'<w:fldSimple {nsdecls("w")} w:instr="PAGEREF {bookmark_name} \\h">'
            f'<w:r><w:rPr><w:rFonts w:ascii="{FONT_NAME}" w:hAnsi="{FONT_NAME}" w:cs="{FONT_NAME}"/>'
            f'{b_tag}<w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr><w:t>{page_str}</w:t></w:r>'
            f"</w:fldSimple>"
        )
        p._p.append(fld)
    else:
        rp = p.add_run(page_str)
        _set_run_font(rp, size_pt=13.0, bold=bold)


class PageTracker:
    """Lightweight A4 layout height tracker to pre-populate accurate fallback TOC/Figure/Table pages."""

    PAGE_H_PT = 25.7 * 28.3465  # 29.7cm - 2cm top - 2cm bottom = 728.5 pt

    def __init__(self) -> None:
        self.active = False
        self.is_end_matter = False
        self.page_no = 1
        self.y_pt = 0.0
        self.pages: Dict[str, str] = {}

    def start_content(self) -> None:
        self.active = True
        self.is_end_matter = False
        self.page_no = 1
        self.y_pt = 0.0

    def start_end_matter(self) -> None:
        self.is_end_matter = True
        self.y_pt = 0.0

    def new_page(self) -> None:
        if not self.active or self.is_end_matter:
            self.y_pt = 0.0
            return
        self.page_no += 1
        self.y_pt = 0.0

    def _consume(self, block_pt: float, keep_with_next: bool = False) -> None:
        if not self.active or self.is_end_matter:
            return
        threshold = self.PAGE_H_PT - (42.0 if keep_with_next else 0.0)
        if self.y_pt > 0.0 and self.y_pt + block_pt > threshold:
            self.page_no += 1
            self.y_pt = 0.0
        self.y_pt += block_pt

    def current_label(self) -> str:
        return "Phụ lục" if self.is_end_matter else str(self.page_no)

    def add_p_height(self, text: str, size_pt: float = 13.0, after_pt: float = 6.0, before_pt: float = 0.0, chars_per_line: int = 72, keep_with_next: bool = False) -> None:
        n_lines = max(1, math.ceil(len(text) / max(chars_per_line, 20))) if text else 1
        h = before_pt + n_lines * (size_pt * 1.3 * 1.05) + after_pt
        self._consume(h, keep_with_next=keep_with_next)

    def add_table_height(self, rows: List[List[Any]], widths: List[float], cap_key: Optional[str] = None) -> None:
        est_row_pts = []
        for r in rows:
            max_lines = 1
            for val, wcm in zip(r, widths):
                cpl = max(10, int(wcm * 4.1))
                max_lines = max(max_lines, math.ceil(len(str(val)) / cpl))
            est_row_pts.append(max_lines * 16.0 + 10.0)
        tot_h = 30.0 + sum(est_row_pts) + 12.0
        hdr_pt = est_row_pts[0] if est_row_pts else 26.0
        if self.active and not self.is_end_matter:
            if self.y_pt > 0.0 and self.y_pt + min(tot_h, 240.0) > self.PAGE_H_PT:
                self.page_no += 1
                self.y_pt = 0.0
            if cap_key:
                self.pages[cap_key] = self.current_label()
            if self.y_pt > 0.0 and self.y_pt + tot_h > self.PAGE_H_PT and tot_h > 420.0:
                rem = (self.y_pt + tot_h) - self.PAGE_H_PT + hdr_pt
                self.page_no += 1
                self.y_pt = min(self.PAGE_H_PT, rem)
            else:
                self._consume(tot_h)
        elif cap_key:
            self.pages[cap_key] = self.current_label()

    def add_figure_height(self, img_path: Path, width_cm: float, cap_text: str, fig_key: Optional[str] = None) -> None:
        with Image.open(img_path) as im:
            iw, ih = im.size
        h_cm = width_cm * (ih / max(iw, 1))
        h_pt = h_cm * 28.3465 + 40.0
        if self.active and not self.is_end_matter and self.y_pt > 0.0 and self.y_pt + h_pt > self.PAGE_H_PT:
            self.page_no += 1
            self.y_pt = 0.0
        if fig_key:
            self.pages[fig_key] = self.current_label()
        self._consume(h_pt)


def _add_p(
    doc: Document,
    text: str = "",
    size_pt: float = 13.0,
    bold: bool = False,
    italic: bool = False,
    align: int = WD_ALIGN_PARAGRAPH.JUSTIFY,
    after_pt: float = 6.0,
    before_pt: float = 0.0,
    indent_cm: float = 0.0,
    keep_with_next: bool = False,
    tracker: Optional[PageTracker] = None,
):
    if tracker is not None:
        tracker.add_p_height(text, size_pt=size_pt, after_pt=after_pt, before_pt=before_pt, keep_with_next=keep_with_next)
    p = doc.add_paragraph()
    p.alignment = align
    _set_para_spacing(p, line_spacing=1.3, after_pt=after_pt, before_pt=before_pt)
    if indent_cm:
        p.paragraph_format.first_line_indent = Cm(indent_cm)
    p.paragraph_format.keep_with_next = keep_with_next
    if text:
        _add_formatted_runs(p, text, size_pt=size_pt, bold=bold, italic=italic)
    return p


def _add_rich_p(
    doc: Document,
    segments: List[Tuple[str, bool, bool]],
    size_pt: float = 13.0,
    align: int = WD_ALIGN_PARAGRAPH.JUSTIFY,
    after_pt: float = 6.0,
    indent_cm: float = 0.0,
    tracker: Optional[PageTracker] = None,
):
    full_txt = "".join(s[0] for s in segments)
    if tracker is not None:
        tracker.add_p_height(full_txt, size_pt=size_pt, after_pt=after_pt)
    p = doc.add_paragraph()
    p.alignment = align
    _set_para_spacing(p, line_spacing=1.3, after_pt=after_pt)
    if indent_cm:
        p.paragraph_format.first_line_indent = Cm(indent_cm)
    for txt, is_b, is_i in segments:
        r = p.add_run(txt)
        _set_run_font(r, size_pt=size_pt, bold=is_b, italic=is_i)
    return p


def _add_bullet(doc: Document, lead: str, body: str, tracker: Optional[PageTracker] = None) -> None:
    if tracker is not None:
        tracker.add_p_height(f"- {lead}{body}", size_pt=13.0, after_pt=6.0, chars_per_line=68)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    _set_para_spacing(p, line_spacing=1.3, after_pt=6.0)
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.4)
    r0 = p.add_run("- ")
    _set_run_font(r0, size_pt=13.0)
    if lead:
        _add_formatted_runs(p, lead, size_pt=13.0, bold=True)
    if body:
        _add_formatted_runs(p, body, size_pt=13.0, bold=False)


def _add_table(
    doc: Document,
    caption: str,
    headers: List[str],
    rows: List[List[Any]],
    col_widths_cm: List[float],
    center_cols: Optional[set] = None,
    bookmark: Optional[Tuple[str, int]] = None,
    tracker: Optional[PageTracker] = None,
    tracker_key: Optional[str] = None,
) -> None:
    if tracker is not None:
        tracker.add_table_height([headers] + rows, col_widths_cm, cap_key=tracker_key)
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_para_spacing(p_cap, line_spacing=1.3, after_pt=4.0, before_pt=6.0)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(caption)
    _set_run_font(rc, size_pt=13.0, bold=True)
    if bookmark is not None:
        _attach_bookmark(p_cap, bookmark[0], bookmark[1])

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    hdr_cells = tbl.rows[0].cells
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr_cells[j]
        cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_borders_and_bg(cell, fill_hex="E8F5E9")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _set_para_spacing(p, line_spacing=1.2, after_pt=0.0)
        _add_formatted_runs(p, str(h), size_pt=12.0, bold=True)

    cset = center_cols or set()
    for r_idx, row in enumerate(rows):
        row_obj = tbl.rows[r_idx + 1]
        row_obj._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for j, val in enumerate(row):
            cell = row_obj.cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_borders_and_bg(cell, fill_hex="F8FAFC" if r_idx % 2 == 1 else None)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j in cset else WD_ALIGN_PARAGRAPH.LEFT
            _set_para_spacing(p, line_spacing=1.2, after_pt=0.0)
            _add_formatted_runs(p, str(val), size_pt=12.0, bold=False)

    sp = doc.add_paragraph()
    _set_para_spacing(sp, line_spacing=1.15, after_pt=4.0)


def _prepare_word_image(
    img_path: Path,
    width_cm: float,
    media_dir: Optional[Path] = None,
    target_ppi: int = 220,
) -> Path:
    if media_dir is None:
        return img_path
    media_dir.mkdir(parents=True, exist_ok=True)
    target_w = max(400, int(round((width_cm / 2.54) * target_ppi)))
    stem = img_path.stem
    use_jpeg = stem.startswith(("fig_season_card_", "ui_", "fig_map_", "fig_ch1_multisensor"))
    ext = ".jpg" if use_jpeg else ".png"
    out_img = media_dir / f"{stem}_{target_ppi}ppi{ext}"
    if out_img.is_file():
        return out_img

    with Image.open(img_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            im_rgb = bg
        elif im.mode != "RGB":
            im_rgb = im.convert("RGB")
        else:
            im_rgb = im.copy()

    if im_rgb.width > target_w:
        new_h = max(1, int(round(im_rgb.height * (target_w / im_rgb.width))))
        im_rgb = im_rgb.resize((target_w, new_h), Image.Resampling.LANCZOS)

    if use_jpeg:
        im_rgb.save(
            out_img,
            format="JPEG",
            quality=90,
            subsampling=0,
            optimize=True,
            dpi=(target_ppi, target_ppi),
        )
    else:
        im_rgb.save(
            out_img,
            format="PNG",
            optimize=True,
            compress_level=9,
            dpi=(target_ppi, target_ppi),
        )
    return out_img


def _add_figure(
    doc: Document,
    img_path: Path,
    caption: str,
    width_cm: float = 15.95,
    bookmark: Optional[Tuple[str, int]] = None,
    tracker: Optional[PageTracker] = None,
    tracker_key: Optional[str] = None,
    media_dir: Optional[Path] = None,
) -> None:
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing figure file: {img_path}")
    if tracker is not None:
        tracker.add_figure_height(img_path, width_cm, caption, fig_key=tracker_key)
    embed_path = _prepare_word_image(img_path, width_cm, media_dir=media_dir, target_ppi=220)
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_para_spacing(p_img, line_spacing=1.15, after_pt=4.0, before_pt=6.0)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(embed_path), width=Cm(width_cm))
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_para_spacing(p_cap, line_spacing=1.3, after_pt=8.0)
    rc = p_cap.add_run(caption)
    _set_run_font(rc, size_pt=13.0, italic=True)
    if bookmark is not None:
        _attach_bookmark(p_cap, bookmark[0], bookmark[1])


def _add_part_header(doc: Document, title: str, bookmark: Optional[Tuple[str, int]] = None, tracker: Optional[PageTracker] = None, toc_key: Optional[str] = None) -> None:
    p = _add_p(doc, title, size_pt=14.0, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after_pt=2.0, before_pt=4.0, keep_with_next=True, tracker=tracker)
    if bookmark is not None:
        _attach_bookmark(p, bookmark[0], bookmark[1])
    if tracker is not None and toc_key is not None:
        tracker.pages[f"TOC::{toc_key}"] = tracker.current_label()
    _add_p(doc, "--- oOo ---", size_pt=13.0, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, after_pt=8.0, keep_with_next=True, tracker=tracker)


def _add_chapter_header(doc: Document, title: str, bookmark: Optional[Tuple[str, int]] = None, tracker: Optional[PageTracker] = None, toc_key: Optional[str] = None) -> None:
    p = _add_p(doc, title, size_pt=14.0, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after_pt=8.0, before_pt=8.0, keep_with_next=True, tracker=tracker)
    if bookmark is not None:
        _attach_bookmark(p, bookmark[0], bookmark[1])
    if tracker is not None and toc_key is not None:
        tracker.pages[f"TOC::{toc_key}"] = tracker.current_label()


def _add_heading_14(doc: Document, title: str, bookmark: Optional[Tuple[str, int]] = None, tracker: Optional[PageTracker] = None, toc_key: Optional[str] = None) -> None:
    p = _add_p(doc, title, size_pt=14.0, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after_pt=6.0, before_pt=8.0, keep_with_next=True, tracker=tracker)
    if bookmark is not None:
        _attach_bookmark(p, bookmark[0], bookmark[1])
    if tracker is not None and toc_key is not None:
        tracker.pages[f"TOC::{toc_key}"] = tracker.current_label()


def _build_cover_block(
    doc: Document,
    frame_path: Path,
    with_advisor: bool,
    cx_emu: int,
    cy_emu: int,
    pos_h_emu: int,
    pos_v_emu: int,
    doc_pr_id: int,
) -> None:
    p_school = _add_p(doc, "TRƯỜNG ĐẠI HỌC ĐỒNG THÁP", size_pt=14.0, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, after_pt=2.0)
    _add_anchored_cover_frame(p_school, frame_path, cx_emu, cy_emu, pos_h_emu, pos_v_emu, doc_pr_id)
    _add_p(doc, "KHOA CÔNG NGHỆ VÀ KỸ THUẬT", size_pt=14.0, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after_pt=118.0)

    _add_p(
        doc,
        "0023414259 – BÙI VĂN DĨ",
        size_pt=16.0,
        bold=False,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        after_pt=30.0,
    )
    _add_p(
        doc,
        "NIÊN LUẬN CÔNG NGHỆ PHẦN MỀM",
        size_pt=16.0,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        after_pt=18.0,
    )
    _add_p(
        doc,
        "XÂY DỰNG CÔNG CỤ PHÂN VÙNG VÀ ĐÁNH GIÁ MẬT ĐỘ CÂY RỪNG VÀ CỎ NGẬP NƯỚC CỦA RỪNG TRÀM CHIM QUA ẢNH VỆ TINH DỰA TRÊN MÁY HỌC",
        size_pt=17.5,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        after_pt=12.0,
    )
    _add_p(
        doc,
        "Mã số đề tài: NLCNPM23CS-28",
        size_pt=14.0,
        bold=False,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        after_pt=72.0 if with_advisor else 118.0,
    )

    p_major = _add_p(
        doc,
        "NGÀNH: KHOA HỌC MÁY TÍNH",
        size_pt=16.0,
        bold=False,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        after_pt=8.0,
    )
    p_major.paragraph_format.left_indent = Cm(2.8)

    p_cls = _add_p(
        doc,
        "LỚP: ĐHCNTT23A-CS",
        size_pt=16.0,
        bold=False,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        after_pt=48.0 if with_advisor else 96.0,
    )
    p_cls.paragraph_format.left_indent = Cm(2.8)

    if with_advisor:
        p_adv = _add_p(
            doc,
            "Giảng viên hướng dẫn: ThS. NGUYỄN QUỐC ANH",
            size_pt=15.0,
            bold=True,
            align=WD_ALIGN_PARAGRAPH.CENTER,
            after_pt=56.0,
        )
        p_adv.paragraph_format.line_spacing = 1.3

    _add_p(
        doc,
        "Đồng Tháp, tháng 12 năm 2026",
        size_pt=14.0,
        italic=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        after_pt=0.0,
    )


def _load_project_metrics() -> Dict[str, Any]:
    data_dir = ROOT_DIR / "data"
    a26_p = data_dir / "outputs" / "final_ready" / "anchor_2026_report.json"
    s23_p = data_dir / "outputs" / "final_ready" / "tramchim_2023_2026_series.csv"
    ch_p = data_dir / "outputs" / "thesis_package" / "tables" / "table_chirps_2023_2026.csv"
    unet_p = data_dir / "models" / "unet_resnet34.metrics.json"
    cr_p = data_dir / "outputs" / "final_ready" / "color_cotrain_report.json"
    seas_p = data_dir / "outputs" / "report_assets" / "seasonal_2023_2026_stats.json"
    psi_p = data_dir / "outputs" / "thesis_package" / "tables" / "table_same_season_psi.csv"
    subz_p = data_dir / "outputs" / "report_assets" / "subzone_and_grass_stats.json"

    a26 = json.loads(a26_p.read_text(encoding="utf-8")) if a26_p.is_file() else {}
    cr = json.loads(cr_p.read_text(encoding="utf-8")) if cr_p.is_file() else {}
    unet_m = json.loads(unet_p.read_text(encoding="utf-8")) if unet_p.is_file() else {}
    seasonal_stats = json.loads(seas_p.read_text(encoding="utf-8")) if seas_p.is_file() else []
    subzone_stats = json.loads(subz_p.read_text(encoding="utf-8")) if subz_p.is_file() else {}
    series = []
    if s23_p.is_file():
        with s23_p.open("r", encoding="utf-8") as f:
            series = list(csv.DictReader(f))
    chirps = []
    if ch_p.is_file():
        with ch_p.open("r", encoding="utf-8") as f:
            chirps = list(csv.DictReader(f))
    psi_rows = []
    if psi_p.is_file():
        with psi_p.open("r", encoding="utf-8") as f:
            psi_rows = list(csv.DictReader(f))
    return {
        "a26": a26,
        "cr": cr,
        "unet": unet_m,
        "series": series,
        "chirps": chirps,
        "seasonal": seasonal_stats,
        "psi": psi_rows,
        "subzone": subzone_stats,
    }


def _compile_docx(out_path: Path, toc_pages: Optional[Dict[str, str]] = None) -> Tuple[List[Tuple[str, str, float, bool]], List[Tuple[str, str]], List[Tuple[str, str]], Dict[str, str]]:
    metrics = _load_project_metrics()
    series = metrics["series"]
    seasonal_stats = metrics["seasonal"]
    psi_rows = metrics["psi"]
    subzone_stats = metrics["subzone"]
    a26 = metrics["a26"]
    unet_m = metrics["unet"]

    assets_dir = ROOT_DIR / "data" / "outputs" / "report_assets"
    figs_dir = ROOT_DIR / "data" / "outputs" / "thesis_package" / "figures"
    cover_frame_1 = assets_dir / "dthu_cover_frame_1.png"
    cover_frame_2 = assets_dir / "dthu_cover_frame_2.png"
    media_td_ctx = tempfile.TemporaryDirectory()
    media_dir = Path(media_td_ctx.name)

    doc = Document()
    _enable_update_fields(doc)
    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_NAME
    normal_style.font.size = Pt(13)
    normal_rPr = normal_style._element.get_or_add_rPr()
    normal_rFonts = normal_rPr.find(qn("w:rFonts"))
    if normal_rFonts is None:
        normal_rFonts = OxmlElement("w:rFonts")
        normal_rPr.insert(0, normal_rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        normal_rFonts.set(qn(attr), FONT_NAME)

    tracker = PageTracker()
    fig_entries: List[Tuple[str, str]] = []
    tbl_entries: List[Tuple[str, str]] = []

    def _pno(key: str, default_val: str = "1") -> str:
        return (toc_pages or {}).get(key, default_val)

    def _reg_fig(img_path: Path, fig_num: int, title: str, width_cm: float = 15.95) -> None:
        cap = f"Hình {fig_num}: {title}"
        fig_entries.append((cap, cap))
        _add_figure(
            doc,
            img_path,
            cap,
            width_cm=width_cm,
            bookmark=(f"bm_fig_{fig_num}", 200 + fig_num),
            tracker=tracker,
            tracker_key=f"FIG::{cap}",
            media_dir=media_dir,
        )

    def _reg_tbl(tbl_num: int, title: str, headers: List[str], rows: List[List[Any]], widths: List[float], center_cols: Optional[set] = None) -> None:
        cap = f"Bảng {tbl_num}: {title}"
        tbl_entries.append((cap, cap))
        _add_table(
            doc,
            cap,
            headers,
            rows,
            widths,
            center_cols=center_cols,
            bookmark=(f"bm_tbl_{tbl_num}", 300 + tbl_num),
            tracker=tracker,
            tracker_key=f"TBL::{cap}",
        )

    # =========================================================================
    # SECTION 0: BÌA CHÍNH (in giấy cứng, không có tên GVHD, không đánh số trang)
    # =========================================================================
    s0 = doc.sections[0]
    _set_section_a4(s0, left_cm=2.5, right_cm=2.5, top_cm=2.45, bottom_cm=2.2)
    _set_page_border(s0, False)
    _clear_footer(s0)
    _build_cover_block(doc, cover_frame_1, with_advisor=False, cx_emu=6130925, cy_emu=9251315, pos_h_emu=701675, pos_v_emu=695960, doc_pr_id=101)

    # =========================================================================
    # SECTION 1: BÌA LÓT (giấy A4 thường, có tên GVHD, không đánh số trang)
    # =========================================================================
    s1 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    _set_section_a4(s1, left_cm=2.5, right_cm=2.5, top_cm=2.45, bottom_cm=2.2)
    _set_page_border(s1, False)
    _clear_footer(s1)
    _build_cover_block(doc, cover_frame_2, with_advisor=True, cx_emu=6130925, cy_emu=9295130, pos_h_emu=720725, pos_v_emu=699770, doc_pr_id=102)

    # =========================================================================
    # SECTION 2: FRONT MATTER (Lề 3/2/2/2, không viền trang, không đánh số trang)
    # =========================================================================
    s2 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    _set_section_a4(s2, left_cm=3.0, right_cm=2.0, top_cm=2.0, bottom_cm=2.0)
    _set_page_border(s2, False)
    _clear_footer(s2)

    _add_chapter_header(doc, "LỜI CẢM ƠN")
    _add_p(
        doc,
        "Em xin gửi lời cảm ơn chân thành đến Ban Giám hiệu Trường Đại học Đồng Tháp, Ban Chủ nhiệm Khoa Công nghệ và Kỹ thuật cùng quý thầy cô đã giảng dạy, truyền đạt kiến thức nền tảng về công nghệ phần mềm, cơ sở dữ liệu, hệ thống thông tin địa lý và máy học trong suốt quá trình học tập tại trường.",
        indent_cm=1.0,
    )
    _add_p(
        doc,
        "Em xin trân trọng cảm ơn ThS. Nguyễn Quốc Anh, giảng viên trực tiếp hướng dẫn đề tài NLCNPM23CS-28, đã góp ý chi tiết từ khâu xác định bài toán phân vùng rừng tràm và cỏ ngập nước tại Vườn quốc gia Tràm Chim cho đến kiểm thử mô-đun và chỉnh sửa báo cáo.",
        indent_cm=1.0,
    )
    _add_p(
        doc,
        "Em cũng cảm ơn quý thầy cô phản biện (kỳ báo cáo 22/12 – 28/12/2026), gia đình và tập thể lớp ĐHCNTT23A-CS đã hỗ trợ điều kiện thực nghiệm để đề tài hoàn thành đúng hạn. Do chưa có điều kiện đi đo đạc GPS trực tiếp ngoài thực địa trong vườn, báo cáo khó tránh khỏi thiếu sót; em rất mong nhận được nhận xét và góp ý của quý thầy cô.",
        indent_cm=1.0,
    )
    doc.add_page_break()

    _add_chapter_header(doc, "LỜI DẪN")
    _add_p(
        doc,
        "Vườn quốc gia (VQG) Tràm Chim ở huyện Tam Nông, tỉnh Đồng Tháp lưu giữ vùng đất ngập nước đặc trưng của Đồng Tháp Mười với hai sinh cảnh chính đan xen nhau: rừng tràm (Melaleuca cajuputi) và đồng cỏ ngập nước theo mùa. Công tác theo dõi định kỳ độ che phủ của cả tầng cây gỗ lẫn thảm cỏ phục vụ trực tiếp cho kế hoạch điều tiết nước, bảo vệ bãi kiếm ăn của sếu đầu đỏ và phòng cháy mùa khô. Theo Quyết định số 1106/QĐ-BNNMT ngày 31/3/2026 [1; 1], [20], cả nước năm 2025 có 14.971.553 ha rừng (tỷ lệ che phủ 42,03%), nhưng vùng Đồng bằng sông Cửu Long chỉ có hơn 221.000 ha, thấp nhất cả nước [21]. Vì vậy, số liệu theo dõi chi tiết ở từng lô rừng trong Vườn giúp công tác quản lý bảo tồn chủ động hơn.",
        indent_cm=1.0,
    )
    _add_p(
        doc,
        "Báo cáo niên luận mã số NLCNPM23CS-28 với đề tài \"Xây dựng công cụ phân vùng và đánh giá mật độ cây rừng và cỏ ngập nước của rừng Tràm Chim qua ảnh vệ tinh dựa trên máy học\" trình bày quá trình thiết kế và cài đặt hệ thống WebGIS hoàn chỉnh. Hệ thống kết hợp Học máy tổ hợp (Random Forest, LightGBM) và Học sâu (ResNet34-UNet) để phân loại 4 lớp phủ cốt lõi (Rừng tràm, Cỏ ngập nước, Mặt nước, Đất trống / Đê kênh) ở độ phân giải 10 m, đồng thời ước lượng mật độ che phủ của rừng tràm và cỏ ngập nước trên lưới 50×50 m và 100×100 m giai đoạn 2023–2026.",
        indent_cm=1.0,
    )
    _add_p(
        doc,
        "Về mặt kỹ thuật, báo cáo tập trung xử lý ba vấn đề phát sinh từ dữ liệu thực tế tại Tràm Chim: (1) khắc phục nhiễu mây mùa lũ và sự lẫn phổ giữa tràm non/tràm thưa với cỏ ống cao bằng ảnh quang học đa mùa Sentinel-2 L2A, tán xạ ngược Radar Sentinel-1 SAR và phân hoạch khối không gian 1×1 km kèm vùng đệm 250 m chống rò rỉ dữ liệu; (2) gom lô suy luận ONNX Runtime CUDA trên GPU NVIDIA GeForce GTX 1650 kết hợp vector hóa Shapely/Pyogrio để rút ngắn thời gian chạy toàn Vườn từ 61,18 giây xuống còn 8,60–9,12 giây; và (3) tích hợp công cụ Mini QGIS ngay trên trình duyệt cùng tab Luận văn tự động cập nhật biểu đồ theo đúng vùng AOI người dùng đang chọn.",
        indent_cm=1.0,
    )
    doc.add_page_break()

    expected_toc_spec = [
        ("PHẦN MỘT: MỞ ĐẦU", "PHẦN MỘT: MỞ ĐẦU", 0.0, True),
        ("1. Đặt vấn đề", "1. Đặt vấn đề", 0.5, False),
        ("2. Ý nghĩa lý thuyết, thực tiễn của đề tài", "2. Ý nghĩa lý thuyết, thực tiễn của đề tài", 0.5, False),
        ("3. Mục tiêu của đề tài", "3. Mục tiêu của đề tài", 0.5, False),
        ("4. Phạm vi của đề tài", "4. Phạm vi của đề tài", 0.5, False),
        ("5. Các phương pháp nghiên cứu", "5. Các phương pháp nghiên cứu", 0.5, False),
        ("6. Kế hoạch thực hiện đề tài", "6. Kế hoạch thực hiện đề tài", 0.5, False),
        ("PHẦN HAI: NỘI DUNG", "PHẦN HAI: NỘI DUNG", 0.0, True),
        ("CHƯƠNG 1: CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH HÓA BÀI TOÁN VIỄN THÁM – MÁY HỌC", "CHƯƠNG 1: CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH HÓA BÀI TOÁN VIỄN THÁM – MÁY HỌC", 0.25, True),
        ("1. Tổng quan các công trình nghiên cứu liên quan", "1. Tổng quan các công trình nghiên cứu liên quan", 0.7, False),
        ("2. Cơ sở vật lý viễn thám đa cảm biến tại VQG Tràm Chim", "2. Cơ sở vật lý viễn thám đa cảm biến tại VQG Tràm Chim", 0.7, False),
        ("2.1. Quang phổ Sentinel-2 L2A, lọc mây và hệ phân loại 4 lớp", "2.1. Quang phổ Sentinel-2 L2A, lọc mây và hệ phân loại 4 lớp", 1.1, False),
        ("2.2. Hệ thống 37 kênh đặc trưng vật lý và bộ lọc tương phản 9×9", "2.2. Hệ thống 37 kênh đặc trưng vật lý và bộ lọc tương phản 9×9", 1.1, False),
        ("2.3. Tán xạ ngược Radar Sentinel-1 SAR và bộ lọc Refined Lee", "2.3. Tán xạ ngược Radar Sentinel-1 SAR và bộ lọc Refined Lee", 1.1, False),
        ("2.4. Phân tích trôi phân bố phổ cùng mùa (Same-season PSI)", "2.4. Phân tích trôi phân bố phổ cùng mùa (Same-season PSI)", 1.1, False),
        ("3. Cơ sở toán học mô hình tổ hợp và ước lượng mật độ Sub-pixel", "3. Cơ sở toán học mô hình tổ hợp và ước lượng mật độ Sub-pixel", 0.7, False),
        ("3.1. Khoảng cách tách lớp Jeffries-Matusita và chuẩn hóa 4 lớp", "3.1. Khoảng cách tách lớp Jeffries-Matusita và chuẩn hóa 4 lớp", 1.1, False),
        ("3.2. Phân hoạch khối không gian 1×1 km và hành lang đệm 250 m", "3.2. Phân hoạch khối không gian 1×1 km và hành lang đệm 250 m", 1.1, False),
        ("3.3. Kiến trúc mạng ResNet34-UNet và hiệu chuẩn Temperature Scaling", "3.3. Kiến trúc mạng ResNet34-UNet và hiệu chuẩn Temperature Scaling", 1.1, False),
        ("3.4. Học máy tổ hợp và công thức mật độ lai Sub-pixel đa cấp", "3.4. Học máy tổ hợp và công thức mật độ lai Sub-pixel đa cấp", 1.1, False),
        ("CHƯƠNG 2: PHÂN TÍCH THIẾT KẾ HỆ THỐNG VÀ CÀI ĐẶT GIẢI THUẬT", "CHƯƠNG 2: PHÂN TÍCH THIẾT KẾ HỆ THỐNG VÀ CÀI ĐẶT GIẢI THUẬT", 0.25, True),
        ("1. Phân tích yêu cầu, Use Case và đặc tả dữ liệu WebGIS", "1. Phân tích yêu cầu, Use Case và đặc tả dữ liệu WebGIS", 0.7, False),
        ("2. Kiến trúc Docker 5 dịch vụ, CSDL PostGIS và giao thức WebSocket", "2. Kiến trúc Docker 5 dịch vụ, CSDL PostGIS và giao thức WebSocket", 0.7, False),
        ("3. Các giải thuật và mô-đun tối ưu hóa trọng tâm", "3. Các giải thuật và mô-đun tối ưu hóa trọng tâm", 0.7, False),
        ("3.1. Tiền xử lý GEE đa mùa, lấp mây bảo toàn và ảnh siêu nét 2,5 m", "3.1. Tiền xử lý GEE đa mùa, lấp mây bảo toàn và ảnh siêu nét 2,5 m", 1.1, False),
        ("3.2. Tự sinh hạt giống SLIC đa năm (1A/1B) và tách kênh đê", "3.2. Tự sinh hạt giống SLIC đa năm (1A/1B) và tách kênh đê", 1.1, False),
        ("3.3. Suy luận ONNX CUDA gom lô trên GPU và vector hóa Pyogrio", "3.3. Suy luận ONNX CUDA gom lô trên GPU và vector hóa Pyogrio", 1.1, False),
        ("3.4. Đũa thần phổ Z-score, duyệt 1-Click 30 mảng và Rollback", "3.4. Đũa thần phổ Z-score, duyệt 1-Click 30 mảng và Rollback", 1.1, False),
        ("CHƯƠNG 3: KẾT QUẢ THỰC NGHIỆM, ĐÁNH GIÁ SINH THÁI VÀ DEMO WEBGIS", "CHƯƠNG 3: KẾT QUẢ THỰC NGHIỆM, ĐÁNH GIÁ SINH THÁI VÀ DEMO WEBGIS", 0.25, True),
        ("1. Môi trường thực nghiệm và phân bố bộ mẫu chuẩn Mốc 2026", "1. Môi trường thực nghiệm và phân bố bộ mẫu chuẩn Mốc 2026", 0.7, False),
        ("2. Kết quả Ablation, đồng huấn luyện 3 vòng và 4-Fold không gian", "2. Kết quả Ablation, đồng huấn luyện 3 vòng và 4-Fold không gian", 0.7, False),
        ("3. Diễn biến không gian 4 lớp theo năm và 12 kỳ mùa (2023–2026)", "3. Diễn biến không gian 4 lớp theo năm và 12 kỳ mùa (2023–2026)", 0.7, False),
        ("4. Mật độ Rừng tràm, Cỏ ngập nước đa tỷ lệ và theo phân khu A1–A5, A2", "4. Mật độ Rừng tràm, Cỏ ngập nước đa tỷ lệ và theo phân khu A1–A5, A2", 0.7, False),
        ("5. Kiểm thử tự động toàn hệ thống và giới thiệu giao diện demo", "5. Kiểm thử tự động toàn hệ thống và giới thiệu giao diện demo", 0.7, False),
        ("PHẦN BA: KẾT LUẬN", "PHẦN BA: KẾT LUẬN", 0.0, True),
        ("1. Kết quả đạt được", "1. Kết quả đạt được", 0.5, False),
        ("2. Hạn chế", "2. Hạn chế", 0.5, False),
        ("3. Hướng phát triển", "3. Hướng phát triển", 0.5, False),
        ("TÀI LIỆU THAM KHẢO", "TÀI LIỆU THAM KHẢO", 0.0, True),
        ("GHI CHÚ CÁC THUẬT NGỮ", "GHI CHÚ CÁC THUẬT NGỮ", 0.0, True),
        ("PHỤ LỤC", "PHỤ LỤC", 0.0, True),
    ]

    toc_bm_map = {key: f"bm_toc_{idx + 1}" for idx, (key, *_rest) in enumerate(expected_toc_spec)}
    _add_chapter_header(doc, "MỤC LỤC")
    for key, label, ind, is_b in expected_toc_spec:
        bm = toc_bm_map[key] if key != "PHỤ LỤC" else None
        _add_toc_line(doc, label, _pno(f"TOC::{key}", "—"), indent_cm=ind, bold=is_b, bookmark_name=bm)
    doc.add_page_break()

    expected_figs_spec = [
        "Hình 1: Đặc trưng đa cảm biến VQG Tràm Chim (EPSG:32648) và phân hoạch khối 1×1 km đệm 250 m chống rò rỉ",
        "Hình 2: Chữ ký phổ NDVI đa mùa và không gian tách lớp Tràm thưa (1B) bằng Radar Sentinel-1 VH",
        "Hình 3: Diễn biến NDVI trung bình theo từng mùa thủy văn tại VQG Tràm Chim (2022–2025)",
        "Hình 4: Sơ đồ Use Case tổng quát hệ thống WebGIS Giám sát VQG Tràm Chim",
        "Hình 5: Kiến trúc phân tầng 5 dịch vụ Docker Compose, PostGIS và Google Earth Engine",
        "Hình 6: Sơ đồ thực thể kết hợp (ERD) cơ sở dữ liệu không gian PostgreSQL 16 và PostGIS 3.4",
        "Hình 7: Sơ đồ tuần tự xử lý tác vụ phân tích trên GPU và đồng bộ WebSocket thời gian thực",
        "Hình 8: Quy trình tổng thể xử lý dữ liệu đa cảm biến, học chủ động và mô hình 4 lớp",
        "Hình 9: Tiến trình cải thiện Macro-F1 qua các tổ hợp mùa, cảm biến S2/S1 và 4 lớp",
        "Hình 10: Kết quả kiểm định chéo không gian 4-Fold và IoU từng lớp trên Mô hình Mốc chuẩn 2026",
        "Hình 11: Đường cong học theo cỡ mẫu nhãn đối chiếu (10%–100%, trung bình 3 hạt giống)",
        "Hình 12: Bản đồ phân bố không gian 4 lớp phủ VQG Tràm Chim giai đoạn 2023–2026",
        "Hình 13: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2023, Mùa khô T1–T3)",
        "Hình 14: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2023, Chuyển mùa T4–T6)",
        "Hình 15: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2023, Mùa lũ T8–T11)",
        "Hình 16: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2024, Mùa khô T1–T3)",
        "Hình 17: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2024, Chuyển mùa T4–T6)",
        "Hình 18: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2024, Mùa lũ T8–T11)",
        "Hình 19: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2025, Mùa khô T1–T3)",
        "Hình 20: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2025, Chuyển mùa T4–T6)",
        "Hình 21: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2025, Mùa lũ T8–T11)",
        "Hình 22: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2026, Mùa khô T1–T3)",
        "Hình 23: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2026, Chuyển mùa T4–T6)",
        "Hình 24: Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật (Năm 2026, Mùa lũ T8–T11)",
        "Hình 25: Bản đồ mật độ Rừng tràm 50×50 m năm 2026 và biến động không gian 2023–2026",
        "Hình 26: Bản đồ mật độ Cỏ ngập nước 50×50 m năm 2026 và biến động không gian 2023–2026",
        "Hình 27: Chuỗi biến động diện tích 4 lớp và mật độ Rừng tràm 50×50 m giai đoạn 2023–2026",
        "Hình 28: Cơ cấu diện tích 4 lớp phủ và phân cấp số ô mật độ lưới 50×50 m (2023–2026)",
        "Hình 29: Lượng mưa CHIRPS theo năm/mùa lũ và diện tích Rừng tràm, Mặt nước (2023–2026)",
        "Hình 30: Đối chiếu tỷ lệ che phủ rừng năm 2025 theo Quyết định 1106/QĐ-BNNMT và VQG Tràm Chim",
        "Hình 31: Giao diện Phân tích AI (trạng thái hệ thống, GPU GTX 1650 và lưới mật độ 50×50 m)",
        "Hình 32: Giao diện ảnh vệ tinh GEE 2,5 m sắc nét và kết quả So sánh biến động 2 kỳ (2023–2025)",
        "Hình 33: Giao diện Mini QGIS gắn nhãn màu giả B8-B4-B3 và thanh rèm so sánh trực tiếp",
        "Hình 34: Giao diện tab Luận văn & Sơ đồ đồng bộ tức thì kèm liên kết tải Báo cáo Word",
        "Hình 35: Giao diện Hướng dẫn tương tác từng bước E2E dành cho người dùng mới",
    ]
    _add_chapter_header(doc, "DANH MỤC HÌNH")
    for idx_f, ftitle in enumerate(expected_figs_spec, start=1):
        bm_f = f"bm_fig_{idx_f}"
        _add_toc_line(doc, ftitle, _pno(f"FIG::{ftitle}", "Phụ lục" if idx_f == len(expected_figs_spec) else str(idx_f)), indent_cm=0.0, bold=False, bookmark_name=bm_f)
    doc.add_page_break()

    expected_tbls_spec = [
        "Bảng 1: Kế hoạch thực hiện đề tài niên luận theo 5 giai đoạn",
        "Bảng 2: Hệ phân loại 4 lớp phủ chuẩn, mã màu đồng bộ và dấu hiệu giải đoán phổ/SAR",
        "Bảng 3: Độ trôi phân bố phổ cùng mùa PSI(NDVI) và PSI(MNDWI) giai đoạn 2022–2025",
        "Bảng 4: Đặc tả chi tiết 5 ca sử dụng trọng tâm (UC-01 đến UC-05) của hệ thống WebGIS",
        "Bảng 5: Đặc tả tham số đầu vào và sản phẩm đầu ra của hệ thống WebGIS",
        "Bảng 6: Thiết kế các bảng cơ sở dữ liệu không gian PostgreSQL và PostGIS",
        "Bảng 7: Đặc tả các nhóm giao diện lập trình RESTful API và WebSocket thời gian thực",
        "Bảng 8: Phân tích thời gian thực thi từng công đoạn suy luận và xuất bản đồ trước – sau tối ưu",
        "Bảng 9: So sánh Macro-F1 kiểm định qua các tổ hợp mùa, cảm biến và mô hình",
        "Bảng 10: Kết quả đồng huấn luyện 3 vòng và kiểm định chéo không gian 4-Fold Mốc chuẩn 2026",
        "Bảng 11: Tổng hợp diện tích 4 lớp và mật độ cây rừng, cỏ ngập nước lưới 50×50 m (2023–2026)",
        "Bảng 12: Biến động diện tích 4 lớp phủ VQG Tràm Chim qua 12 kỳ mùa thủy văn (2023–2026)",
        "Bảng 13: Phân cấp mật độ Rừng tràm, Cỏ ngập nước 50×50 m (2023–2026) và đối chiếu 100×100 m (2025)",
        "Bảng 14: Đối chiếu cơ cấu 4 lớp phủ giữa Khối Tây (A1, A3, A4, A5) và Khối Đông (Phân khu A2)",
        "Bảng 15: Đối chiếu kết quả VQG Tràm Chim năm 2025 với số liệu Quyết định 1106/QĐ-BNNMT",
        "Bảng 16: Kết quả kiểm thử tự động toàn hệ thống và hiệu năng thực thi trên GPU GTX 1650",
        "Bảng 17: Giải thích các thuật ngữ và ký hiệu viết tắt sử dụng trong báo cáo",
    ]
    _add_chapter_header(doc, "DANH MỤC BẢNG")
    for idx_tb, ttitle in enumerate(expected_tbls_spec, start=1):
        _add_toc_line(doc, ttitle, _pno(f"TBL::{ttitle}", str(idx_tb)), indent_cm=0.0, bold=False, bookmark_name=f"bm_tbl_{idx_tb}")

    # =========================================================================
    # SECTION 3: MAIN CONTENT (Bắt đầu đánh số trang từ 1, lề 3/2/2/2, canh giữa footer)
    # =========================================================================
    s3 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    _set_section_a4(s3, left_cm=3.0, right_cm=2.0, top_cm=2.0, bottom_cm=2.0)
    _set_page_border(s3, False)
    _set_centered_page_number_footer(s3, start_at=1)
    tracker.start_content()

    _add_part_header(doc, "PHẦN MỘT: MỞ ĐẦU", bookmark=(toc_bm_map["PHẦN MỘT: MỞ ĐẦU"], 1), tracker=tracker, toc_key="PHẦN MỘT: MỞ ĐẦU")

    _add_heading_14(doc, "1. Đặt vấn đề", bookmark=(toc_bm_map["1. Đặt vấn đề"], 2), tracker=tracker, toc_key="1. Đặt vấn đề")
    _add_p(
        doc,
        "Vườn quốc gia (VQG) Tràm Chim thuộc huyện Tam Nông, tỉnh Đồng Tháp là một trong những mẫu hình cuối cùng còn sót lại của vùng đất trũng phèn Đồng Tháp Mười. Chế độ thủy văn vùng này chịu tác động trực tiếp từ dòng chảy sông Mê Kông và các đợt khô hạn kiểu El Niño, làm thay đổi liên tục mực nước giữa các tiểu khu. Trong ranh giới bảo tồn, thảm thực vật phát triển song song hai nhóm sinh cảnh chính là rừng tràm (Melaleuca cajuputi) và đồng cỏ ngập nước theo mùa (cỏ năng kim, lúa ma, cỏ ống, sen súng), tạo bãi kiếm ăn và sinh sản cho sếu đầu đỏ cùng nhiều loài thủy cầm.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Theo Quyết định số 1106/QĐ-BNNMT ngày 31/3/2026 của Bộ Nông nghiệp và Môi trường công bố hiện trạng rừng toàn quốc năm 2025 [1; 1], [20], cả nước có 14.971.553 ha rừng (10.079.366 ha rừng tự nhiên và 4.892.187 ha rừng trồng; diện tích đủ tiêu chí tính tỷ lệ che phủ là 13.924.835 ha) với tỷ lệ che phủ đạt 42,03%. Tuy nhiên, diện tích rừng phân bố rất lệch giữa các vùng sinh thái: vùng Đồng bằng sông Cửu Long đứng thấp nhất cả nước với hơn 221.000 ha, tỷ lệ che phủ gần 5,3% [21]. Đặt trong bối cảnh đó, việc theo dõi định lượng diện tích và mật độ từng lô rừng tràm lẫn thảm cỏ tại VQG Tràm Chim (7.156,56 ha trên lưới raster 10 m) là cơ sở số liệu trực tiếp phục vụ điều tiết thủy văn và phòng cháy rừng.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Nếu phân tích ảnh vệ tinh bằng thao tác thủ công trên phần mềm GIS để bàn, quy trình thường vướng bốn khó khăn thực tế. Thứ nhất, mùa lũ từ tháng 8 đến tháng 11 có mây đối lưu che phủ dày, khiến độ phủ pixel sạch gốc của Sentinel-2 có kỳ chỉ còn 84,2%–85,6%. Thứ hai, ở kích thước pixel 10 m, các tuyến kênh nội đồng và bờ đê hẹp hay bị trộn phổ, dễ khiến mặt nước lòng kênh bị gán nhầm thành đất đê trống. Thứ ba, tán tràm non hoặc tràm trồng thưa (nhóm 1B) có phản xạ xanh lục gần trùng với cỏ ống và lúa ma cao nếu chỉ dựa vào chỉ số thực vật NDVI. Thứ tư, cách chia tập huấn luyện và kiểm thử ngẫu nhiên từng pixel trên bản đồ liên tục gây rò rỉ dữ liệu do tự tương quan không gian, đẩy độ chính xác đánh giá lên cao giả tạo nhưng giảm mạnh khi chạy sang năm khác.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Để giải quyết đồng bộ bốn điểm nghẽn trên, đề tài mã số NLCNPM23CS-28 xây dựng công cụ WebGIS kết hợp Google Earth Engine, mô hình phân vùng tổ hợp trên GPU (Random Forest, LightGBM và ResNet34-UNet), phân hệ tự gán nhãn Mini QGIS ngay trên trình duyệt và trang tổng hợp số liệu đồng bộ trực tiếp theo vùng nghiên cứu mà người dùng chọn.",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "2. Ý nghĩa lý thuyết, thực tiễn của đề tài", bookmark=(toc_bm_map["2. Ý nghĩa lý thuyết, thực tiễn của đề tài"], 3), tracker=tracker, toc_key="2. Ý nghĩa lý thuyết, thực tiễn của đề tài")
    _add_p(
        doc,
        "Về mặt lý thuyết, đề tài kiểm chứng quy trình học máy viễn thám chống rò rỉ không gian theo khuyến nghị của Roberts và cộng sự (2017) [16; 918] bằng cách chia lưới khối 1×1 km kết hợp hành lang đệm loại trừ 250 m (`IGNORE_INDEX = 255`), đồng thời ghép 37 kênh vật lý đa mùa bất biến thang đo với tán xạ ngược Radar Sentinel-1 SAR [23]. Khoảng cách Jeffries–Matusita [14; 273] trên ma trận hiệp phương sai co Ledoit–Wolf [9; 365] giải thích định lượng vì sao hợp nhất 7 lớp dễ lẫn phổ về 4 lớp phủ cốt lõi giúp tăng độ ổn định mô hình, còn công thức mật độ lai Sub-pixel quy đổi xác suất hậu nghiệm 10 m thành tỷ lệ che phủ liên tục trên lưới 50×50 m và 100×100 m.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Về mặt thực tiễn, hệ thống đóng gói sẵn qua Docker Compose và tận dụng GPU phổ thông NVIDIA GeForce GTX 1650 (4 GB VRAM). Người dùng có thể chọn toàn VQG, từng phân khu A1/A2 hoặc tự vẽ đa giác trên bản đồ, bật ảnh vệ tinh siêu nét 2,5 m, dùng Đũa thần phổ hoặc bấm duyệt 1-Click 30 mảng bất đồng để hiệu chỉnh mô hình rồi tải về GeoJSON, GeoTIFF, gói QGIS (.zip) và báo cáo phân tích chỉ sau 8,60–9,12 giây toàn Vườn.",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "3. Mục tiêu của đề tài", bookmark=(toc_bm_map["3. Mục tiêu của đề tài"], 4), tracker=tracker, toc_key="3. Mục tiêu của đề tài")
    _add_bullet(doc, "Xây dựng đường ống dữ liệu đa cảm biến giai đoạn 2023–2026: ", "tự động lọc mây Sentinel-2 L2A [22] bằng Cloud Score+ [24], lấp khuyết mây theo trình tự mùa cùng năm có lưu mặt nạ hợp lệ gốc, kết hợp Radar Sentinel-1 SAR [23] (lọc đốm Refined Lee 3×3 [10; 165]) và lượng mưa CHIRPS [4; 1] trên hệ tọa độ phẳng EPSG:32648.", tracker=tracker)
    _add_bullet(doc, "Chuẩn hóa mô hình 4 lớp và đánh giá đồng thời mật độ Rừng tràm lẫn Cỏ ngập nước: ", "phân tách Rừng tràm (gồm tràm tán kín 1A và tràm non/thưa 1B), Cỏ ngập nước, Mặt nước và Đất trống / Đê kênh với mức đồng thuận Macro-F1 trên bộ nhãn đối chiếu phân tách khối không gian >= 0,90 kèm đối chiếu độc lập với dữ liệu viễn thám bên ngoài; tính mật độ lai Sub-pixel cho cả Rừng tràm (`density.geojson`) và Cỏ ngập nước (`grass_density.geojson`) ở độ phân giải lưới 50×50 m và 100×100 m.", tracker=tracker)
    _add_bullet(doc, "Phát triển ứng dụng WebGIS liên thông 3 phân hệ thời gian thực: ", "gồm phân hệ Phân tích AI & So sánh biến động 2 kỳ, phân hệ Mini QGIS học chủ động (Đũa thần Z-score, Soi phổ, Duyệt 1-Click 30 mảng bất đồng, train nóng + Rollback) và phân hệ Luận văn & Sơ đồ đồng bộ trực tiếp theo vùng AOI.", tracker=tracker)
    _add_bullet(doc, "Tối ưu hiệu năng GPU và kiểm định phần mềm tự động toàn diện: ", "rút ngắn thời gian suy luận và vector hóa toàn VQG xuống dưới 15 giây trên GPU GTX 1650; vượt qua đầy đủ kiểm thử Backend API, AI Worker chống rò rỉ và kiểm thử giao diện Playwright E2E.", tracker=tracker)

    _add_heading_14(doc, "4. Phạm vi của đề tài", bookmark=(toc_bm_map["4. Phạm vi của đề tài"], 5), tracker=tracker, toc_key="4. Phạm vi của đề tài")
    _add_bullet(doc, "Phạm vi không gian: ", "VQG Tràm Chim (được công nhận là Khu Ramsar thứ 4 của Việt Nam và thứ 2.000 của thế giới ngày 02/02/2012, tổ chức lễ đón nhận chứng chỉ ngày 22/5/2012 [26]) có tổng diện tích quản lý hành chính theo quy hoạch khoảng 7.313 ha gồm 5 phân khu A1–A5 và khu hành chính. Trong phạm vi đề tài, ranh giới phân tích thực tế từ `data/tram_chim_aoi.geojson` bao trùm hai khối đất ngập nước có đê bao chính: Khối Tây (các khu A1, A3, A4, A5 rộng 5.235,37 ha vector, tương ứng 5.257,45 ha trên lưới raster 10 m) và Khối Đông (Phân khu A2 rộng 1.885,44 ha vector, tương ứng 1.899,11 ha trên lưới 10 m), tổng cộng 7.120,8 ha diện tích vector trắc địa, 7.150,69 ha khi cắt phẳng trên WebGIS và 7.156,56 ha (715.656 pixel, 71,57 km²) trên lưới raster 10 m chuẩn hóa EPSG:32648.", tracker=tracker)
    _add_bullet(doc, "Phạm vi thời gian và chu kỳ thủy văn: ", "phân tích chuỗi 4 năm 2023–2026 gồm đủ 3 kỳ mùa mỗi năm (Mùa khô T1–T3, Chuyển mùa T4–T6, Mùa lũ T8–T11), đối chiếu độ trôi phổ 2022–2025 và số liệu kiểm kê rừng năm 2025 theo Quyết định 1106/QĐ-BNNMT ngày 31/3/2026 [1; 1].", tracker=tracker)
    _add_bullet(doc, "Phạm vi kỹ thuật và lưới sản phẩm: ", "bản đồ phân loại 4 lớp ở mức 10 m/pixel, lưới mật độ chuẩn 50×50 m (0,25 ha/ô) kèm tùy chọn 100×100 m (1,00 ha/ô), hỗ trợ hiển thị ảnh vệ tinh nội suy 2,5 m/px.", tracker=tracker)

    _add_heading_14(doc, "5. Các phương pháp nghiên cứu", bookmark=(toc_bm_map["5. Các phương pháp nghiên cứu"], 6), tracker=tracker, toc_key="5. Các phương pháp nghiên cứu")
    _add_bullet(doc, "Phương pháp tính toán đám mây viễn thám: ", "truy vấn và tính tổ hợp trung vị phổ theo mùa trực tiếp trên Google Earth Engine [5; 18] trước khi đồng bộ về bộ nhớ đệm GeoTIFF nội bộ.", tracker=tracker)
    _add_bullet(doc, "Phương pháp học máy tổ hợp và học sâu phân đoạn ảnh: ", "kết hợp Random Forest [3; 5], LightGBM [8; 3146] trên 37 kênh vật lý với mạng U-Net [17; 234] dùng bộ mã hóa ResNet34 [7; 770], hiệu chuẩn xác suất bằng Temperature Scaling [6; 1321] và xuất suy luận sang ONNX Runtime CUDA.", tracker=tracker)
    _add_bullet(doc, "Phương pháp kiểm định thực nghiệm và kỹ nghệ phần mềm: ", "áp dụng kiểm định chéo phân tầng theo khối 1×1 km [16; 918] (Spatial 4-Fold CV), đánh giá chỉ số trôi phân bố phổ PSI, ước lượng sai số diện tích theo Olofsson [12; 42], tương quan Pearson lượng mưa CHIRPS [4; 1] và kiểm thử tự động qua `unittest`, `pytest` cùng Playwright E2E.", tracker=tracker)

    _add_heading_14(doc, "6. Kế hoạch thực hiện đề tài", bookmark=(toc_bm_map["6. Kế hoạch thực hiện đề tài"], 7), tracker=tracker, toc_key="6. Kế hoạch thực hiện đề tài")
    _add_p(
        doc,
        "Tiến độ triển khai, nội dung công việc trọng tâm và sản phẩm bàn giao tương ứng của đề tài niên luận được phân chia theo 5 giai đoạn như trình bày tại Bảng 1.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_tbl(
        1,
        "Kế hoạch thực hiện đề tài niên luận theo 5 giai đoạn",
        ["Giai đoạn", "Nội dung công việc trọng tâm", "Sản phẩm đầu ra chính", "Trạng thái"],
        [
            ["Giai đoạn 1", "Thiết kế kiến trúc Docker 5 dịch vụ, CSDL PostGIS, API nền tảng và quy trình GEE EPSG:32648", "Monorepo chuẩn hóa, schema aoi_queries & tasks, xác thực GEE", "Hoàn thành"],
            ["Giai đoạn 2", "Xây dựng đường ống S2 L2A + S1 SAR, lọc đốm Refined Lee, chống rò rỉ khối 1×1 km và đệm 250 m", "Mô-đun gee_pipeline.py, spatial_split, bộ kiểm thử pytest chống rò rỉ", "Hoàn thành"],
            ["Giai đoạn 3", "Chuẩn hóa 4 lớp phủ, tự sinh hạt giống SLIC (1A/1B + Mặt nước), train Mô hình Mốc chuẩn 2026", "Trọng số rf_4class, lgbm_4class, unet_resnet34.onnx, chuỗi 2023–2026", "Hoàn thành"],
            ["Giai đoạn 4", "Phát triển Mini QGIS (Đũa thần, 1-Click bất đồng), ảnh 2,5 m sắc nét và tab Luận văn đồng bộ AOI", "Giao diện WebGIS React + MapLibre + SVG trực tiếp theo vùng chọn", "Hoàn thành"],
            ["Giai đoạn 5", "Tối ưu batch GPU CUDA GTX 1650 + vector hóa Pyogrio (8,7s), kiểm thử toàn hệ thống và viết báo cáo", "17/17 API OK, 56/56 Pytest OK, Playwright E2E 0 lỗi, Báo cáo Niên luận", "Hoàn thành"],
        ],
        [2.6, 6.2, 4.9, 2.3],
        center_cols={0, 3},
    )

    doc.add_page_break()
    tracker.new_page()

    # =========================================================================
    # PHẦN HAI: NỘI DUNG — 3 CHƯƠNG CHUYÊN SÂU
    # =========================================================================
    _add_part_header(doc, "PHẦN HAI: NỘI DUNG", bookmark=(toc_bm_map["PHẦN HAI: NỘI DUNG"], 8), tracker=tracker, toc_key="PHẦN HAI: NỘI DUNG")

    # --- CHƯƠNG 1 ---
    _add_chapter_header(doc, "CHƯƠNG 1: CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH HÓA BÀI TOÁN VIỄN THÁM – MÁY HỌC", bookmark=(toc_bm_map["CHƯƠNG 1: CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH HÓA BÀI TOÁN VIỄN THÁM – MÁY HỌC"], 9), tracker=tracker, toc_key="CHƯƠNG 1: CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH HÓA BÀI TOÁN VIỄN THÁM – MÁY HỌC")

    _add_heading_14(doc, "1. Tổng quan các công trình nghiên cứu liên quan", bookmark=(toc_bm_map["1. Tổng quan các công trình nghiên cứu liên quan"], 10), tracker=tracker, toc_key="1. Tổng quan các công trình nghiên cứu liên quan")
    _add_p(
        doc,
        "Bài toán phân loại lớp phủ và đánh giá cấu trúc rừng đất ngập nước nhiệt đới đòi hỏi phối hợp ba mảng kỹ thuật: tách đặc trưng đa cảm biến, học máy có xét tương quan không gian và kiểm định sai số diện tích. Với dữ liệu dạng bảng có nhiều chiều phổ và kết cấu, Breiman (2001) đề xuất thuật toán Random Forest kết hợp nhiều cây quyết định từ mẫu bootstrap và chọn ngẫu nhiên tập con đặc trưng tại mỗi nút chia để giảm phương sai [3; 5]; Ke và cộng sự (2017) sau đó phát triển LightGBM với hai kỹ thuật GOSS và EFB giúp tăng tốc huấn luyện trên tập mẫu lớn [8; 3146]. Ở hướng phân đoạn ảnh bằng học sâu, Ronneberger, Fischer và Brox (2015) giới thiệu kiến trúc U-Net gồm nhánh mã hóa trích xuất ngữ cảnh đa tỷ lệ và nhánh giải mã nối tắt [17; 234], thường kết hợp cùng khối dư ResNet của He và cộng sự (2016) [7; 770] để giữ sắc nét ranh giới lô rừng và kênh rạch hẹp.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Trong điều kiện nhiều mây vào mùa mưa, ảnh quang học thường khuyết vùng cục bộ nên cần bổ trợ dữ liệu Radar khẩu độ tổng hợp SAR cùng bộ lọc đốm cục bộ của Lee (1980) để làm mịn nền đồng nhất mà vẫn giữ được biên kênh và bìa rừng [10; 165]. Khi chuyển sang khâu đánh giá xác suất và diện tích, Guo và cộng sự (2017) chỉ ra các mạng tích chập thường dự đoán quá tự tin và đề xuất Temperature Scaling để hiệu chuẩn xác suất [6; 1321], còn Olofsson và cộng sự (2014) chuẩn hóa cách ước lượng diện tích hiệu chỉnh kèm khoảng tin cậy 95% từ ma trận sai số có trọng số tỷ lệ lớp [12; 42]. Chuỗi lượng mưa ngày CHIRPS độ phân giải 0,05 độ của Funk và cộng sự (2015) [4; 1] cùng nền tảng điện toán đám mây Google Earth Engine của Gorelick và cộng sự (2017) [5; 18] cung cấp hạ tầng tra cứu khí hậu và ảnh vệ tinh liên tục cho bài toán theo dõi đa năm.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Dù từng phương pháp riêng lẻ đã có nền tảng vững chắc, áp dụng vào VQG Tràm Chim vẫn gặp ba khoảng trống: (1) chưa có quy trình ghép quang học đa mùa và Radar chuyên tách tràm trồng thưa (1B) khỏi cỏ năng hay lúa ma cao; (2) ít công cụ đánh giá song song mật độ liên tục 50×50 m cho cả cây tràm lẫn thảm cỏ ngập nước; và (3) thiếu giao diện WebGIS khép kín cho phép chuyên gia soi màu giả B8-B4-B3, sửa nhãn nhanh và chạy kiểm chứng ngay trên mô hình đang vận hành.",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "2. Cơ sở vật lý viễn thám đa cảm biến tại VQG Tràm Chim", bookmark=(toc_bm_map["2. Cơ sở vật lý viễn thám đa cảm biến tại VQG Tràm Chim"], 11), tracker=tracker, toc_key="2. Cơ sở vật lý viễn thám đa cảm biến tại VQG Tràm Chim")

    _add_heading_14(doc, "2.1. Quang phổ Sentinel-2 L2A, lọc mây và hệ phân loại 4 lớp", bookmark=(toc_bm_map["2.1. Quang phổ Sentinel-2 L2A, lọc mây và hệ phân loại 4 lớp"], 12), tracker=tracker, toc_key="2.1. Quang phổ Sentinel-2 L2A, lọc mây và hệ phân loại 4 lớp")
    _add_p(
        doc,
        "Hệ thống sử dụng ảnh phản xạ bề mặt đa phổ Sentinel-2 Level-2A từ bộ sưu tập `COPERNICUS/S2_SR_HARMONIZED` [22] ở độ phân giải 10 m, chiếu về UTM Zone 48N (`EPSG:32648`). Năm kênh phổ được trích xuất gồm: Xanh lam (`B2`, 490 nm), Xanh lục (`B3`, 560 nm), Đỏ (`B4`, 665 nm), Cận hồng ngoại NIR (`B8`, 842 nm) và Hồng ngoại sóng ngắn SWIR-1 (`B11`, 1610 nm, nội suy lân cận về 10 m). Bước lọc mây giữ các pixel sạch theo lớp `Scene Classification Layer` (`SCL` nhận giá trị `4, 5, 6, 11`), kết hợp ngưỡng điểm sạch từ `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` [24] để gạt bỏ bóng mây mỏng trước khi tính trung vị từng mùa.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Trên giao diện gán nhãn Mini QGIS, ảnh mặc định hiển thị theo tổ hợp màu giả cận hồng ngoại `B8-B4-B3` (R=B8, G=B4, B=B3), cho phép chuyển sang `SWIR` (`B11-B8-B4`) hoặc nhấn giữ phím `R` xem màu thật `RGB` (`B4-B3-B2`). Do nước hấp thụ gần như toàn bộ bức xạ cận hồng ngoại `B8` còn cấu trúc mô xốp của lá xanh phản xạ rất mạnh ở dải này, ảnh `B8-B4-B3` tách khá rõ mặt nước sẫm tối, thảm cỏ ngập nước đỏ tươi mượt và rừng tràm trưởng thành đỏ sẫm có bề mặt sần (chi tiết 4 lớp xem Bảng 2).",
        indent_cm=1.0, tracker=tracker,
    )

    _reg_tbl(
        2,
        "Hệ phân loại 4 lớp phủ chuẩn, mã màu đồng bộ và dấu hiệu giải đoán phổ/SAR",
        ["Mã lớp", "Tên lớp chuẩn", "Mã màu Web/AI", "Dấu hiệu B8-B4-B3 & SWIR", "Đặc trưng vật lý / SAR tiêu biểu"],
        [
            ["1", "Rừng tràm (1A kín + 1B thưa/non)", "#16a34a (Xanh lá)", "Đỏ thẫm sần sùi (B8-B4-B3); xanh đậm (SWIR)", "1A: NDVI_khô > 0,55; 1B: 0,45–0,55 kết hợp VH > -15,8 dB"],
            ["2", "Cỏ ngập nước (Cỏ ống, lúa ma, năng, sen)", "#facc15 (Vàng tươi)", "Đỏ tươi hoặc hồng mượt; xanh non mịn", "NDVI cao theo mùa nhưng tán xạ thân gỗ VH thấp, bề mặt mịn"],
            ["3", "Mặt nước (Kênh, lung ngập)", "#0284c7 (Xanh dương)", "Tối sẫm hoặc xanh đen rõ nét", "MNDWI > -0,02 hoặc tán xạ gương VV < -15,5 dB và BSI < 0,08"],
            ["4", "Đất trống / Đê kênh / Vết cháy", "#9333ea (Tím)", "Xanh lơ sáng, tím nâu hoặc tuyến thẳng", "BSI >= 0,08, NDVI thấp (< 0,25), dạng tuyến bờ bao hoặc nền đất lộ"],
        ],
        [1.4, 3.6, 2.7, 3.8, 4.5],
        center_cols={0},
    )

    _add_heading_14(doc, "2.2. Hệ thống 37 kênh đặc trưng vật lý và bộ lọc tương phản 9×9", bookmark=(toc_bm_map["2.2. Hệ thống 37 kênh đặc trưng vật lý và bộ lọc tương phản 9×9"], 13), tracker=tracker, toc_key="2.2. Hệ thống 37 kênh đặc trưng vật lý và bộ lọc tương phản 9×9")
    _add_p(
        doc,
        "Để giảm phụ thuộc vào độ sáng tuyệt đối giữa các năm quan trắc, mô-đun `ai_worker/worker/physical_features.py` tạo 37 kênh đặc trưng vật lý từ phổ đa mùa (Mùa khô và Mùa lũ), các chỉ số tỷ số chuẩn hóa, thông số tán xạ Radar và ngữ cảnh cục bộ. Sau khi chia phản xạ về miền chuẩn (`B_i / 10000`) với hằng số chống chia 0 `epsilon = 10^-6`, bốn chỉ số cơ sở được tính song song gồm: chỉ số thực vật `NDVI = (B8 - B4) / (B8 + B4 + epsilon)` [18; 129], chỉ số nước `NDWI = (B3 - B8) / (B3 + B8 + epsilon)` [11; 1426], chỉ số nước cải tiến `MNDWI = (B3 - B11) / (B3 + B11 + epsilon)` [19; 3027] nhạy với mặt nước hở hơn nền bùn ẩm, và chỉ số đất trống `BSI = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2) + epsilon)` [15; 41] phản ánh tuyến đê bao và đất lộ.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Đối với bài toán kênh mương hẹp 10–20 m và rìa tán tràm, lớp đặc trưng kết cấu và tương phản cục bộ đóng vai trò quyết định: độ lệch chuẩn 3×3 trên băng cận hồng ngoại `tex_B8 = sqrt(E[B8^2] - E[B8]^2)` phản ánh độ gồ ghề của tán gỗ, trong khi cửa sổ trượt `9×9` (`uniform_filter`, tương đương 90×90 m) lấy phần dư `(B11 - B11_loc9)`, `(MNDWI - MNDWI_loc9)` và `(B4 - B4_loc9)`. Nhờ hiệu số âm tại `B11` và dương tại `MNDWI` so với vùng cỏ xung quanh, các tuyến kênh rộng chỉ 1–2 pixel vẫn nổi bật dù hai bên bờ phủ cỏ dày. Cuối cùng, 6 kênh lõi (`NDVI_dry`, `MNDWI_dry`, `BSI_dry`, `VH_dry/25`, `NDVI_flood`, `MNDWI_flood`) được lấy trung bình thêm ở hai cửa sổ `5×5` và `11×11` để hoàn thiện đủ 37 kênh đầu vào (25 kênh cơ sở, 6 kênh `5×5` và 6 kênh `11×11`).",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "2.3. Tán xạ ngược Radar Sentinel-1 SAR và bộ lọc Refined Lee", bookmark=(toc_bm_map["2.3. Tán xạ ngược Radar Sentinel-1 SAR và bộ lọc Refined Lee"], 14), tracker=tracker, toc_key="2.3. Tán xạ ngược Radar Sentinel-1 SAR và bộ lọc Refined Lee")
    _add_p(
        doc,
        "Vào mùa mưa bão, cảm biến quang học thường bị che khuất, nên hệ thống dùng thêm sóng vi ba băng C (tần số 5,405 GHz) từ Sentinel-1 GRD (`COPERNICUS/S1_GRD`, chế độ `IW`, quỹ đạo `DESCENDING`) [23] có khả năng xuyên mây. Hai kênh phân cực `VV` (đồng phân cực đứng) và `VH` (phân cực chéo) được chuyển sang miền decibel (`dB`) sau khi qua bộ lọc khử nhiễu đốm `Refined Lee 3×3` [10; 165].",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Sự khác biệt về hình học tán xạ giúp tách các cặp lớp dễ nhầm lẫn: mặt nước phẳng phản xạ gương làm tín hiệu `VV` rơi xuống thấp (thường `VV < -15,5 dB` đến `-22 dB`), còn tán cây tràm có thân cành đan xen tạo tán xạ thể tích (volume scattering) giữ mức `VH` cao (`VH > -15,8 dB`). Trong khi đó, cỏ ống hay lúa ma dù có NDVI cao ngang tràm non lại có thân mềm thẳng đứng nên `VH` thấp hơn rõ rệt. Hình 1 minh họa trực tiếp bốn lớp dữ liệu đầu vào trên bản đồ VQG Tràm Chim, và Hình 2 biểu diễn vùng phân tách giữa tràm thưa (1B) với cỏ ngập nước trên không gian `NDVI`–`VH`.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "fig_ch1_multisensor_spatial_split.png", 1, "Đặc trưng đa cảm biến VQG Tràm Chim (EPSG:32648) và phân hoạch khối 1×1 km đệm 250 m chống rò rỉ", width_cm=15.95)
    _reg_fig(assets_dir / "fig_ch1_spectral_signatures_4class.png", 2, "Chữ ký phổ NDVI đa mùa và không gian tách lớp Tràm thưa (1B) bằng Radar Sentinel-1 VH", width_cm=15.95)

    _add_heading_14(doc, "2.4. Phân tích trôi phân bố phổ cùng mùa (Same-season PSI)", bookmark=(toc_bm_map["2.4. Phân tích trôi phân bố phổ cùng mùa (Same-season PSI)"], 15), tracker=tracker, toc_key="2.4. Phân tích trôi phân bố phổ cùng mùa (Same-season PSI)")
    _add_p(
        doc,
        "Do chế độ ngập lũ và khô hạn biến đổi giữa các năm, phân bố phổ của cùng một kỳ mùa vẫn dịch chuyển đáng kể (covariate shift). Để đo mức dịch chuyển này, hệ thống tính chỉ số ổn định quần thể `PSI` (Population Stability Index) cho `NDVI` và `MNDWI` các năm 2022–2024 so với năm tham chiếu 2025. Ngưỡng `PSI >= 0,25` cho thấy phân bố phổ đã lệch mạnh, giải thích vì sao dùng ngưỡng cứng hoặc chuẩn hóa z-score độc lập từng năm dễ làm kết quả mất ổn định giữa năm hạn và năm lũ (Hình 3 và Bảng 3).",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(figs_dir / "fig_ndvi_drift_600dpi.png", 3, "Diễn biến NDVI trung bình theo từng mùa thủy văn tại VQG Tràm Chim (2022–2025)", width_cm=15.95)

    psi_tbl_rows = []
    season_vn = {"dry": "Mùa khô (T1–T3)", "transition": "Chuyển mùa (T4–T6)", "flood": "Mùa lũ (T8–T11)"}
    for pr in psi_rows:
        psi_tbl_rows.append([
            str(pr.get("Year", "")),
            season_vn.get(str(pr.get("Season", "")), str(pr.get("Season", ""))),
            _fmt_vn_float(pr.get("NDVI Mean", 0), 4),
            _fmt_vn_float(pr.get("MNDWI Mean", 0), 4),
            _fmt_vn_float(pr.get("S1 VH (dB)", 0), 2),
            _fmt_vn_float(pr.get("PSI(NDVI)", 0), 4),
            _fmt_vn_float(pr.get("PSI(MNDWI)", 0), 4),
        ])
    _reg_tbl(
        3,
        "Độ trôi phân bố phổ cùng mùa PSI(NDVI) và PSI(MNDWI) giai đoạn 2022–2025",
        ["Năm", "Kỳ mùa", "NDVI TB", "MNDWI TB", "S1 VH (dB)", "PSI(NDVI)", "PSI(MNDWI)"],
        psi_tbl_rows,
        [1.4, 3.6, 2.1, 2.3, 2.2, 2.2, 2.2],
        center_cols={0, 2, 3, 4, 5, 6},
    )
    _add_p(
        doc,
        "Số liệu tại Bảng 3 và Hình 3 ghi nhận rõ tác động khô hạn đầu năm 2024: vào kỳ Chuyển mùa 2024, `MNDWI` trung bình giảm xuống `-0,6706` và `NDVI` hạ còn `0,4320`, kéo `PSI(NDVI)` lên `1,5968` và `PSI(MNDWI)` lên `4,7268`. Vì thế, mô hình ưu tiên dùng các kênh chỉ số vật lý bất biến thang đo kèm hậu xử lý thủy văn và tán xạ gỗ thay cho chuẩn hóa thống kê theo từng năm riêng lẻ.",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "3. Cơ sở toán học mô hình tổ hợp và ước lượng mật độ Sub-pixel", bookmark=(toc_bm_map["3. Cơ sở toán học mô hình tổ hợp và ước lượng mật độ Sub-pixel"], 16), tracker=tracker, toc_key="3. Cơ sở toán học mô hình tổ hợp và ước lượng mật độ Sub-pixel")

    _add_heading_14(doc, "3.1. Khoảng cách tách lớp Jeffries-Matusita và chuẩn hóa 4 lớp", bookmark=(toc_bm_map["3.1. Khoảng cách tách lớp Jeffries-Matusita và chuẩn hóa 4 lớp"], 17), tracker=tracker, toc_key="3.1. Khoảng cách tách lớp Jeffries-Matusita và chuẩn hóa 4 lớp")
    _add_p(
        doc,
        "Khi chia chi tiết 7 lớp (tách riêng Tràm dày, Tràm thưa, Sen súng, Cỏ năng, Lúa ma, Đất trống, Mặt nước), nhiều quần xã thực vật thủy sinh trên pixel 10 m chồng lấn phổ rất nặng. Vào kỳ chuyển mùa và mùa lũ, các bãi sen súng thưa trên nền nước ngập cho phản xạ pha tạp giữa diệp lục lá nổi và nền nước bên dưới, dễ nhầm sang nước đục hoặc cỏ năng ngập một phần.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Để đo định lượng độ tách biệt giữa từng cặp lớp i và j, đề tài dùng khoảng cách Bhattacharyya `B_ij` tính trên vector trung bình và ma trận hiệp phương sai co Ledoit–Wolf [9; 365], từ đó suy ra khoảng cách Jeffries–Matusita `JM_ij = 2 × (1 - exp(-B_ij))` trong đoạn `[0; 2]` theo Richards và Jia (2006) [14; 273]. Trong viễn thám, cặp lớp có `JM >= 1,80` mới tách tốt; gộp về 4 lớp cốt lõi (`1: Rừng tràm`, `2: Cỏ ngập nước`, `3: Mặt nước`, `4: Đất trống / Đê kênh`) giúp ranh giới phân loại ổn định hơn và giảm chuyển đổi giả giữa các mùa.",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "3.2. Phân hoạch khối không gian 1×1 km và hành lang đệm 250 m", bookmark=(toc_bm_map["3.2. Phân hoạch khối không gian 1×1 km và hành lang đệm 250 m"], 18), tracker=tracker, toc_key="3.2. Phân hoạch khối không gian 1×1 km và hành lang đệm 250 m")
    _add_p(
        doc,
        "Các pixel cạnh nhau trên ảnh vệ tinh có tự tương quan không gian cao, nên lấy mẫu ngẫu nhiên toàn cục khiến mô hình học sâu dễ học vẹt vùng lân cận từ tập huấn luyện sang tập kiểm định. Theo nguyên tắc kiểm định dữ liệu không gian của Roberts và cộng sự (2017) [16; 918], toàn bộ lưới `EPSG:32648` được chia theo khối vuông cố định `block_size_m = 1000 m` (Hình 1d) rồi phân chia các fold bằng `StratifiedGroupKFold` sao cho đủ cả 4 lớp. Dọc ranh giới giữa các khối khác tập phân chia, vùng đệm rộng `buffer_m = 250 m` (25 pixel) được gán nhãn bỏ qua `IGNORE_INDEX = 255` để chặn trường cảm nhận của U-Net và cửa sổ ngữ cảnh `11×11` bắc cầu qua biên kiểm định.",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "3.3. Kiến trúc mạng ResNet34-UNet và hiệu chuẩn Temperature Scaling", bookmark=(toc_bm_map["3.3. Kiến trúc mạng ResNet34-UNet và hiệu chuẩn Temperature Scaling"], 19), tracker=tracker, toc_key="3.3. Kiến trúc mạng ResNet34-UNet và hiệu chuẩn Temperature Scaling")
    _add_p(
        doc,
        "Nhánh phân đoạn không gian dùng kiến trúc U-Net [17; 234] với bộ mã hóa `ResNet34` [7; 770] nhận 6 kênh chuẩn hóa theo thống kê tập Train `[B2, B3, B4, B8, B11, NDVI]` và xuất 5 bản đồ logit (nền `0` cùng 4 lớp `1..4`). Do lớp `Mặt nước` (1,41% số pixel tập mẫu) và `Đất trống / Đê kênh` (1,08%) là các đối tượng dạng tuyến rất mảnh, hàm mất mát phối hợp `Weighted Cross-Entropy + Dice Loss` bỏ qua nhãn `255` (`ignore_index = 255`), kèm quá lấy mẫu có trọng số (`oversampled_rare_patches = 68`) cho các patch chứa kênh rạch và bờ đê.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Kết thúc huấn luyện với bộ điều chỉnh tốc độ học `OneCycleLR`, vector logit `z` được hiệu chuẩn theo phương pháp Temperature Scaling của Guo và cộng sự (2017) [6; 1321]: `p = softmax(z / T)`. Tham số tối ưu trên tập Validation đạt `T = 0,7969`, kéo hàm mất mát logarit âm (NLL) từ `0,357221` xuống `0,340908` [6; 1324], giúp xác suất `p_soft` phản ánh sát thực tế khi tính mật độ Sub-pixel và xếp hạng entropy bất đồng.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Số liệu thực tế trong `unet_resnet34.metrics.json` phản ánh rõ sự chênh lệch cỡ mẫu theo diện tích tự nhiên: Rừng tràm có `1.058.166` pixel và Cỏ ngập nước có `724.836` pixel, trong khi Mặt nước chỉ đạt `25.734` pixel (1,41%) và Đất trống / Đê kênh đạt `19.659` pixel (1,08%). Cơ chế tự động phát hiện lệch lớp đã kích hoạt trọng số nghịch đảo có giới hạn trần cùng `68` patch tăng cường lớp hiếm, giữ lại chi tiết mạng kênh rạch mà không làm sai lệch cân bằng lớp tràm và cỏ.",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "3.4. Học máy tổ hợp và công thức mật độ lai Sub-pixel đa cấp", bookmark=(toc_bm_map["3.4. Học máy tổ hợp và công thức mật độ lai Sub-pixel đa cấp"], 20), tracker=tracker, toc_key="3.4. Học máy tổ hợp và công thức mật độ lai Sub-pixel đa cấp")
    _add_p(
        doc,
        "Khi suy luận sản phẩm bản đồ, hệ thống gộp xác suất từ nhánh cây quyết định đa mùa (`0,5 × RandomForest + 0,5 × LightGBM` trên 37 kênh vật lý) và nhánh không gian `U-Net ONNX CUDA` theo công thức `p_ens = 0,65 × p_GBDT + 0,35 × p_UNet`. Khi tổng hợp lên lưới `50×50 m` (`25` pixel `10×10 m`, `0,25 ha/ô`) hoặc `100×100 m` (`100` pixel, `1,00 ha/ô`), độ che phủ hiệu dụng của cả Rừng tràm và Cỏ ngập nước tính theo công thức lai Sub-pixel: `eff_pct = 0,5 × hard_pct + 0,5 × soft_pct`.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Trong công thức trên, `hard_pct` là tỷ lệ phần trăm pixel trong ô được gán nhãn cứng lớp mục tiêu trên tổng pixel hợp lệ thuộc ranh giới AOI, còn `soft_pct` là trung bình xác suất hậu nghiệm `p_ens` của lớp đó trong cùng ô. Các ô nằm rìa có độ phủ trong AOI dưới 25% hoặc rơi vào mức nhiễu (`hard_pct < 8%` và `soft_pct < 20%`) bị loại bỏ. Từ đó, lưới Rừng tràm chia 3 mức (`Thưa < 30%`, `Trung bình 30–60%`, `Dày >= 60%`) và lưới Cỏ ngập nước chia 4 mức (`Rất thấp < 25%`, `Trung bình 25–50%`, `Cao 50–75%`, `Rất cao >= 75%`).",
        indent_cm=1.0, tracker=tracker,
    )

    doc.add_page_break()
    tracker.new_page()

    # --- CHƯƠNG 2 ---
    _add_chapter_header(doc, "CHƯƠNG 2: PHÂN TÍCH THIẾT KẾ HỆ THỐNG VÀ CÀI ĐẶT GIẢI THUẬT", bookmark=(toc_bm_map["CHƯƠNG 2: PHÂN TÍCH THIẾT KẾ HỆ THỐNG VÀ CÀI ĐẶT GIẢI THUẬT"], 21), tracker=tracker, toc_key="CHƯƠNG 2: PHÂN TÍCH THIẾT KẾ HỆ THỐNG VÀ CÀI ĐẶT GIẢI THUẬT")

    _add_heading_14(doc, "1. Phân tích yêu cầu, Use Case và đặc tả dữ liệu WebGIS", bookmark=(toc_bm_map["1. Phân tích yêu cầu, Use Case và đặc tả dữ liệu WebGIS"], 22), tracker=tracker, toc_key="1. Phân tích yêu cầu, Use Case và đặc tả dữ liệu WebGIS")
    _add_p(
        doc,
        "Hệ thống WebGIS phục vụ hai nhóm người dùng chính: cán bộ bảo tồn hoặc nhà nghiên cứu cần theo dõi diện tích rừng, lập bản đồ mật độ 50×50 m và xuất số liệu; cùng chuyên gia GIS cần soi màu giả B8-B4-B3, rà lại các mảng AI còn phân vân và huấn luyện bổ sung cho mô hình. Dữ liệu vệ tinh đầu vào được kết nối với Google Earth Engine [5; 18]. Ba phân hệ nghiệp vụ gồm Phân tích và So sánh biến động, Mini QGIS Học chủ động và Luận văn & Sơ đồ đồng bộ được tóm tắt trong Sơ đồ Use Case (Hình 4), Bảng 4 và Bảng 5.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "fig_se_usecase.png", 4, "Sơ đồ Use Case tổng quát hệ thống WebGIS Giám sát VQG Tràm Chim", width_cm=15.95)

    _reg_tbl(
        4,
        "Đặc tả chi tiết 5 ca sử dụng trọng tâm (UC-01 đến UC-05) của hệ thống WebGIS",
        ["Mã UC", "Tên ca sử dụng", "Tác nhân", "Luồng xử lý chính & Ràng buộc kiểm chứng"],
        [
            ["UC-01", "Phân tích AOI trên GPU & Tính mật độ 50×50 m", "Cán bộ bảo tồn", "Chọn thời gian 2023–2026 + AOI → Kiểm tra hợp lệ hình học → Đẩy Celery GPU → Phát tiến trình WS (20%→72%→85%→100%) → Hiển thị lớp phủ 10 m và mật độ Tràm/Cỏ."],
            ["UC-02", "So sánh biến động 2 kỳ & Điểm nóng mất rừng", "Cán bộ bảo tồn", "Chọn 2 tác vụ SUCCESS (Gốc/Đích) cùng AOI → Tính delta diện tích 4 lớp, delta từng ô 50 m (Tăng/Ổn định/Giảm), ma trận chuyển đổi và cảnh báo nếu khác AOI."],
            ["UC-03", "Gán nhãn Đũa thần & Duyệt 1-Click 30 mảng bất đồng", "Chuyên gia GIS", "Soi B8-B4-B3 (hoặc giữ R soi RGB), click Đũa thần (<30 ms) hoặc bật Duyệt 1-Click top 30 SLIC entropy cao → Bấm phím 1..4 xác nhận → Lưu & Chuẩn hóa chống đè."],
            ["UC-04", "Huấn luyện nóng U-Net/RF & Rollback an toàn", "Chuyên gia GIS", "Ép nhãn thành tile 256×256 → Khóa split='test' (HTTP 403) → Fine-tune trên GPU với progress WebSocket → Nếu tụt chất lượng thì bấm Rollback về checkpoint ổn định."],
            ["UC-05", "Đồng bộ số liệu Luận văn & Xuất Word ĐH Đồng Tháp", "Cán bộ / GVHD", "Tự động cập nhật biểu đồ SVG 4 lớp, bảng LaTeX theo AOI hiện tại, đối chiếu QĐ 1106/QĐ-BNNMT và xuất trực tiếp báo cáo .md hoặc .docx."],
        ],
        [1.5, 3.8, 2.7, 8.0],
        center_cols={0},
    )

    _reg_tbl(
        5,
        "Đặc tả tham số đầu vào và sản phẩm đầu ra của hệ thống WebGIS",
        ["Nhóm thành phần", "Tham số / Đầu vào", "Đầu ra / Định dạng", "Ràng buộc & Kiểm tra hợp lệ"],
        [
            ["Phân tích vùng AOI", "aoi_geojson, start_date, end_date, model_mode, grid_size_m, smooth_contours", "density.geojson, grass_density.geojson, landcover_smooth.geojson, classification.tif, preview PNG", "Chuẩn hóa EPSG:4326 đầu vào, tính toán trên EPSG:32648, kiểm diện tích AOI hợp lệ"],
            ["So sánh 2 kỳ", "base_task_id, target_task_id", "GeoJSON chênh lệch từng ô 50 m, delta lớp phủ 10 m, ma trận chuyển đổi và điểm nóng loss_hotspots", "Bắt buộc 2 tác vụ đã hoàn tất SUCCESS, phát hiện khác AOI để cảnh báo người dùng"],
            ["Mini QGIS & Huấn luyện", "Đa giác/đường nhãn web (class_id 1..4), điểm click Đũa thần/Soi phổ, số epoch train nhanh", "FeatureCollection web_labels.geojson, mask đồng nhất SLIC, trọng số RF/U-Net ONNX phiên bản mới", "Khóa ghi tập Test (HTTP 403), loại rác < 400 m², chống chồng lấn khác lớp, hỗ trợ Undo/Rollback"],
            ["Luận văn & Sơ đồ", "summaryStats vùng hiện tại + chỉ số toàn VQG (anchor_2026_report.json, series CSV)", "Biểu đồ SVG vùng chọn, bảng LaTeX/Markdown .md vùng chọn, bộ 9 hình 600 DPI và báo cáo tổng hợp", "Đồng bộ ngay khi chọn hoặc phân tích xong bất kỳ vùng AOI nào, đối chiếu QĐ 1106/QĐ-BNNMT"],
        ],
        [2.8, 4.4, 4.6, 4.2],
    )

    _add_heading_14(doc, "2. Kiến trúc Docker 5 dịch vụ, CSDL PostGIS và giao thức WebSocket", bookmark=(toc_bm_map["2. Kiến trúc Docker 5 dịch vụ, CSDL PostGIS và giao thức WebSocket"], 23), tracker=tracker, toc_key="2. Kiến trúc Docker 5 dịch vụ, CSDL PostGIS và giao thức WebSocket")
    _add_p(
        doc,
        "Hệ thống được kiến trúc theo mô hình phân tách 3 tầng đóng gói hoàn toàn bằng Docker Compose gồm 5 dịch vụ chạy song song (`frontend`, `fastapi_app`, `redis`, `celery_worker`, `postgres_postgis`) cùng volume dữ liệu dùng chung `/app/data` (Hình 5). Tầng trình diễn `frontend` dùng React 18 + Vite 5 + MapLibre GL JS + Deck.gl thông qua Nginx reverse proxy hỗ trợ cả HTTP lẫn nâng cấp WebSocket `/api/ws/*`. Tầng điều phối `fastapi_app` tiếp nhận yêu cầu RESTful, xác thực hình học AOI bằng Shapely, lưu vết vào PostgreSQL 16 / PostGIS 3.4 và đẩy tác vụ nặng sang hàng đợi Celery/Redis mà không làm nghẽn luồng web.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Cơ sở dữ liệu không gian PostgreSQL 16 + PostGIS 3.4 tổ chức 4 thực thể cốt lõi theo lược đồ ERD (Hình 6, chi tiết kiểu dữ liệu và chỉ mục trong Bảng 6). Bảng `training_labels` lưu thuộc tính `split` kèm cơ chế khóa bảo vệ: bất kỳ yêu cầu ghi/sửa từ WebGIS chạm vào mẫu `split='test'` đều bị từ chối với mã `HTTP 403 Forbidden`, bảo đảm tập kiểm định độc lập không bao giờ bị làm nhiễm trong quá trình học chủ động. Giao thức API và WebSocket thời gian thực (Bảng 7, Hình 7) chuyển tải trực tiếp phần trăm tiến độ (`20% → 72% → 85% → 94% → 100%`) và mất mát từng epoch từ Worker qua kênh Redis Pub/Sub về trình duyệt với độ trễ chỉ 1–16 ms.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "fig_system_architecture.png", 5, "Kiến trúc phân tầng 5 dịch vụ Docker Compose, PostGIS và Google Earth Engine", width_cm=15.95)
    _reg_fig(assets_dir / "fig_se_postgis_erd.png", 6, "Sơ đồ thực thể kết hợp (ERD) cơ sở dữ liệu không gian PostgreSQL 16 và PostGIS 3.4", width_cm=15.95)

    _reg_tbl(
        6,
        "Thiết kế các bảng cơ sở dữ liệu không gian PostgreSQL và PostGIS",
        ["Tên bảng (ORM)", "Các cột khóa và thuộc tính chính", "Kiểu dữ liệu / SRID", "Vai trò lưu trữ"],
        [
            ["aoi_queries (AOIQuery)", "id (UUID PK), geom, start_date, end_date, created_at", "PostGIS GEOMETRY (4326), Date", "Lưu đa giác/đa vùng AOI và khung ngày truy vấn"],
            ["tasks (Task)", "id (UUID PK), aoi_query_id (FK), celery_task_id, status, result_geojson_url, result_tiff_url, summary_stats, error_message", "UUID, JSONB, String(50)", "Theo dõi trạng thái PENDING/RUNNING/SUCCESS/FAILED và thống kê kết quả"],
            ["training_labels (TrainingLabel)", "id (UUID PK), geom, class_id, split, label_source, block_id, confidence", "PostGIS GEOMETRY (4326), Int, Float", "Quản lý mẫu nhãn kèm khóa split='test' chống rò rỉ và nguồn nhãn"],
            ["model_versions (ModelVersion)", "id (UUID PK), version_tag, encoder_name, data_hash, config, metrics, is_active, weights_path", "JSONB, Boolean, Text", "Lưu lịch sử phiên bản trọng số phục vụ Rollback an toàn"],
        ],
        [3.3, 4.9, 3.4, 4.4],
    )

    _reg_tbl(
        7,
        "Đặc tả các nhóm giao diện lập trình RESTful API và WebSocket thời gian thực",
        ["Nhóm API", "Endpoint tiêu biểu", "Phương thức", "Chức năng xử lý chính"],
        [
            ["Hệ thống & AOI", "/api/aoi, /api/system/status, /api/preflight", "GET / POST", "Trả ranh giới chuẩn Tràm Chim, trạng thái GPU GTX 1650/Worker (cache 8s), soi số cảnh GEE"],
            ["Phân tích & Lịch sử", "/api/predict, /api/tasks, /api/tasks/{id}, /api/compare", "GET / POST / DELETE", "Khởi chạy Celery task, đối chiếu 2 kỳ GeoJSON/10 m, tự dọn tác vụ mồ côi sau restart"],
            ["Ảnh vệ tinh 2,5 m", "/api/imagery/index, /api/imagery/ready, /api/imagery/{key}/{kind}/{z}/{x}/{y}.png", "GET / POST", "Phục vụ tile S2/S1 đa năm/mùa và preview WebP nhẹ (~220 KB) cho thanh rèm so sánh"],
            ["Mini QGIS & Nhãn", "/api/labels/magic-wand, /inspect, /suggest-class/{cid}, /disagreement-superpixels, /verify-kit", "GET / POST", "Xử lý Đũa thần < 30 ms, lọc top 30 mảng bất đồng 1-Click, chuẩn hóa 4 lớp bộ 280 điểm"],
            ["Luận văn & WebSocket", "/api/thesis/summary, /api/thesis/reports, /api/thesis/nien-luan.docx, /api/ws/{task_id}", "GET / WS", "Phát tiến trình realtime (72%/85%/94%), xuất bảng/ảnh 600 DPI và file báo cáo Word"],
        ],
        [2.7, 5.1, 2.3, 5.9],
        center_cols={2},
    )
    _reg_fig(assets_dir / "fig_se_sequence_predict.png", 7, "Sơ đồ tuần tự xử lý tác vụ phân tích trên GPU và đồng bộ WebSocket thời gian thực", width_cm=15.95)

    _add_heading_14(doc, "3. Các giải thuật và mô-đun tối ưu hóa trọng tâm", bookmark=(toc_bm_map["3. Các giải thuật và mô-đun tối ưu hóa trọng tâm"], 24), tracker=tracker, toc_key="3. Các giải thuật và mô-đun tối ưu hóa trọng tâm")

    _add_heading_14(doc, "3.1. Tiền xử lý GEE đa mùa, lấp mây bảo toàn và ảnh siêu nét 2,5 m", bookmark=(toc_bm_map["3.1. Tiền xử lý GEE đa mùa, lấp mây bảo toàn và ảnh siêu nét 2,5 m"], 25), tracker=tracker, toc_key="3.1. Tiền xử lý GEE đa mùa, lấp mây bảo toàn và ảnh siêu nét 2,5 m")
    _add_p(
        doc,
        "Mô-đun `ai_worker/worker/gee_pipeline.py` lọc chuỗi ảnh Sentinel-2 L2A theo 3 kỳ mùa chuẩn (Mùa khô T1–T3, Chuyển mùa T4–T6, Mùa lũ T8–T11) và truy xuất qua bộ nhớ đệm cục bộ 2023–2026 (`data/raw/cache/multiyear_manifest.json`, lưới `1580×1100 px`, `10 m`). Khi một kỳ mùa lũ có lỗ mây (`84,2%–93,7%` pixel sạch gốc), hàm `_gap_fill_with_validity` lưu vết mặt nạ quang học sạch nguyên bản `orig_valid` trước khi lấp khuyết từ mùa chuyển tiếp hoặc mùa khô cùng năm; nhờ đó bộ phân loại vẫn biết chính xác pixel nào do quang học trực tiếp cung cấp và pixel nào phải ưu tiên dựa vào tán xạ Radar Sentinel-1 SAR `VV/VH` (Hình 8).",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Song song với suy luận AI, để người dùng soi trực quan ở mức thu phóng cao (`z=15..18`), API `backend/app/api/routes.py` tổng hợp tile ảnh vệ tinh 2,5 m dựa trên kéo giãn dải động thực 2%–98% kết hợp tái lấy mẫu sắc nét `2,5 m/px` từ RAM cache (< 5 ms/tile) và bộ lọc tăng nét tức thời trên WebGIS. Đồng thời, khi người dùng chọn vùng nhỏ để phân tích trực tiếp qua GEE, hàm `expand_context_grid` tự động nới rộng khung bối cảnh tối thiểu `256×256 px` trước khi cắt về ranh giới AOI nhằm tránh nhiễu viền đen cho mạng tích chập U-Net.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "fig_ai_pipeline_2026.png", 8, "Quy trình tổng thể xử lý dữ liệu đa cảm biến, học chủ động và mô hình 4 lớp", width_cm=15.95)

    _add_heading_14(doc, "3.2. Tự sinh hạt giống SLIC đa năm (1A/1B) và tách kênh đê", bookmark=(toc_bm_map["3.2. Tự sinh hạt giống SLIC đa năm (1A/1B) và tách kênh đê"], 26), tracker=tracker, toc_key="3.2. Tự sinh hạt giống SLIC đa năm (1A/1B) và tách kênh đê")
    _add_p(
        doc,
        "Ở bước tạo dữ liệu mẫu tự động (`ai_worker/labeling/color_superpixel_labeler.py`), thuật toán gom cụm siêu điểm ảnh SLIC của Achanta và cộng sự (2012) [2; 2276] chia toàn cảnh thành `30.484` vùng đồng nhất theo màu phổ và khoảng cách không gian. Tiếp theo, hệ thống đối chiếu chuỗi ba năm `2024–2026` để loại `7.278` mảng có biến động bất thường về nhãn bỏ qua `IGNORE_INDEX = 255` và co biên 1 pixel (`10 m`) tránh trộn phổ ở mép tiếp giáp. Riêng lớp `1` (Rừng tràm, áp trần cân bằng `8.000` pixel) được hợp thành từ ba nguồn hạt giống sạch ngoài vùng kiểm định: Nhóm 1A tự động từ SLIC (tràm tán kín gồm `6.735` pixel với `NDVI_dry > 0,55`, `NDVI_flood > 0,52` và độ nhám `tex_B8` cao), Nhóm 1B tự động từ SLIC (tràm non hoặc tràm thưa gồm `880` pixel với `0,45 <= NDVI_dry <= 0,55` kèm tán xạ thân gỗ `VH > -15,8 dB`) và `385` pixel từ vùng mẫu đối chiếu do người dùng khoanh vẽ đã qua bộ lọc xác thực phổ – radar (`NDVI_dry > 0,45` và `VH > -15,8 dB`).",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Để tránh tình trạng diện tích mặt nước bị hụt ở năm 2025 hoặc lòng kênh 10 m bị tô nhầm sang bờ đê đất trống, bộ tạo mẫu bổ sung thêm hạt giống lớp Mặt nước từ bản đồ nước thường xuyên JRC Global Surface Water của Pekel và cộng sự (2016) [13; 418] cùng điều kiện `MNDWI_dry > 0,08` hoặc `VV < -16,0 dB`. Sau khi phân loại, hàm hậu xử lý `refine_water_vs_dike` (trong `ai_worker/worker/inference.py` và `physical_features.py`) rà lại các pixel nhóm Nước/Đê để ưu tiên giữ nhãn `Lớp 3 (Mặt nước)` khi `MNDWI > -0,02` hoặc `VV < -15,5 dB` và `BSI < 0,08`, nhờ vậy mạng kênh rạch nội đồng hiện lên liên tục trên bản đồ.",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "3.3. Suy luận ONNX CUDA gom lô trên GPU và vector hóa Pyogrio", bookmark=(toc_bm_map["3.3. Suy luận ONNX CUDA gom lô trên GPU và vector hóa Pyogrio"], 27), tracker=tracker, toc_key="3.3. Suy luận ONNX CUDA gom lô trên GPU và vector hóa Pyogrio")
    _add_p(
        doc,
        "Khi đưa hệ thống vào thử nghiệm chạy thật toàn VQG Tràm Chim (`1100×1580 px`), quá trình đo kiểm phát hiện thời gian xử lý ban đầu kéo dài tới `61,18 giây` do ba điểm nghẽn nối tiếp: (1) hàm `sliding_window_inference` gửi từng patch `256×256` đơn lẻ lên GPU GTX 1650 nên mức độ sử dụng nhân CUDA chỉ đạt ~`30%`; (2) khâu hậu xử lý `export_smoothed_landcover_geojson` thực thi `geom.buffer(3.0).buffer(-3.0).simplify(2.5)` đơn luồng bằng Python qua hơn `7.300` đa giác và treo ở mốc `90%` tới `52,3 giây`; và (3) việc xuất bảng GeoJSON lưới `50×50 m` (`16.648–24.014` ô) qua Fiona truyền thống tốn thêm gần `5 giây`.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Bản nâng cấp trong `ai_worker/worker/inference.py` giải quyết triệt để cả ba điểm nghẽn thông qua: (a) gom lô suy luận `chunk_size = 8` trên `onnxruntime-gpu` CUDA (xử lý tới `32` tensor 4-view TTA mỗi lượt, đẩy GPU Utilization lên ~`99%` với ~`2,16 GB` VRAM và tự hạ cỡ lô khi VRAM thấp); (b) thay `buffer(+3).buffer(-3)` chậm bằng khép kín hình thái nhị phân trên ma trận (`scipy.ndimage.binary_closing`) và vector hóa hàng loạt qua `shapely.simplify(..., preserve_topology=True)`; và (c) xuất GeoJSON trực tiếp bằng `pyogrio` C++. Nhờ đó tổng thời gian xử lý toàn VQG rút ngắn từ `61,18 giây` xuống chỉ còn `8,60–9,12 giây` (nhanh hơn ~`7×`, chi tiết từng công đoạn ở Bảng 8).",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_tbl(
        8,
        "Phân tích thời gian thực thi từng công đoạn suy luận và xuất bản đồ trước – sau tối ưu",
        ["Công đoạn xử lý", "Trước tối ưu (s)", "Sau tối ưu (s)", "Kỹ thuật tối ưu hóa áp dụng"],
        [
            ["Nạp ảnh đa mùa & Tính 37 kênh vật lý", "1,40 s", "0,95 s", "Bộ đệm GeoTIFF 2023–2026 & lọc Uniform Filter C/SciPy"],
            ["Suy luận U-Net ONNX CUDA (4-view TTA)", "4,85 s (GPU ~30%)", "2,18 s (GPU ~99%)", "Gom lô batch chunk_size = 8 trên GTX 1650 CUDA, auto-fallback VRAM"],
            ["Tính lưới mật độ 50×50 m (Tràm + Cỏ) & Xuất GeoJSON", "4,92 s (Fiona)", "1,85 s (Pyogrio)", "Vector hóa shapely.box & xuất file nhị phân pyogrio C++"],
            ["Làm mượt lớp phủ 10 m & Lưu GeoTIFF/PNG", "50,01 s (treo 90%)", "3,76 s", "Binary closing hình thái trên ma trận + shapely.simplify vector hóa"],
            ["Tổng thời gian toàn VQG Tràm Chim (7.156,56 ha)", "61,18 giây", "8,74 giây (~7× nhanh hơn)", "Phát tiến trình realtime qua WebSocket Redis Pub/Sub"],
        ],
        [4.8, 2.7, 2.8, 5.7],
        center_cols={1, 2},
    )

    _add_heading_14(doc, "3.4. Đũa thần phổ Z-score, duyệt 1-Click 30 mảng và Rollback", bookmark=(toc_bm_map["3.4. Đũa thần phổ Z-score, duyệt 1-Click 30 mảng và Rollback"], 28), tracker=tracker, toc_key="3.4. Đũa thần phổ Z-score, duyệt 1-Click 30 mảng và Rollback")
    _add_p(
        doc,
        "Trong phân hệ Mini QGIS (`backend/app/api/fast_labeling.py`), công cụ Đũa thần phổ `run_fast_magic_wand` lưu sẵn ma trận phổ đa mùa vào bộ nhớ đệm API. Khi người dùng nhấp chuột vào một điểm trên bản đồ, giải thuật tính khoảng cách chuẩn hóa Z-score 6 chiều trong cửa sổ cục bộ quanh tâm click và thực hiện lan truyền vùng (region growing) chỉ trong `26 ms` (< `30 ms`), trả về đa giác đã chuyển tọa độ `EPSG:4326` bám khít ranh giới pixel `10 m` kèm giá trị NDVI trung bình. Đối với các khu vực giao thoa phức tạp giữa tràm non và cỏ cao, `GET /api/labels/disagreement-superpixels` so sánh phân bố xác suất giữa mô hình cây GBDT và mạng U-Net, lọc ra `30` siêu điểm ảnh SLIC có mức entropy/bất đồng cao nhất để chuyên gia xác nhận nhanh chỉ bằng phím `1..4` (`1-Click`), kèm cơ chế ghi lịch sử `ModelVersion` cho phép khôi phục (Rollback) ngay trọng số trước đó nếu phiên fine-tune chưa đạt kỳ vọng.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Ở phía giao diện WebGIS (`frontend/src/components/ControlPanel.jsx`, `DensityMap.jsx`, `useSeasonalImagery.js`), kiến trúc truyền dữ liệu thời gian thực kết hợp bộ nhớ đệm trạng thái 8 giây ở tầng API giúp giảm tải truy vấn GPU lặp lại, đồng thời cơ chế đồng bộ trực tiếp `summaryStats` bảo đảm mọi biểu đồ SVG, bảng LaTeX và tệp gói dữ liệu QGIS (`.zip` gồm `density.geojson`, `grass_density.geojson`, `classification.tif`, mẫu `.qml`) đều phản ánh tức thì đúng phạm vi vùng AOI người dùng vừa chọn mà không phải tải lại trang web.",
        indent_cm=1.0, tracker=tracker,
    )

    doc.add_page_break()
    tracker.new_page()

    # --- CHƯƠNG 3 ---
    _add_chapter_header(doc, "CHƯƠNG 3: KẾT QUẢ THỰC NGHIỆM, ĐÁNH GIÁ SINH THÁI VÀ DEMO WEBGIS", bookmark=(toc_bm_map["CHƯƠNG 3: KẾT QUẢ THỰC NGHIỆM, ĐÁNH GIÁ SINH THÁI VÀ DEMO WEBGIS"], 29), tracker=tracker, toc_key="CHƯƠNG 3: KẾT QUẢ THỰC NGHIỆM, ĐÁNH GIÁ SINH THÁI VÀ DEMO WEBGIS")

    _add_heading_14(doc, "1. Môi trường thực nghiệm và phân bố bộ mẫu chuẩn Mốc 2026", bookmark=(toc_bm_map["1. Môi trường thực nghiệm và phân bố bộ mẫu chuẩn Mốc 2026"], 30), tracker=tracker, toc_key="1. Môi trường thực nghiệm và phân bố bộ mẫu chuẩn Mốc 2026")
    _add_p(
        doc,
        "Toàn bộ thử nghiệm huấn luyện, kiểm định chéo không gian và đo hiệu năng suy luận thực tế được triển khai trên máy trạm GPU cục bộ cấu hình NVIDIA GeForce GTX 1650 (4 GB VRAM, CUDA 13.2, ONNX Runtime GPU 1.32.0, PyTorch 2.15.0) chạy trong cụm 5 container Docker Compose (PostgreSQL 16.4 / PostGIS 3.4, Redis 7.4.12, FastAPI 0.119.1, Celery 5.7.0, React 18.3.1 / Vite 5.4.8 WebGIS). Để không vượt ngưỡng bộ nhớ VRAM 4 GB mà vẫn giữ hội tụ ổn định, mạng `ResNet34-UNet` nhận 6 kênh chuẩn hóa theo thống kê tập Train (`mean = [0,0372; 0,0566; 0,0564; 0,2099; 0,2125; 0,5790]`, `std = [0,0181; 0,0196; 0,0275; 0,0549; 0,0941; 0,1595]`), huấn luyện `10` epoch trên `84` patch (`batch_size = 4`, `accum_steps = 2`, `OneCycleLR`, dừng/lưu tối ưu tại `epoch = 9`).",
        indent_cm=1.0, tracker=tracker,
    )
    seed_s = a26.get("seed_stats", {})
    sc = seed_s.get("seed_counts", {"1": 8000, "2": 8000, "3": 5294, "4": 4413})
    vc = seed_s.get("val_counts", {"1": 360, "2": 325, "3": 157, "4": 170})
    mel_1a = int(seed_s.get("melaleuca_1a_pixels", 6735))
    mel_1b = int(seed_s.get("melaleuca_1b_pixels", 880))
    mel_human = max(0, int(sc.get("1", 8000)) - mel_1a - mel_1b)
    _add_p(
        doc,
        f"Về dữ liệu huấn luyện Mốc chuẩn 2026, bộ tự sinh hạt giống SLIC đa năm (2024–2026) chia cảnh VQG thành {_fmt_vn_int(seed_s.get('n_superpixels', 30484))} siêu điểm ảnh, lọc bỏ {_fmt_vn_int(seed_s.get('multiyear_ignored_segments', 7278))} mảng biến động bất thường về nhãn `255` và giữ lại bộ mẫu huấn luyện cân bằng 4 lớp gồm {_fmt_vn_int(sc.get('1', 8000))} pixel Rừng tràm (trong đó {_fmt_vn_int(mel_1a)} pixel SLIC Nhóm 1A tán kín, {_fmt_vn_int(mel_1b)} pixel SLIC Nhóm 1B tràm non/tràm thưa và {_fmt_vn_int(mel_human)} pixel vùng mẫu đối chiếu con người đã lọc xác thực phổ – radar), {_fmt_vn_int(sc.get('2', 8000))} pixel Cỏ ngập nước, {_fmt_vn_int(sc.get('3', 5294))} pixel Mặt nước và {_fmt_vn_int(sc.get('4', 4413))} pixel Đất trống / Đê kênh. Tập kiểm định độc lập theo khối không gian gồm {_fmt_vn_int(vc.get('1', 360))} Tràm, {_fmt_vn_int(vc.get('2', 325))} Cỏ, {_fmt_vn_int(vc.get('3', 157))} Nước và {_fmt_vn_int(vc.get('4', 170))} Đất/Đê (tổng cộng 1.012 pixel kiểm định phân tách khối hoàn toàn với ngưỡng lọc tràm `melaleuca_threshold = 0,65`).",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "2. Kết quả Ablation, đồng huấn luyện 3 vòng và 4-Fold không gian", bookmark=(toc_bm_map["2. Kết quả Ablation, đồng huấn luyện 3 vòng và 4-Fold không gian"], 31), tracker=tracker, toc_key="2. Kết quả Ablation, đồng huấn luyện 3 vòng và 4-Fold không gian")
    _add_p(
        doc,
        "Kết quả thử nghiệm Ablation đánh giá ảnh hưởng của từng nhóm cảm biến, kỳ mùa và cách gộp lớp được tổng hợp tại Bảng 9 và Hình 9. Khi phân loại đủ 7 lớp chỉ bằng ảnh quang học Sentinel-2 mùa lũ, chỉ số Macro-F1 dừng ở mức `0,2126` (hoặc `0,2387` nếu chỉ dùng Radar S1 mùa lũ và `0,3622` với Sentinel-2 mùa khô). Ghép hai mùa Khô + Lũ cùng Radar S1 đưa Macro-F1 lên `0,4885`; thêm mùa chuyển tiếp và tầng Satellite Embedding nâng lên `0,5315`; mô hình Random Forest ngữ cảnh không gian đạt `0,5773`, cao nhất ở bài toán 7 lớp. Sau khi chuẩn hóa về 4 lớp sinh thái qua đồng huấn luyện SLIC, mức đồng thuận trên tập kiểm định nội bộ đạt `0,8056`, và tăng lên `0,9600` (`OA = 0,9644`) ở Mô hình Mốc chuẩn 2026 trên bộ nhãn đối chiếu SLIC đa năm khi tách hạt giống 1A/1B và bổ sung hậu xử lý kênh đê.",
        indent_cm=1.0, tracker=tracker,
    )

    _reg_tbl(
        9,
        "So sánh Macro-F1 kiểm định qua các tổ hợp mùa, cảm biến và mô hình",
        ["TT", "Cấu hình thực nghiệm / Mô hình", "Số lớp", "Validation Macro-F1", "Ghi chú kỹ thuật"],
        [
            ["1", "Chỉ mùa lũ (Sentinel-2 quang học)", "7 lớp", "0,2126", "Bị ảnh hưởng nặng do mây và ngập nước sâu"],
            ["2", "Chỉ mùa lũ (Radar Sentinel-1 SAR)", "7 lớp", "0,2387", "Xuyên mây nhưng thiếu thông tin màu diệp lục"],
            ["3", "Chỉ mùa khô (Sentinel-2 L2A)", "7 lớp", "0,3622", "Phân tách tốt hơn nhưng còn nhầm cỏ khô và tràm"],
            ["4", "Khô + Lũ (Sentinel-2 + Radar S1)", "7 lớp", "0,4885", "Bổ trợ cấu trúc tán xạ gỗ VH giúp tách thực vật"],
            ["5", "3 mùa + Chỉ số phổ + Satellite Embedding", "7 lớp", "0,5315", "Khai thác toàn bộ chu kỳ thủy văn trong năm"],
            ["6", "Random Forest ngữ cảnh không gian", "7 lớp", "0,5773", "Cao nhất ở cấu hình 7 lớp trước khi hợp nhất lớp"],
            ["7", "Đồng huấn luyện SLIC tự giám sát (U-Net mIoU=0,6289)", "4 lớp", "0,8056", "Bước chuẩn hóa về 4 lớp phủ cốt lõi (1..4)"],
            ["8", "Kiểm định chéo không gian 4-Fold (Mốc chuẩn 2026)", "4 lớp", "0,9579", "Trung bình 4 fold độc lập, Mean OA = 0,9611"],
            ["9", "Mô hình Mốc chuẩn 2026 (Ensemble 1A/1B + 4 lớp)", "4 lớp", "0,9600", "Vòng tối ưu số 2 (OA = 0,9644, IoU Tràm = 0,9591)"],
        ],
        [1.1, 6.4, 1.8, 2.7, 4.0],
        center_cols={0, 2, 3},
    )

    _reg_fig(figs_dir / "fig_ablation_4class_progression_600dpi.png", 9, "Tiến trình cải thiện Macro-F1 qua các tổ hợp mùa, cảm biến S2/S1 và 4 lớp", width_cm=15.95)

    cotrain_fold_rows = []
    for rd in a26.get("rounds", []):
        iou = rd.get("per_class_iou", {}) or rd.get("val_per_class_iou", {})
        cotrain_fold_rows.append([
            f"Co-train Vòng {rd.get('round')}",
            _fmt_vn_float(rd.get("val_macro_f1", 0), 4),
            _fmt_vn_float(rd.get("val_oa", 0), 4),
            _fmt_vn_float(iou.get("Rừng tràm", 0), 4),
            _fmt_vn_float(iou.get("Cỏ ngập nước", 0), 4),
            _fmt_vn_float(iou.get("Mặt nước", 0), 4),
            _fmt_vn_float(iou.get("Đất trống / Đê kênh", 0), 4),
        ])
    folds = a26.get("multi_fold_label_audit", [])
    for fd in folds:
        iou = fd.get("per_class_iou", {})
        cotrain_fold_rows.append([
            f"Spatial Fold {fd.get('fold')}",
            _fmt_vn_float(fd.get("macro_f1", 0), 4),
            _fmt_vn_float(fd.get("oa", 0), 4),
            _fmt_vn_float(iou.get("Rừng tràm", 0), 4),
            _fmt_vn_float(iou.get("Cỏ ngập nước", 0), 4),
            _fmt_vn_float(iou.get("Mặt nước", 0), 4),
            _fmt_vn_float(iou.get("Đất trống / Đê kênh", 0), 4),
        ])
    if folds:
        mean_f1 = sum(float(x["macro_f1"]) for x in folds) / len(folds)
        mean_oa = sum(float(x["oa"]) for x in folds) / len(folds)
        mean_i1 = sum(float(x["per_class_iou"]["Rừng tràm"]) for x in folds) / len(folds)
        mean_i2 = sum(float(x["per_class_iou"]["Cỏ ngập nước"]) for x in folds) / len(folds)
        mean_i3 = sum(float(x["per_class_iou"]["Mặt nước"]) for x in folds) / len(folds)
        mean_i4 = sum(float(x["per_class_iou"]["Đất trống / Đê kênh"]) for x in folds) / len(folds)
        cotrain_fold_rows.append([
            "Trung bình 4-Fold",
            _fmt_vn_float(mean_f1, 4),
            _fmt_vn_float(mean_oa, 4),
            _fmt_vn_float(mean_i1, 4),
            _fmt_vn_float(mean_i2, 4),
            _fmt_vn_float(mean_i3, 4),
            _fmt_vn_float(mean_i4, 4),
        ])

    _reg_tbl(
        10,
        "Kết quả đồng huấn luyện 3 vòng và kiểm định chéo không gian 4-Fold Mốc chuẩn 2026",
        ["Giai đoạn / Fold", "Macro-F1", "OA", "IoU Tràm", "IoU Cỏ", "IoU Nước", "IoU Đất/Đê"],
        cotrain_fold_rows,
        [3.6, 2.0, 1.9, 2.1, 2.1, 2.1, 2.2],
        center_cols={1, 2, 3, 4, 5, 6},
    )

    _reg_fig(figs_dir / "fig_4class_multifold_iou_600dpi.png", 10, "Kết quả kiểm định chéo không gian 4-Fold và IoU từng lớp trên Mô hình Mốc chuẩn 2026", width_cm=15.95)
    _reg_fig(figs_dir / "fig_learning_curve_600dpi.png", 11, "Đường cong học theo cỡ mẫu nhãn đối chiếu (10%–100%, trung bình 3 hạt giống)", width_cm=15.95)

    _add_p(
        doc,
        "Quan sát Bảng 10 và Hình 10 cho thấy trên bộ nhãn đối chiếu SLIC đa năm phân tách khối không gian, vòng đồng huấn luyện số 2 đạt mức đồng thuận nội bộ cao nhất (`val_macro_f1 = 0,9600`, `val_oa = 0,9644`, `IoU Rừng tràm = 0,9591`, `Cỏ ngập nước = 0,9315`, `Mặt nước = 0,9128`, `Đất trống / Đê kênh = 0,8902`), trước khi vòng 3 bắt đầu bão hòa nhẹ tại lớp hiếm (`0,9463`). Trong kiểm định chéo không gian 4-Fold độc lập trên bộ nhãn đối chiếu này, cả 4 fold đều ổn định (`Macro-F1` từ `0,9535` đến `0,9636`, trung bình `0,9579`, `OA` trung bình `0,9611`); đặc biệt nhánh `U-Net` trực tiếp trên WebGIS GPU (trọng số độc lập 6 băng) đạt `best_val_miou = 0,5350` tại epoch 9 với `IoU Rừng tràm = 0,7910` và `Cỏ ngập nước = 0,7645`. Đồng thời, đường cong học theo tỷ lệ kích thước mẫu huấn luyện (Hình 11) chứng minh mô hình hội tụ sớm từ mốc `60%` mẫu (`0,522`) trở lên, cho thấy quy mô tập mẫu hiện tại đã đủ đại diện mà không bị thiếu hụt nghiêm trọng.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Ngoài kiểm định nội bộ, bản đồ từ mô hình được đối chiếu ngoại suy sang năm 2020 và 2021 (`temporal_eval_2020_2021` trong `anchor_2026_report.json`) với dữ liệu chuẩn toàn cầu ESA WorldCover [25] và JRC Global Surface Water [13; 418] mà không huấn luyện lại trên ảnh quá khứ: tỷ lệ đồng thuận tổng thể đạt `74,03%` năm 2020 (`IoU Rừng tràm = 0,6288`) và `78,54%` năm 2021 (`IoU Rừng tràm = 0,6717`). Trên tập điểm kiểm chứng độc lập bên ngoài `gt4_2025`, mô hình đạt `OA = 0,6250` và `Macro-F1 = 0,6222` ở tập `gold_test`, phản ánh độ sai khác thường gặp giữa điểm kiểm định đơn lẻ với pixel pha trộn 10 m tại vùng rìa tràm thưa giao cỏ ngập nước.",
        indent_cm=1.0, tracker=tracker,
    )

    _add_heading_14(doc, "3. Diễn biến không gian 4 lớp theo năm và 12 kỳ mùa (2023–2026)", bookmark=(toc_bm_map["3. Diễn biến không gian 4 lớp theo năm và 12 kỳ mùa (2023–2026)"], 32), tracker=tracker, toc_key="3. Diễn biến không gian 4 lớp theo năm và 12 kỳ mùa (2023–2026)")
    _add_p(
        doc,
        "Chuỗi bản đồ phân bố không gian 4 lớp phủ chuẩn (10 m) giai đoạn 2023–2026 trình bày tại Hình 12 cho thấy bức tranh sinh thái tổng thể ổn định của VQG Tràm Chim: khối rừng tràm tập trung dày đặc tại Phân khu A2 phía Đông và các đai tràm hành lang phía Tây và Tây Nam khu A1, trong khi vùng trũng trung tâm giữ thảm cỏ ngập nước xen kẽ mạng lưới kênh nội đồng và các lung nước.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "fig_map_4class_2023_2026_600dpi.png", 12, "Bản đồ phân bố không gian 4 lớp phủ VQG Tràm Chim giai đoạn 2023–2026", width_cm=15.95)

    _add_p(
        doc,
        "Để quan sát trực tiếp thay đổi lớp phủ theo từng kỳ thủy văn trên đúng ranh giới bảo tồn (cắt bỏ phần ruộng lúa bao quanh với diện tích cố định `7.156,56 ha`), hệ thống xuất đồng bộ 12 bản đồ phân loại 4 lớp (`10 m`) kèm 12 ảnh vệ tinh Sentinel-2 lấp mây sạch cho `Mùa khô (T1–T3)`, `Chuyển mùa (T4–T6)` và `Mùa lũ (T8–T11)` suốt giai đoạn `2023–2026` (Bảng 11, Bảng 12 và 12 thẻ bản đồ phóng to toàn trang từ Hình 13 đến Hình 24). Xếp từng cặp ảnh cắt theo chiều dọc trọn khổ A4 giúp đối chiếu thẳng từng dải kênh, bờ đê tím và vạt tràm non `1B` giữa ảnh Sentinel-2 và kết quả phân loại.",
        indent_cm=1.0, tracker=tracker,
    )

    series_rows = []
    for r in series:
        series_rows.append([
            str(r.get("year", "")),
            _fmt_vn_float(r.get("melaleuca_ha", 0), 2),
            _fmt_vn_float(r.get("grass_ha", 0), 2),
            _fmt_vn_float(r.get("water_ha", 0), 2),
            _fmt_vn_float(r.get("bare_dike_ha", 0), 2),
            _fmt_vn_int(r.get("melaleuca_cells_50m", 0)),
            f"{_fmt_vn_float(r.get('melaleuca_mean_density_pct', 0), 2)}%",
            f"{_fmt_vn_float(r.get('grass_mean_density_pct', 0), 2)}%",
        ])
    _reg_tbl(
        11,
        "Tổng hợp diện tích 4 lớp và mật độ cây rừng, cỏ ngập nước lưới 50×50 m (2023–2026)",
        ["Năm", "Rừng tràm (ha)", "Cỏ ngập nước (ha)", "Mặt nước (ha)", "Đất/Đê (ha)", "Ô Tràm 50 m", "Mật độ Tràm", "Mật độ Cỏ"],
        series_rows,
        [1.3, 2.2, 2.3, 1.9, 1.8, 2.1, 2.2, 2.2],
        center_cols={0, 1, 2, 3, 4, 5, 6, 7},
    )

    seas_rows = []
    for sr in seasonal_stats:
        seas_rows.append([
            str(sr.get("year", "")),
            str(sr.get("season_label", "")),
            f"{_fmt_vn_float(sr.get('s2_orig_valid_pct', 0), 1)}%",
            _fmt_vn_float(sr.get("melaleuca_ha", 0), 2),
            _fmt_vn_float(sr.get("grass_ha", 0), 2),
            _fmt_vn_float(sr.get("water_ha", 0), 2),
            _fmt_vn_float(sr.get("bare_dike_ha", 0), 2),
            _fmt_vn_float(sr.get("total_ha", 0), 2),
        ])
    _reg_tbl(
        12,
        "Biến động diện tích 4 lớp phủ VQG Tràm Chim qua 12 kỳ mùa thủy văn (2023–2026)",
        ["Năm", "Kỳ mùa", "Sạch mây S2", "Rừng tràm (ha)", "Cỏ ngập nước (ha)", "Mặt nước (ha)", "Đất/Đê (ha)", "Tổng (ha)"],
        seas_rows,
        [1.1, 3.1, 1.8, 2.1, 2.3, 1.9, 1.8, 1.9],
        center_cols={0, 2, 3, 4, 5, 6, 7},
    )

    _add_p(
        doc,
        "Kết hợp số liệu chuỗi năm (Bảng 11) và chuỗi 12 kỳ mùa (Bảng 12) cho thấy tính nhất quán sinh thái rất cao của hệ thống: (1) cấu trúc thân gỗ Rừng tràm biến động nhẹ quanh năm trong cùng một năm quan trắc (chỉ tăng nhẹ +0,47% đến +1,13% từ mùa khô sang chuyển mùa và +0,81% đến +3,90% từ mùa khô sang mùa lũ do tán lá phát triển tốt trong mùa mưa lũ), còn xu thế liên năm duy trì ổn định từ `2.624,30 ha` (2023) lên `2.921,75 ha` (2026), trung bình `2.760,04 ha` (`CV = 5,47%`); (2) năm `2023` giữ trữ lượng nước bề mặt cao ngay từ mùa khô (`589,20 ha`), sang chuyển mùa cỏ năng mọc phủ bớt bưng nông còn `424,76 ha` rồi tăng lại `498,24 ha` vào mùa lũ (Hình 13, Hình 14 và Hình 15); (3) năm `2024` chịu tác động khô hạn El Niño đầu năm nên đất khô/nền bùn lộ thiên tăng lên `123,67 ha` vào mùa khô và đạt đỉnh `460,71 ha` trong kỳ chuyển mùa nắng gắt (Hình 16, Hình 17 và Hình 18) trước khi ngập nước trở lại `534,39 ha` ở mùa lũ; và (4) hai năm `2025–2026` ghi nhận quá trình phục hồi rõ nét cả thảm rừng tràm lẫn thủy văn mùa lũ (`532,64 ha` mùa lũ 2025; Hình 19, Hình 20 và Hình 21 cho năm 2025 cùng Hình 22, Hình 23 và Hình 24 cho năm 2026).",
        indent_cm=1.0, tracker=tracker,
    )

    doc.add_page_break()
    tracker.new_page()

    seasonal_card_specs = [
        (2023, "dry", "Năm 2023, Mùa khô T1–T3"),
        (2023, "transition", "Năm 2023, Chuyển mùa T4–T6"),
        (2023, "flood", "Năm 2023, Mùa lũ T8–T11"),
        (2024, "dry", "Năm 2024, Mùa khô T1–T3"),
        (2024, "transition", "Năm 2024, Chuyển mùa T4–T6"),
        (2024, "flood", "Năm 2024, Mùa lũ T8–T11"),
        (2025, "dry", "Năm 2025, Mùa khô T1–T3"),
        (2025, "transition", "Năm 2025, Chuyển mùa T4–T6"),
        (2025, "flood", "Năm 2025, Mùa lũ T8–T11"),
        (2026, "dry", "Năm 2026, Mùa khô T1–T3"),
        (2026, "transition", "Năm 2026, Chuyển mùa T4–T6"),
        (2026, "flood", "Năm 2026, Mùa lũ T8–T11"),
    ]
    for s_idx, (s_yr, s_key, s_desc) in enumerate(seasonal_card_specs, start=13):
        _reg_fig(
            assets_dir / f"fig_season_card_{s_yr}_{s_key}.png",
            s_idx,
            f"Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ phân loại 4 lớp cắt chuẩn ranh giới thật ({s_desc})",
            width_cm=15.95,
        )

    _add_heading_14(doc, "4. Mật độ Rừng tràm, Cỏ ngập nước đa tỷ lệ và theo phân khu A1–A5, A2", bookmark=(toc_bm_map["4. Mật độ Rừng tràm, Cỏ ngập nước đa tỷ lệ và theo phân khu A1–A5, A2"], 33), tracker=tracker, toc_key="4. Mật độ Rừng tràm, Cỏ ngập nước đa tỷ lệ và theo phân khu A1–A5, A2")
    _add_p(
        doc,
        "Ngoài bản đồ phân loại rời rạc 10 m, đề tài tính trực tiếp tỷ lệ độ che phủ lai Sub-pixel cho cả hai đối tượng chính là Rừng tràm (`density.geojson`) và Cỏ ngập nước (`grass_density.geojson`). Trên lưới chuẩn `50×50 m` (Hình 25 và Hình 26), bản đồ chênh lệch `2023 → 2026` cho thấy độ phủ các vành đai tràm mới ở Khối Tây tăng lên rõ rệt, còn mật độ trung bình của thảm cỏ ngập nước tăng đều qua từng năm từ `67,84%` (2023) lên `71,99%` (2024), `72,16%` (2025) và `76,62%` (2026).",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "fig_map_density50m_change_600dpi.png", 25, "Bản đồ mật độ Rừng tràm 50×50 m năm 2026 và biến động không gian 2023–2026", width_cm=15.95)
    _reg_fig(assets_dir / "fig_map_grass_density50m_change_600dpi.png", 26, "Bản đồ mật độ Cỏ ngập nước 50×50 m năm 2026 và biến động không gian 2023–2026", width_cm=15.95)

    grass_map = {int(g["year"]): g for g in (subzone_stats.get("grass_50m_2023_2026") or [])}
    scale_100 = subzone_stats.get("scale_100m_2025", {})
    m100_c = scale_100.get("melaleuca_classes", {})
    g100_c = scale_100.get("grass_classes", {})

    t13_rows = []
    for r in series:
        yr_i = int(r["year"])
        gr_r = grass_map.get(yr_i, {})
        t13_rows.append([
            f"{yr_i} (Lưới 50 m)",
            f"{_fmt_vn_int(r['melaleuca_cells_50m'])} ô ({_fmt_vn_float(r['melaleuca_mean_density_pct'], 2)}%)",
            f"{_fmt_vn_int(r['melaleuca_thua_cells'])} / {_fmt_vn_int(r['melaleuca_trung_binh_cells'])} / {_fmt_vn_int(r['melaleuca_day_cells'])}",
            f"{_fmt_vn_int(gr_r.get('total_cells', r['grass_cells_50m']))} ô ({_fmt_vn_float(gr_r.get('mean_pct', r['grass_mean_density_pct']), 2)}%)",
            f"{_fmt_vn_int(gr_r.get('rat_thap', 0))} / {_fmt_vn_int(gr_r.get('trung_binh', 0))} / {_fmt_vn_int(gr_r.get('cao', 0))} / {_fmt_vn_int(gr_r.get('rat_cao', 0))}",
        ])
    t13_rows.append([
        "2025 (Lưới 100 m)",
        f"{_fmt_vn_int(scale_100.get('melaleuca_cells', 2543))} ô ({_fmt_vn_float(scale_100.get('melaleuca_mean_pct', 49.35), 2)}%)",
        f"{_fmt_vn_int(m100_c.get('Thưa', 1017))} / {_fmt_vn_int(m100_c.get('Trung bình', 498))} / {_fmt_vn_int(m100_c.get('Dày', 1028))}",
        f"{_fmt_vn_int(scale_100.get('grass_cells', 6090))} ô ({_fmt_vn_float(scale_100.get('grass_mean_pct', 77.20), 2)}%)",
        f"{_fmt_vn_int(g100_c.get('Rất thấp', 739))} / {_fmt_vn_int(g100_c.get('Trung bình', 573))} / {_fmt_vn_int(g100_c.get('Cao', 660))} / {_fmt_vn_int(g100_c.get('Rất cao', 4118))}",
    ])

    _reg_tbl(
        13,
        "Phân cấp mật độ Rừng tràm, Cỏ ngập nước 50×50 m (2023–2026) và đối chiếu 100×100 m (2025)",
        ["Kỳ / Tỷ lệ lưới", "Ô Tràm (TB %)", "Thưa / TB / Dày (Tràm)", "Ô Cỏ (TB %)", "Rất thấp / TB / Cao / Rất cao (Cỏ)"],
        t13_rows,
        [2.7, 2.9, 3.4, 2.9, 4.1],
        center_cols={0, 1, 2, 3, 4},
    )

    subz_rows = []
    for sz in (subzone_stats.get("subzones_2023_2026") or []):
        subz_rows.append([
            str(sz.get("year")),
            str(sz.get("zone_name")),
            f"{_fmt_vn_float(sz.get('melaleuca_ha', 0), 2)} ({_fmt_vn_float(sz.get('melaleuca_pct', 0), 2)}%)",
            _fmt_vn_float(sz.get("grass_ha", 0), 2),
            _fmt_vn_float(sz.get("water_ha", 0), 2),
            _fmt_vn_float(sz.get("bare_dike_ha", 0), 2),
            _fmt_vn_float(sz.get("total_ha", 0), 2),
        ])

    _reg_tbl(
        14,
        "Đối chiếu cơ cấu 4 lớp phủ giữa Khối Tây (A1, A3, A4, A5) và Khối Đông (Phân khu A2)",
        ["Năm", "Phân khu địa lý", "Rừng tràm (Tỷ lệ %)", "Cỏ (ha)", "Nước (ha)", "Đất/Đê (ha)", "Tổng (ha)"],
        subz_rows,
        [1.2, 4.1, 3.2, 2.0, 1.8, 1.8, 1.9],
        center_cols={0, 2, 3, 4, 5, 6},
    )

    sz_list = subzone_stats.get("subzones_2023_2026") or []
    west_rows = [s for s in sz_list if s.get("zone_id") == "west"]
    east_rows = [s for s in sz_list if s.get("zone_id") == "east"]
    w23 = next((s for s in west_rows if int(s.get("year", 0)) == 2023), {})
    w26 = next((s for s in west_rows if int(s.get("year", 0)) == 2026), {})
    w_tot_ha = _fmt_vn_float(w26.get("total_ha", 5257.45), 2)
    e_tot_ha = _fmt_vn_float(next((s.get("total_ha", 1899.11) for s in east_rows if int(s.get("year", 0)) == 2026), 1899.11), 2)
    e_pct_min = _fmt_vn_float(min((float(s.get("melaleuca_pct", 75.55)) for s in east_rows), default=75.55), 2)
    e_pct_max = _fmt_vn_float(max((float(s.get("melaleuca_pct", 78.09)) for s in east_rows), default=78.09), 2)
    w_gr_min = _fmt_vn_float(min((float(s.get("grass_ha", 3481.92)) for s in west_rows), default=3481.92), 2)
    w_gr_max = _fmt_vn_float(max((float(s.get("grass_ha", 3899.35)) for s in west_rows), default=3899.35), 2)
    w_mel_gain = _fmt_vn_float(float(w26.get("melaleuca_ha", 1487.03)) - float(w23.get("melaleuca_ha", 1141.35)), 2)
    w_gr_d_min = _fmt_vn_float(min((float(s.get("grass_mean_density_pct", 71.07)) for s in west_rows), default=71.07), 2)
    w_gr_d_max = _fmt_vn_float(max((float(s.get("grass_mean_density_pct", 81.03)) for s in west_rows), default=81.03), 2)
    w_gr_d_26 = _fmt_vn_float(float(w26.get("grass_mean_density_pct", 81.03)), 2)

    _add_p(
        doc,
        f"Thống kê phân cấp mật độ (Bảng 13) cho thấy trên lưới chuẩn `50×50 m`, năm 2026 ghi nhận `11.939` ô Tràm hạng `Dày (>= 60%)` trên tổng `18.482` ô có tràm và `14.298` ô Cỏ hạng `Rất cao (>= 75%)` trên tổng `21.258` ô cỏ. Khi gộp tỷ lệ về lưới `100×100 m` (năm 2025), mật độ Rừng tràm trung bình giảm từ `81,22%` xuống `49,35%` (`2.543` ô) do mỗi ô `1 ha` gộp cả khoảng trống giữa các dải tràm hẹp và đồng cỏ xung quanh, cho thấy lưới `50×50 m` phản ánh sát hơn cấu trúc từng lô rừng. Về mặt phân khu quản lý (Bảng 14), hai khối của Vườn mang đặc trưng sinh thái khác nhau rõ rệt: Khối Đông (`Phân khu A2`, `{e_tot_ha} ha` trên lưới `10 m`) là vùng rừng tràm tập trung với tỷ lệ che phủ duy trì từ `{e_pct_min}%` đến `{e_pct_max}%`, còn Khối Tây (`A1, A3, A4, A5`, `{w_tot_ha} ha` trên lưới `10 m`) chủ yếu là đồng cỏ ngập nước (`{w_gr_min}–{w_gr_max} ha`) cùng diện tích rừng tràm tăng dần từ `{_fmt_vn_float(w23.get('melaleuca_ha', 1141.35), 2)} ha` (`{_fmt_vn_float(w23.get('melaleuca_pct', 21.71), 2)}%`) năm 2023 lên `{_fmt_vn_float(w26.get('melaleuca_ha', 1487.03), 2)} ha` (`{_fmt_vn_float(w26.get('melaleuca_pct', 28.28), 2)}%`) năm 2026.",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        f"Từ chênh lệch phân bố giữa Khối Tây và Khối Đông, các bảng thống kê hỗ trợ trực tiếp cho công tác điều tiết nước bảo tồn tại Vườn: tại Khối Tây (các tiểu khu A1, A3, A4, A5), việc giữ đồng cỏ ngập nước rộng `{w_gr_min}–{w_gr_max} ha` với mật độ cỏ trung bình trên lưới `50×50 m` đạt `{w_gr_d_min}%–{w_gr_d_max}%` (`{w_gr_d_26}%` vào năm 2026, cao hơn mức trung bình toàn Vườn `76,62%` tại Bảng 11) nuôi dưỡng bãi kiếm ăn của sếu đầu đỏ nhưng cần theo dõi tốc độ lấn tán của tràm tái sinh (`+{w_mel_gain} ha` giai đoạn 2023–2026); còn tại Khối Đông (`Phân khu A2`) nơi rừng tràm phủ trên `75%` diện tích, công tác phòng chống cháy cần tập trung theo dõi độ ẩm thực vật và tuyến đê bao trong mùa khô từ tháng 1 đến tháng 4.",
        indent_cm=1.0, tracker=tracker,
    )

    _reg_fig(figs_dir / "fig_anchor2026_series_600dpi.png", 27, "Chuỗi biến động diện tích 4 lớp và mật độ Rừng tràm 50×50 m giai đoạn 2023–2026", width_cm=15.95)
    _reg_fig(figs_dir / "fig_2023_2026_4class_structure_600dpi.png", 28, "Cơ cấu diện tích 4 lớp phủ và phân cấp số ô mật độ lưới 50×50 m (2023–2026)", width_cm=15.95)
    _reg_fig(figs_dir / "fig_2023_2026_chirps_melaleuca_600dpi.png", 29, "Lượng mưa CHIRPS theo năm/mùa lũ và diện tích Rừng tràm, Mặt nước (2023–2026)", width_cm=15.95)

    _add_p(
        doc,
        "Xu hướng biến động liên năm của 4 lớp phủ, cơ cấu ô mật độ và mối liên hệ với lượng mưa CHIRPS [4; 1] được biểu diễn ở Hình 27, Hình 28 và Hình 29. Tổng lượng mưa năm 2025 đạt `1.687,9 mm` giúp độ ẩm thảm thực vật phục hồi sau năm 2024 thiếu nước. Đặt số liệu VQG Tràm Chim năm 2025 (`2.855,21 ha` rừng tràm, tỷ lệ che phủ `39,90%` trên `7.156,56 ha`) cạnh thống kê hiện trạng rừng năm 2025 tại Quyết định `1106/QĐ-BNNMT` ngày 31/3/2026 [1; 1], [20] (Bảng 15, Hình 30), VQG Tràm Chim chiếm khoảng `1,29%` tổng diện tích rừng toàn vùng Đồng bằng sông Cửu Long (`hơn 221.000 ha`) [21] với tỷ lệ che phủ tiệm cận mức bình quân cả nước (`42,03%`).",
        indent_cm=1.0, tracker=tracker,
    )

    _reg_tbl(
        15,
        "Đối chiếu kết quả VQG Tràm Chim năm 2025 với số liệu Quyết định 1106/QĐ-BNNMT",
        ["Chỉ tiêu so sánh", "Toàn quốc 2025 (QĐ 1106) [1; 1], [20]", "Vùng ĐBSCL 2025 [21]", "VQG Tràm Chim 2025 (AI 10 m)"],
        [
            ["Tổng diện tích rừng", "14.971.553 ha (13.924.835 ha tính che phủ)", "Hơn 221.000 ha", "2.855,21 ha (1,29% diện tích rừng ĐBSCL)"],
            ["Rừng tự nhiên / Rừng trồng", "10.079.366 / 4.892.187 ha", "Chủ yếu rừng ngập mặn và tràm", "Rừng tràm đặc dụng ngập nước nội địa"],
            ["Tỷ lệ che phủ rừng (%)", "42,03%", "Gần 5,3% (thấp nhất cả nước)", "39,90% (trên lưới 10 m 7.156,56 ha) / 39,93% (cắt vector WebGIS 7.150,69 ha)"],
        ],
        [3.6, 4.3, 3.6, 4.5],
    )
    _add_p(
        doc,
        "Lưu ý về phạm vi đối chiếu tại Bảng 15: Tỷ lệ che phủ rừng trong Quyết định số 1106/QĐ-BNNMT được tính riêng cho phần diện tích rừng đạt đủ tiêu chí thành rừng theo quy chuẩn kiểm kê lâm nghiệp quốc gia (`13.924.835 ha` trên tổng `14.971.553 ha` diện tích có rừng năm 2025 để đạt `42,03%`). Trong khi đó, Lớp 1 (Rừng tràm) trên bản đồ viễn thám 10 m của đề tài bao gồm cả rừng tràm tán kín (Nhóm 1A) lẫn tràm non, tràm thưa đang phục hồi (Nhóm 1B), nên con số `39,90%` (trên lưới `10 m`) hay `39,93%` (cắt biên vector) là phép so sánh gần đúng về độ phủ sinh thái tầng cây tràm, không đồng nhất trực tiếp 1:1 với diện tích rừng đủ tiêu chí kiểm kê lâm nghiệp.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(figs_dir / "fig_qd1106_comparison_2025_600dpi.png", 30, "Đối chiếu tỷ lệ che phủ rừng năm 2025 theo Quyết định 1106/QĐ-BNNMT và VQG Tràm Chim", width_cm=15.95)

    _add_heading_14(doc, "5. Kiểm thử tự động toàn hệ thống và giới thiệu giao diện demo", bookmark=(toc_bm_map["5. Kiểm thử tự động toàn hệ thống và giới thiệu giao diện demo"], 34), tracker=tracker, toc_key="5. Kiểm thử tự động toàn hệ thống và giới thiệu giao diện demo")
    _add_p(
        doc,
        "Toàn bộ 3 tầng phần mềm đã trải qua quy trình kiểm thử tự động chặt chẽ trước khi nghiệm thu demo (Bảng 16): kiểm thử API và rào chắn `split='test'` đạt `17/17 OK`; kiểm thử đơn vị và chống rò rỉ trong container AI Worker đạt `56/56 Passed`; hiệu năng suy luận toàn VQG trên GPU GTX 1650 ổn định ở mức `8,60–9,12 giây/năm`; và kiểm thử trình duyệt thực tế Playwright E2E ở độ phân giải Retina `2880×1800` xác nhận không phát sinh lỗi console hay HTTP 4xx/5xx.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_tbl(
        16,
        "Kết quả kiểm thử tự động toàn hệ thống và hiệu năng thực thi trên GPU GTX 1650",
        ["Thành phần kiểm thử", "Phương pháp / Lệnh thực thi", "Số ca / Quy mô", "Kết quả xác thực"],
        [
            ["Backend API & AOI Guard", "unittest tests/test_api.py tests/test_aoi_boundary.py -v", "17 test cases", "17/17 OK (0,088 giây), HTTP 403 khóa split='test' đạt"],
            ["AI Worker & Chống rò rỉ", "pytest /app/tests -q (container tramchim_worker)", "56 test cases", "56/56 Passed (114,85 giây), 0 lỗi CRS/leakage/ONNX"],
            ["Phân tích GPU Toàn VQG (50 m)", "POST /api/predict (7.150,69 ha, GTX 1650 onnx_cuda)", "2023, 2024, 2025, 2026", "8,60–9,12 giây/năm (giảm ~7× từ 61,18 giây trước tối ưu)"],
            ["Kiểm thử liên mô-đun WebGIS", "Playwright E2E trên http://localhost:5173 (Retina 2880×1800)", "Toàn bộ 3 tab + 2,5 m + Tour", "0 lỗi console, 0 lỗi HTTP 4xx/5xx, đồng bộ Phân tích → Luận văn"],
        ],
        [3.6, 5.2, 3.1, 4.1],
    )

    _add_p(doc, "Công cụ, thư viện phát triển và các điều khiển tương tác tiêu biểu gồm:", size_pt=13.0, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after_pt=4.0, before_pt=4.0, keep_with_next=True, tracker=tracker)
    _add_bullet(doc, "Ngôn ngữ và thư viện Backend / AI: ", "Python 3.11.18, FastAPI 0.119.1, Celery 5.7.0 kết hợp Redis 7.4.12 Pub/Sub, SQLAlchemy 2.1.10 + GeoAlchemy2 0.21.0 kết nối PostgreSQL 16.4 / PostGIS 3.4, PyTorch 2.15.0 + CUDA 13.2, ONNX Runtime GPU 1.32.0, LightGBM 4.7.0, scikit-learn 1.9.1, Rasterio 1.4.4, GeoPandas 1.2.1, Shapely 2.2.0 và Pyogrio 0.13.0.", tracker=tracker)
    _add_bullet(doc, "Thư viện giao diện WebGIS (Frontend): ", "React 18.3.1 + Vite 5.4.8, MapLibre GL JS 4.7.0 (tích hợp thước tỉ lệ `ScaleControl` đơn vị mét, `NavigationControl`), Deck.gl 9.0.0, đồ họa SVG vector đồng bộ theo AOI, triển khai qua Nginx reverse proxy hỗ trợ WebSocket.", tracker=tracker)
    _add_bullet(doc, "Điều khiển tương tác chuyên sâu: ", "thanh kéo rèm `⇄ Rèm` đối chiếu 2 lớp ảnh trực tiếp; nút giữ `R` xem màu thật RGB tức thì; công cụ vẽ/bắt dính lưới `10 m` trong `useMiniQgisPointer.js`; và hộp thoại phóng to thu gọn biểu đồ 600 DPI.", tracker=tracker)

    _add_p(
        doc,
        "Giao diện hệ thống tập trung quanh bản đồ tương tác toàn màn hình cùng thanh điều khiển bên trái hỗ trợ chuyển nhanh 3 phân hệ nghiệp vụ (thu thập trực tiếp ở độ phân giải Retina 2880×1800). Ngoài chế độ tăng tốc WebGL của MapLibre GL JS và chế độ dựng hình khối 3D qua Deck.gl, hệ thống tích hợp thành phần dự phòng `Fallback2DMap.jsx` tự động tiếp quản khi trình duyệt thiếu ngữ cảnh WebGL và `ErrorBoundary.jsx` nhằm bảo đảm ứng dụng không bị sập trắng trang trước người dùng cuối:",
        indent_cm=1.0, tracker=tracker,
    )
    _add_p(
        doc,
        "Giao diện 1 (Hình 31) là màn hình Phân tích AI mặc định: thanh trạng thái phía trên hiển thị đồng bộ 4 tín hiệu kết nối thực tế (`GEE: Sẵn sàng`, `AI: Ensemble+U-Net 4 lớp (F1 96.0% · U-Net 53.5%)`, `Worker: Online`, `Realtime WS`); phần thân cho phép chọn nhanh mốc năm/mùa 2023–2026, chọn ranh giới Toàn VQG hoặc phân khu, bật lưới 50×50 m và quan sát bản đồ mật độ cùng chú giải 4 lớp phủ lẫn thước tỉ lệ `1 km` ở góc dưới trái vùng bản đồ.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "ui_01_analyze_50m.png", 31, "Giao diện Phân tích AI (trạng thái hệ thống, GPU GTX 1650 và lưới mật độ 50×50 m)", width_cm=15.95)

    _add_p(
        doc,
        "Giao diện 2 (Hình 32) trình bày chế độ bật ảnh vệ tinh siêu nét 2,5 m từ GEE kết hợp mô-đun So sánh biến động 2 kỳ hoàn chỉnh. Khi đối chiếu kỳ gốc `2023-01-01` (`2.624,30 ha`) và kỳ đích `2025-01-01` (`2.855,21 ha`) trên Toàn VQG, bảng điều khiển thống kê chính xác mức biến động Rừng tràm (`+230,91 ha`), biểu đồ chuyển đổi 4 lớp và danh sách lịch sử tác vụ.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "ui_02_gee25m_compare.png", 32, "Giao diện ảnh vệ tinh GEE 2,5 m sắc nét và kết quả So sánh biến động 2 kỳ (2023–2025)", width_cm=15.95)

    _add_p(
        doc,
        "Giao diện 3 (Hình 33) là phân hệ Mini QGIS ngay trên trình duyệt: chuyên gia có thể chuyển dải phổ `B8-B4-B3` sang `SWIR` hoặc nhấn giữ `R` soi RGB thật, kéo thanh rèm so sánh 2 lớp ảnh trực tiếp trên nền toàn Vườn, sử dụng Đũa thần 26 ms hoặc bấm Duyệt mảng AI phân vân (`1-Click`) để xác nhận nhanh bằng phím số `1..4` trước khi train nóng U-Net.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "ui_03_mini_qgis.png", 33, "Giao diện Mini QGIS gắn nhãn màu giả B8-B4-B3 và thanh rèm so sánh trực tiếp", width_cm=15.95)

    _add_p(
        doc,
        "Giao diện 4 (Hình 34) hiển thị tab Luận văn & Sơ đồ đồng bộ tức thì theo vùng AOI đang xem: cung cấp nút tải trực tiếp Báo cáo Niên luận Word `.docx` theo mẫu Trường Đại học Đồng Tháp, xuất báo cáo Markdown và LaTeX vùng chọn, bản đồ cắt chuẩn ranh giới thật và bộ thư viện biểu đồ 600 DPI.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_fig(assets_dir / "ui_04_thesis_live_sync.png", 34, "Giao diện tab Luận văn & Sơ đồ đồng bộ tức thì kèm liên kết tải Báo cáo Word", width_cm=15.95)

    doc.add_page_break()
    tracker.new_page()

    # =========================================================================
    # PHẦN BA: KẾT LUẬN
    # =========================================================================
    _add_part_header(doc, "PHẦN BA: KẾT LUẬN", bookmark=(toc_bm_map["PHẦN BA: KẾT LUẬN"], 35), tracker=tracker, toc_key="PHẦN BA: KẾT LUẬN")

    _add_heading_14(doc, "1. Kết quả đạt được", bookmark=(toc_bm_map["1. Kết quả đạt được"], 36), tracker=tracker, toc_key="1. Kết quả đạt được")
    _add_bullet(doc, "Hoàn chỉnh hệ thống WebGIS + AI chạy GPU ổn định: ", "đóng gói thành công kiến trúc 5 container Docker (React WebGIS, FastAPI + WebSocket, Celery AI Worker CUDA, PostGIS, Redis), đạt thời gian phân tích và xuất bản đồ toàn VQG Tràm Chim (lưới 50×50 m) chỉ 8,60–9,12 giây trên GPU GTX 1650 nhờ gom lô ONNX CUDA và vector hóa Shapely 2 / Pyogrio (nhanh hơn ~7× so với phiên bản ban đầu).", tracker=tracker)
    _add_bullet(doc, "Đạt mức đồng thuận cao với bộ nhãn đối chiếu và kiểm định minh bạch trên dữ liệu độc lập: ", "trên bộ nhãn đối chiếu sinh từ hạt giống SLIC đa năm kết hợp vùng mẫu xác thực phổ (Mốc chuẩn 2026), mô hình phân tách ổn định tràm tán kín 1A, tràm non/tràm thưa 1B và mạng kênh rạch hẹp với mức đồng thuận nội bộ đạt Validation Macro-F1 = 0,9600 (kiểm định chéo không gian 4-Fold trung bình 0,9579). Khi kiểm định độc lập bên ngoài, bản đồ đạt mức đồng thuận không gian 74,03%–78,54% với dữ liệu toàn cầu ESA WorldCover [25] và JRC Global Surface Water [13; 418], đồng thời đạt OA = 0,6250 và Macro-F1 = 0,6222 trên tập điểm kiểm chứng độc lập `gold_test`; qua đó tái tạo chuỗi Rừng tràm 2023–2026 ổn định trong dải 2.624,30–2.921,75 ha (CV = 5,47%) cùng 12 thẻ bản đồ cắt chuẩn theo mùa và đối chiếu gần đúng với Quyết định 1106/QĐ-BNNMT ngày 31/3/2026 [1; 1].", tracker=tracker)
    _add_bullet(doc, "Đánh giá đầy đủ mật độ đa cấp cho cả Rừng tràm lẫn Cỏ ngập nước: ", "công thức lai Sub-pixel 50×50 m và 100×100 m phản ánh chi tiết từng phân khu (Khối Tây A1–A5 và Khối Đông A2), kết hợp phân hệ Mini QGIS (Đũa thần 26 ms, duyệt 1-Click 30 mảng bất đồng) và tab Luận văn xuất thẳng báo cáo Word chuẩn Trường Đại học Đồng Tháp; đạt 17/17 API tests, 56/56 Worker tests và kiểm thử Retina E2E không lỗi.", tracker=tracker)

    _add_heading_14(doc, "2. Hạn chế", bookmark=(toc_bm_map["2. Hạn chế"], 37), tracker=tracker, toc_key="2. Hạn chế")
    _add_bullet(doc, "Chưa có bộ mẫu GPS đo đạc trực tiếp ngoài thực địa tại VQG Tràm Chim: ", "tập đối chiếu hiện tại được dựng từ đồng thuận đa nguồn viễn thám độc lập (`independent_external_consensus`) và rà soát chuyên gia trên ảnh vệ tinh 2,5 m độ phân giải cao, do đó đánh giá xác suất cuối cùng vẫn mang tính kiểm định viễn thám.", tracker=tracker)
    _add_bullet(doc, "Giới hạn độ phân giải gốc 10 m của Sentinel-2: ", "các tuyến bờ đê kênh rất hẹp dưới 5–8 m vẫn chịu hiện tượng trộn phổ tại biên dù đã được cải thiện mạnh qua bộ lọc tương phản `9×9` và hàm `refine_water_vs_dike`.", tracker=tracker)
    _add_bullet(doc, "Giới hạn 4 GB VRAM trên GPU tầm trung GTX 1650: ", "khi tăng kích thước lô suy luận hoặc chạy huấn luyện U-Net nhiều epoch, hệ thống phải giới hạn `chunk_size = 8` khi suy luận và `batch_size = 4` với tích lũy gradient `accum_steps = 2` khi fine-tune để tránh tràn bộ nhớ đồ họa.", tracker=tracker)

    _add_heading_14(doc, "3. Hướng phát triển", bookmark=(toc_bm_map["3. Hướng phát triển"], 38), tracker=tracker, toc_key="3. Hướng phát triển")
    _add_bullet(doc, "Bổ sung khảo sát đo đạc GPS thực địa tại các tiểu khu A1–A5: ", "nạp trực tiếp bộ điểm kiểm chứng thực địa vào bảng `training_labels` với khóa `split='test'` nhằm thực hiện kiểm định Olofsson (2014) [12; 42] độc lập hoàn toàn phục vụ báo cáo bảo tồn chính thức.", tracker=tracker)
    _add_bullet(doc, "Tích hợp ảnh UAV/Drone bay chụp định kỳ tại các điểm nóng: ", "kết hợp ảnh viễn thám 10 m với dữ liệu bay chụp độ phân giải centimet tại các vùng tràm trồng mới và khu vực dễ cháy mùa khô để nhận diện mật độ ở quy mô cá thể cây.", tracker=tracker)
    _add_bullet(doc, "Tự động hóa cảnh báo sớm nguy cơ cháy rừng và khô hạn mùa khô: ", "thiết lập lịch quét định kỳ 5 ngày/lần qua Celery Beat để cảnh báo sớm vùng sụt giảm chỉ số ẩm `NDWI` [11; 1426] và `MNDWI` [19; 3027] bất thường gửi trực tiếp tới cán bộ kiểm lâm Vườn.", tracker=tracker)

    doc.add_page_break()
    tracker.new_page()

    # =========================================================================
    # TÀI LIỆU THAM KHẢO (thuộc Section 3, sắp xếp bảng chữ cái theo G214-G230)
    # =========================================================================
    _add_part_header(doc, "TÀI LIỆU THAM KHẢO", bookmark=(toc_bm_map["TÀI LIỆU THAM KHẢO"], 39), tracker=tracker, toc_key="TÀI LIỆU THAM KHẢO")

    _add_heading_14(doc, "1. Sách, giáo trình và bài báo khoa học", tracker=tracker)

    _add_p(doc, "1.1. Tiếng Việt", size_pt=14.0, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after_pt=4.0, before_pt=4.0, keep_with_next=True, tracker=tracker)
    _add_rich_p(
        doc,
        [
            ("[1] Bộ Nông nghiệp và Môi trường; ", False, False),
            ("Quyết định số 1106/QĐ-BNNMT ngày 31/3/2026 về việc công bố hiện trạng rừng toàn quốc năm 2025", False, True),
            ("; Hà Nội; 2026; trang 1–3.", False, False),
        ],
        tracker=tracker,
    )

    _add_p(doc, "1.2. Tiếng Anh", size_pt=14.0, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after_pt=4.0, before_pt=6.0, keep_with_next=True, tracker=tracker)
    bib_english = [
        ("[2] Achanta, Radhakrishna, Appu Shaji, Kevin Smith, Aurelien Lucchi, Pascal Fua, Sabine Süsstrunk; ", "SLIC Superpixels Compared to State-of-the-Art Superpixel Methods", "; IEEE Transactions on Pattern Analysis and Machine Intelligence, Vol. 34, No. 11; IEEE; 2012; trang 2274–2282."),
        ("[3] Breiman, Leo; ", "Random Forests", "; Machine Learning, Vol. 45, No. 1; Kluwer Academic Publishers; 2001; trang 5–32."),
        ("[4] Funk, Chris, Pete Peterson, Martin Landsfeld, Diego Pedreros, James Verdin, Shraddhanand Shukla, Gregory Husak, James Rowland, Laura Harrison, Andrew Hoell, Joel Michaelsen; ", "The Climate Hazards Infrared Precipitation with Stations: A New Environmental Record for Monitoring Extremes", "; Scientific Data, Vol. 2, Bài 150066; Nature Publishing Group; 2015; trang 1–21."),
        ("[5] Gorelick, Noel, Matt Hancher, Mike Dixon, Simon Ilyushchenko, David Thau, Rebecca Moore; ", "Google Earth Engine: Planetary-scale Geospatial Analysis for Everyone", "; Remote Sensing of Environment, Vol. 202; Elsevier; 2017; trang 18–27."),
        ("[6] Guo, Chuan, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger; ", "On Calibration of Modern Neural Networks", "; Proceedings of the 34th International Conference on Machine Learning (PMLR, Vol. 70); PMLR; 2017; trang 1321–1330."),
        ("[7] He, Kaiming, Xiangyu Zhang, Shaoqing Ren, Jian Sun; ", "Deep Residual Learning for Image Recognition", "; Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR); IEEE; 2016; trang 770–778."),
        ("[8] Ke, Guolin, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, Tie-Yan Liu; ", "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", "; Advances in Neural Information Processing Systems 30 (NIPS 2017); Curran Associates; 2017; trang 3146–3154."),
        ("[9] Ledoit, Olivier, Michael Wolf; ", "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices", "; Journal of Multivariate Analysis, Vol. 88, No. 2; Elsevier; 2004; trang 365–411."),
        ("[10] Lee, Jong-Sen; ", "Digital Image Enhancement and Noise Filtering by Use of Local Statistics", "; IEEE Transactions on Pattern Analysis and Machine Intelligence, Vol. PAMI-2, No. 2; IEEE; 1980; trang 165–168."),
        ("[11] McFeeters, Stuart K.; ", "The Use of the Normalized Difference Water Index (NDWI) in the Delineation of Open Water Features", "; International Journal of Remote Sensing, Vol. 17, No. 7; Taylor & Francis; 1996; trang 1425–1432."),
        ("[12] Olofsson, Pontus, Giles M. Foody, Martin Herold, Stephen V. Stehman, Curtis E. Woodcock, Michael A. Wulder; ", "Good Practices for Estimating Area and Assessing Accuracy of Land Change", "; Remote Sensing of Environment, Vol. 148; Elsevier; 2014; trang 42–57."),
        ("[13] Pekel, Jean-François, Andrew Cottam, Noel Gorelick, Alan S. Belward; ", "High-Resolution Mapping of Global Surface Water and Its Long-Term Changes", "; Nature, Vol. 540, No. 7633; Nature Publishing Group; 2016; trang 418–422."),
        ("[14] Richards, John A., Xiuping Jia; ", "Remote Sensing Digital Image Analysis: An Introduction (4th Edition)", "; Springer-Verlag; 2006; trang 273–276."),
        ("[15] Rikimaru, Atsushi, Parth Sarathi Roy, Shiro Miyatake; ", "Tropical Forest Cover Density Mapping", "; Tropical Ecology, Vol. 43, No. 1; International Society for Tropical Ecology; 2002; trang 39–47."),
        ("[16] Roberts, David R., Volker Bahn, Simone Ciuti, Mark S. Boyce, Jane Elith, Gurutzeta Guillera-Arroita, Severin Hauenstein, José J. Lahoz-Monfort, Boris Schröder, Wilfried Thuiller, David I. Warton, Brendan A. Wintle, Florian Hartig, Carsten F. Dormann; ", "Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure", "; Ecography, Vol. 40, No. 8; Wiley; 2017; trang 913–929."),
        ("[17] Ronneberger, Olaf, Philipp Fischer, Thomas Brox; ", "U-Net: Convolutional Networks for Biomedical Image Segmentation", "; Lecture Notes in Computer Science (MICCAI 2015), Vol. 9351; Springer; 2015; trang 234–241."),
        ("[18] Tucker, Compton J.; ", "Red and Photographic Infrared Linear Combinations for Monitoring Vegetation", "; Remote Sensing of Environment, Vol. 8, No. 2; Elsevier; 1979; trang 127–150."),
        ("[19] Xu, Hanqiu; ", "Modification of Normalised Difference Water Index (NDWI) to Enhance Open Water Features in Remotely Sensed Imagery", "; International Journal of Remote Sensing, Vol. 27, No. 14; Taylor & Francis; 2006; trang 3025–3033."),
    ]
    for p1, p2, p3 in bib_english:
        _add_rich_p(doc, [(p1, False, False), (p2, False, True), (p3, False, False)], tracker=tracker)

    _add_heading_14(doc, "2. Các website tham khảo", tracker=tracker)
    bib_web = [
        "[20] Online truy cập vào ngày 15 tháng 12 năm 2026: https://www.vietnamplus.vn/nam-2025-ca-nuoc-co-hon-1497-trieu-hecta-rung-post1102535.vnp",
        "[21] Online truy cập vào ngày 15 tháng 12 năm 2026: https://danviet.vn/nam-2025-viet-nam-co-gan-15-trieu-ha-rung-ty-le-che-phu-rung-toan-quoc-dat-hon-42-d1414909.html",
        "[22] Online truy cập vào ngày 15 tháng 12 năm 2026: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED",
        "[23] Online truy cập vào ngày 15 tháng 12 năm 2026: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD",
        "[24] Online truy cập vào ngày 15 tháng 12 năm 2026: https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED",
        "[25] Online truy cập vào ngày 15 tháng 12 năm 2026: https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v200",
        "[26] Online truy cập vào ngày 15 tháng 12 năm 2026: https://rsis.ramsar.org/ris/2000",
    ]
    for w_entry in bib_web:
        _add_p(doc, w_entry, indent_cm=0.0, tracker=tracker)

    doc.add_page_break()
    tracker.new_page()

    # =========================================================================
    # GHI CHÚ CÁC THUẬT NGỮ (thuộc Section 3, đánh số trang & bảng số 17)
    # =========================================================================
    _add_part_header(doc, "GHI CHÚ CÁC THUẬT NGỮ", bookmark=(toc_bm_map["GHI CHÚ CÁC THUẬT NGỮ"], 40), tracker=tracker, toc_key="GHI CHÚ CÁC THUẬT NGỮ")
    _add_p(
        doc,
        "Các từ viết tắt và thuật ngữ chuyên ngành viễn thám, GIS và học máy sử dụng trong báo cáo được tổng hợp tại Bảng 17.",
        indent_cm=1.0, tracker=tracker,
    )
    _reg_tbl(
        17,
        "Giải thích các thuật ngữ và ký hiệu viết tắt sử dụng trong báo cáo",
        ["Ký hiệu / Thuật ngữ", "Tên đầy đủ tiếng Anh / Diễn giải tiếng Việt"],
        [
            ["AOI", "Area of Interest: vùng ranh giới khu vực nghiên cứu hoặc vùng phân tích do người dùng chọn"],
            ["BSI", "Bare Soil Index: chỉ số đất trống, đê bao và vết cháy"],
            ["CHIRPS", "Climate Hazards Group InfraRed Precipitation with Station data: dữ liệu lượng mưa ngày toàn cầu"],
            ["CUDA / ONNX", "Compute Unified Device Architecture / Open Neural Network Exchange: nền tảng suy luận tốc độ cao trên GPU"],
            ["EPSG:32648 / 4326", "Hệ tọa độ phẳng UTM múi 48 Bắc (đo m/ha chính xác) / Hệ tọa độ địa lý WGS84 (hiển thị WebGIS)"],
            ["ERD", "Entity-Relationship Diagram: sơ đồ thực thể kết hợp biểu diễn cấu trúc cơ sở dữ liệu quan hệ không gian"],
            ["GEE", "Google Earth Engine: nền tảng điện toán đám mây xử lý dữ liệu viễn thám"],
            ["JM", "Jeffries–Matusita Distance: khoảng cách thống kê đo độ tách biệt giữa các cặp lớp phủ"],
            ["MNDWI / NDVI", "Modified Normalized Difference Water Index / Normalized Difference Vegetation Index"],
            ["NLL / PSI", "Negative Log-Likelihood / Population Stability Index: tổn thất hiệu chuẩn và chỉ số trôi phân bố phổ"],
            ["OA / Macro-F1 / mIoU", "Overall Accuracy / Trung bình điều hòa F1 đều các lớp / Mean Intersection over Union"],
            ["SAR (VV, VH)", "Synthetic Aperture Radar: radar khẩu độ tổng hợp xuyên mây trên Sentinel-1"],
            ["SLIC", "Simple Linear Iterative Clustering: thuật toán gom siêu điểm ảnh đồng nhất theo màu và vị trí"],
            ["TTA", "Test-Time Augmentation: suy luận tổng hợp đa góc xoay/lật để tăng ổn định đường biên"],
        ],
        [4.2, 11.8],
    )

    # =========================================================================
    # SECTION 4: PHỤ LỤC (KHÔNG đánh số trang theo quy định G085)
    # =========================================================================
    s4 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    _set_section_a4(s4, left_cm=3.0, right_cm=2.0, top_cm=2.0, bottom_cm=2.0)
    _set_page_border(s4, False)
    _clear_footer(s4)
    tracker.start_end_matter()

    _add_part_header(doc, "PHỤ LỤC", tracker=tracker)

    _add_heading_14(doc, "1. Hướng dẫn cài đặt và vận hành demo", tracker=tracker)
    _add_p(
        doc,
        "Chương trình được đóng gói sẵn bằng Docker Compose gồm 5 dịch vụ liên kết (`postgres_postgis`, `redis`, `fastapi_app`, `celery_worker`, `frontend`). Phiên bản WebGIS hiện tại mở trực tiếp cho giảng viên hướng dẫn và hội đồng chấm bài kiểm thử mà không yêu cầu đăng nhập tài khoản người dùng; dưới đây là các bước cài đặt và thông số mặc định phục vụ chạy demo cục bộ:",
        indent_cm=1.0, tracker=tracker,
    )
    _add_bullet(doc, "Bước 1 (Chuẩn bị môi trường): ", "Cài đặt Docker Desktop hoặc Docker Engine kèm Compose v2, NVIDIA Container Toolkit (nếu chạy tăng tốc GPU GTX/RTX). Sao chép tệp `.env.example` thành `.env` tại thư mục gốc dự án và đặt tệp khóa Google Earth Engine Service Account tại `secrets/gee-key.json`.", tracker=tracker)
    _add_bullet(doc, "Bước 2 (Cấu hình kết nối PostgreSQL / PostGIS test nội bộ): ", "Theo `.env.example`, tài khoản kiểm thử cơ sở dữ liệu cục bộ là `POSTGRES_USER=tramchim`, `POSTGRES_PASSWORD=tramchim_secret`, `POSTGRES_DB=tramchim_db` (cổng `5432`).", tracker=tracker)
    _add_bullet(doc, "Bước 3 (Khởi chạy hệ thống bằng lệnh nhanh): ", "Mở terminal tại thư mục gốc dự án và chạy `./run.sh up` (hoặc `docker compose up -d --build`). Chờ khoảng 15 giây để PostGIS và Redis đạt trạng thái `healthy`.", tracker=tracker)
    _add_bullet(doc, "Bước 4 (Truy cập và kiểm tra hệ thống): ", "Mở trình duyệt tại địa chỉ `http://localhost:5173` để sử dụng WebGIS (tài liệu API tương tác Swagger mở tại `http://localhost:8001/docs`). Kiểm tra nhanh trạng thái GPU và mô hình bằng lệnh `./run.sh status`.", tracker=tracker)

    _add_heading_14(doc, "2. Giới thiệu một số chức năng tiêu biểu khác của đề tài", tracker=tracker)
    _add_bullet(doc, "Hướng dẫn tương tác E2E từng bước cho người dùng mới: ", "Bấm nút Hướng dẫn E2E ở góc trên bảng điều khiển để hệ thống tự động mở popup chỉ dẫn theo 6 giai đoạn xuyên suốt từ chọn AOI, phân tích 50×50 m, Mini QGIS cho tới xem Luận văn và đối chiếu tối ưu hệ thống (Hình 35).", tracker=tracker)
    _add_bullet(doc, "Bộ kiểm chứng 280 điểm phân tầng 4 lớp (Verify Kit): ", "Tích hợp ngay trong Mini QGIS cho phép bay tới từng điểm tọa độ kiểm chứng, xác nhận hoặc hiệu chỉnh nhãn 4 lớp chỉ bằng một lần bấm phím `1..4`.", tracker=tracker)
    _add_bullet(doc, "Xuất gói dữ liệu chuẩn QGIS (.zip) và bảng LaTeX: ", "Sau khi phân tích hoàn tất, người dùng có thể tải toàn bộ `density.geojson`, `grass_density.geojson`, `classification.tif`, ảnh Sentinel-2 và tệp định dạng màu `.qml` dựng sẵn để mở ngay trong phần mềm QGIS.", tracker=tracker)
    _reg_fig(assets_dir / "ui_05_guided_tour_e2e.png", 35, "Giao diện Hướng dẫn tương tác từng bước E2E dành cho người dùng mới", width_cm=15.95)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    media_td_ctx.cleanup()
    return expected_toc_spec, fig_entries, tbl_entries, tracker.pages


def _extract_exact_pages_from_pdf(
    pdf_path: Path,
    toc_entries: List[Tuple[str, str, float, bool]],
    fig_entries: List[Tuple[str, str]],
    tbl_entries: List[Tuple[str, str]],
) -> Dict[str, str]:
    info_out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m_pages = re.search(r"Pages:\s+(\d+)", info_out)
    n_pages = int(m_pages.group(1)) if m_pages else 0

    page_texts: List[str] = []
    for pno in range(1, n_pages + 1):
        txt = subprocess.check_output(["pdftotext", "-f", str(pno), "-l", str(pno), str(pdf_path), "-"], text=True)
        norm = re.sub(r"\s+", " ", txt).strip()
        page_texts.append(norm)

    content_start_pdf_idx = 0
    for idx, norm in enumerate(page_texts):
        if "PHẦN MỘT: MỞ ĐẦU" in norm and "--- oOo ---" in norm:
            content_start_pdf_idx = idx
            break

    end_matter_pdf_idx = n_pages
    for idx in range(content_start_pdf_idx + 1, n_pages):
        if "GHI CHÚ CÁC THUẬT NGỮ" in page_texts[idx] and "--- oOo ---" in page_texts[idx]:
            end_matter_pdf_idx = idx
            break

    mapping: Dict[str, str] = {}

    def _find_page(needle: str, min_idx: int) -> Tuple[int, str]:
        needle_norm = re.sub(r"\s+", " ", needle).strip()
        for idx in range(min_idx, n_pages):
            if needle_norm in page_texts[idx]:
                if idx >= end_matter_pdf_idx:
                    return idx, "Phụ lục"
                return idx, str(idx - content_start_pdf_idx + 1)
        return min_idx, str(max(1, min_idx - content_start_pdf_idx + 1))

    cursor = content_start_pdf_idx
    for key, _disp, _ind, _b in toc_entries:
        found_idx, label_p = _find_page(key, cursor)
        if key == "PHỤ LỤC":
            label_p = "—"
        else:
            cursor = found_idx
        mapping[f"TOC::{key}"] = label_p

    cursor_f = content_start_pdf_idx
    for fkey, fneedle in fig_entries:
        found_idx, label_p = _find_page(fneedle, cursor_f)
        if found_idx >= end_matter_pdf_idx:
            label_p = "Phụ lục"
        else:
            cursor_f = found_idx
        mapping[f"FIG::{fkey}"] = label_p

    cursor_t = content_start_pdf_idx
    for tkey, tneedle in tbl_entries:
        found_idx, label_p = _find_page(tneedle, cursor_t)
        cursor_t = found_idx
        mapping[f"TBL::{tkey}"] = label_p

    return mapping


def build_nien_luan(out_docx: Path, convert_pdf: bool = True) -> Dict[str, Any]:
    pdf_out = None
    total_pdf_pages = None
    used_pdf_pass = False

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pass1_docx = td_p / "pass1.docx"
        toc_entries, fig_entries, tbl_entries, exact_map = _compile_docx(pass1_docx, toc_pages=None)
        pass1_pdf = td_p / "pass1.pdf"
        subprocess.run(
            ["libreoffice", f"-env:UserInstallation=file://{td_p}/lo_prof", "--headless", "--convert-to", "pdf", str(pass1_docx), "--outdir", str(td_p)],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if pass1_pdf.is_file():
            exact_map = _extract_exact_pages_from_pdf(pass1_pdf, toc_entries, fig_entries, tbl_entries)
            used_pdf_pass = True

    _compile_docx(out_docx, toc_pages=exact_map)

    pkg_copy = ROOT_DIR / "data" / "outputs" / "thesis_package" / out_docx.name
    pkg_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_docx, pkg_copy)

    if convert_pdf and used_pdf_pass:
        subprocess.run(
            ["libreoffice", "--headless", "--convert-to", "pdf", str(out_docx), "--outdir", str(pkg_copy.parent)],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        cand_pdf = pkg_copy.parent / f"{out_docx.stem}.pdf"
        if cand_pdf.is_file():
            pdf_out = cand_pdf
            info = subprocess.check_output(["pdfinfo", str(pdf_out)], text=True)
            m_p = re.search(r"Pages:\s+(\d+)", info)
            total_pdf_pages = int(m_p.group(1)) if m_p else None

    return {
        "docx_path": str(out_docx),
        "pkg_copy_path": str(pkg_copy),
        "pdf_path": str(pdf_out) if pdf_out else None,
        "total_pdf_pages": total_pdf_pages,
        "used_pdf_pass": used_pdf_pass,
        "pageref_auto_update": True,
        "toc_count": len(toc_entries),
        "figure_count": len(fig_entries),
        "table_count": len(tbl_entries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Word (.docx) Báo cáo Niên luận theo chuẩn ĐH Đồng Tháp")
    parser.add_argument(
        "--out",
        default=str(ROOT_DIR / "BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx"),
        help="Output .docx path",
    )
    parser.add_argument("--no-pdf", action="store_true", help="Skip final verification PDF export")
    args = parser.parse_args()
    res = build_nien_luan(Path(args.out), convert_pdf=not args.no_pdf)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
