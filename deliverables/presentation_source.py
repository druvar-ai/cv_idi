"""Reproducible Phase 2 Final Presentation Generator for ACSC502.

Generates `deliverables/final_phase2_presentation.pptx` (21 slides, 16:9 widescreen)
strictly using verified repository artifacts, split manifests, and strict test metrics.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PPTX = REPO_ROOT / "deliverables" / "final_phase2_presentation.pptx"
ASSETS_DIR = REPO_ROOT / "deliverables" / "assets"
SHOTS_DIR = REPO_ROOT / "docs" / "screenshots"
YOLO_RUN_DIR = REPO_ROOT / "runs" / "yolo_bare_pcb" / "yolo11n_e50"

# Color palette — Dark Navy / Charcoal with restrained Cyan/Blue accents
BG_DARK = RGBColor(0x0F, 0x17, 0x2A)       # #0F172A Slate-900
BG_HEADER = RGBColor(0x0B, 0x11, 0x20)     # #0B1120 Deeper navy bar
SURFACE = RGBColor(0x1E, 0x29, 0x3B)       # #1E293B Slate-800
SURFACE_ALT = RGBColor(0x16, 0x20, 0x33)   # #162033 Card variant
BORDER = RGBColor(0x33, 0x41, 0x55)        # #334155 Slate-700

TEXT_PRIMARY = RGBColor(0xF8, 0xFA, 0xFC)  # #F8FAFC
TEXT_MUTED = RGBColor(0xCB, 0xD5, 0xE1)    # #CBD5E1
TEXT_DIM = RGBColor(0x94, 0xA3, 0xB8)      # #94A3B8

CYAN = RGBColor(0x38, 0xBD, 0xF8)          # #38BDF8 Primary accent
BLUE = RGBColor(0x02, 0x84, 0xC7)          # #0284C7 Secondary accent
INDIGO = RGBColor(0x81, 0x8C, 0xF8)        # #818CF8
EMERALD = RGBColor(0x10, 0xB9, 0x81)       # #10B981 Success / PASS
AMBER = RGBColor(0xF5, 0x9E, 0x0B)         # #F59E0B Caution / REVIEW
ROSE = RGBColor(0xF4, 0x3F, 0x5E)          # #F43F5E Critical / FAIL

FONT_NAME = "Calibri"
TOTAL_SLIDES = 21


def set_slide_bg(slide, color: RGBColor = BG_DARK) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def style_run(
    run,
    size: int = 12,
    color: RGBColor = TEXT_PRIMARY,
    bold: bool = False,
    italic: bool = False,
    font_name: str = FONT_NAME,
) -> None:
    run.font.name = font_name
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    size: int = 12,
    color: RGBColor = TEXT_PRIMARY,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin_lr: float = 0.04,
    margin_tb: float = 0.02,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        style_run(r, size=size, color=color, bold=bold, italic=italic)
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: Sequence[Tuple[str, str]],
    size: int = 11,
    lead_color: RGBColor = CYAN,
    body_color: RGBColor = TEXT_MUTED,
    space_after: int = 5,
    bullet_char: str = "• ",
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if bullet_char:
            rb = p.add_run()
            rb.text = bullet_char
            style_run(rb, size=size, color=lead_color, bold=True)
        if lead:
            rl = p.add_run()
            rl.text = lead + (" " if body else "")
            style_run(rl, size=size, color=TEXT_PRIMARY, bold=True)
        if body:
            rt = p.add_run()
            rt.text = body
            style_run(rt, size=size, color=body_color, bold=False)
    return tb


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = SURFACE,
    border_color: RGBColor = BORDER,
    accent_top: Optional[RGBColor] = None,
    border_pt: float = 1.0,
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shp.adjustments[0] = 0.03
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()

    if accent_top is not None:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(left + 0.02),
            Inches(top),
            Inches(width - 0.04),
            Inches(0.045),
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_top
        bar.line.fill.background()
    return shp


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    value: str,
    sub: str = "",
    accent: RGBColor = CYAN,
    value_size: int = 20,
) -> None:
    add_card(slide, left, top, width, height, fill_color=SURFACE, border_color=BORDER, accent_top=accent)
    add_textbox(slide, left + 0.08, top + 0.08, width - 0.16, 0.24, label, size=9, color=TEXT_DIM, bold=True)
    add_textbox(slide, left + 0.08, top + 0.30, width - 0.16, 0.38, value, size=value_size, color=accent, bold=True)
    if sub:
        add_textbox(slide, left + 0.08, top + 0.68, width - 0.16, 0.24, sub, size=8, color=TEXT_MUTED)


def add_picture_fit(
    slide,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_w: float,
    box_h: float,
    caption: Optional[str] = None,
    cap_height: float = 0.24,
    frame_color: Optional[RGBColor] = BORDER,
) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Missing presentation asset: {img_path}")
    img_area_h = box_h - (cap_height if caption else 0.0)
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(box_w / iw, img_area_h / ih)
    draw_w = iw * ratio
    draw_h = ih * ratio
    draw_left = box_left + (box_w - draw_w) / 2.0
    draw_top = box_top + (img_area_h - draw_h) / 2.0

    if frame_color is not None:
        frame = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(box_left),
            Inches(box_top),
            Inches(box_w),
            Inches(box_h),
        )
        frame.fill.solid()
        frame.fill.fore_color.rgb = BG_HEADER
        frame.line.color.rgb = frame_color
        frame.line.width = Pt(0.75)

    slide.shapes.add_picture(str(img_path), Inches(draw_left), Inches(draw_top), Inches(draw_w), Inches(draw_h))
    if caption:
        add_textbox(
            slide,
            box_left + 0.04,
            box_top + img_area_h + 0.01,
            box_w - 0.08,
            cap_height,
            caption,
            size=8,
            color=TEXT_MUTED,
            align=PP_ALIGN.CENTER,
        )


def add_chrome(
    slide,
    slide_num: int,
    section_tag: str,
    title: str,
    subtitle: str,
    notes: str,
) -> None:
    set_slide_bg(slide, BG_DARK)

    # Top header strip
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = BG_HEADER
    hdr.line.fill.background()

    # Left vertical cyan bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.35), Inches(0.16), Inches(0.07), Inches(0.62))
    bar.fill.solid()
    bar.fill.fore_color.rgb = CYAN
    bar.line.fill.background()

    # Thin bottom border under header
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.94), Inches(13.333), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    add_textbox(slide, 0.52, 0.12, 7.5, 0.22, section_tag.upper(), size=9, color=CYAN, bold=True)
    add_textbox(slide, 0.52, 0.30, 11.4, 0.38, title, size=22, color=TEXT_PRIMARY, bold=True)
    add_textbox(slide, 0.52, 0.68, 12.1, 0.24, subtitle, size=10, color=TEXT_DIM)

    # Footer bar + slide number
    fline = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.4), Inches(7.14), Inches(12.533), Inches(0.01))
    fline.fill.solid()
    fline.fill.fore_color.rgb = BORDER
    fline.line.fill.background()

    add_textbox(
        slide,
        0.4,
        7.17,
        9.5,
        0.24,
        "ACSC502 Computer Vision  |  Intelligent PCB Defect Inspection System (Phase 1 + Phase 2)  |  EWIT 2026–27",
        size=8,
        color=TEXT_DIM,
    )
    add_textbox(
        slide,
        11.6,
        7.17,
        1.33,
        0.24,
        f"Slide {slide_num} / {TOTAL_SLIDES}",
        size=8,
        color=TEXT_DIM,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )

    slide.notes_slide.notes_text_frame.text = notes.strip()


def style_chart(
    chart,
    series_colors: Sequence[RGBColor],
    show_legend: bool = True,
    value_format: str = "0.00",
    max_scale: Optional[float] = None,
    min_scale: Optional[float] = None,
    cat_font_size: int = 9,
    val_font_size: int = 9,
    data_label_size: int = 8,
    legend_pos: XL_LEGEND_POSITION = XL_LEGEND_POSITION.TOP,
) -> None:
    chart.has_title = False
    chart.has_legend = show_legend
    if show_legend and chart.legend is not None:
        chart.legend.position = legend_pos
        chart.legend.include_in_layout = False
        chart.legend.font.name = FONT_NAME
        chart.legend.font.size = Pt(9)
        chart.legend.font.color.rgb = TEXT_MUTED

    plot = chart.plots[0]
    try:
        plot.gap_width = 130
        plot.overlap = -18
    except Exception:
        pass
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.font.name = FONT_NAME
    dl.font.size = Pt(data_label_size)
    dl.font.color.rgb = TEXT_PRIMARY
    dl.number_format = value_format
    dl.position = XL_LABEL_POSITION.OUTSIDE_END

    for idx, ser in enumerate(plot.series):
        c = series_colors[idx % len(series_colors)]
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = c
        ser.format.line.fill.background()

    try:
        cat_ax = chart.category_axis
        cat_ax.tick_labels.font.name = FONT_NAME
        cat_ax.tick_labels.font.size = Pt(cat_font_size)
        cat_ax.tick_labels.font.color.rgb = TEXT_MUTED
        cat_ax.format.line.color.rgb = BORDER
    except Exception:
        pass

    try:
        val_ax = chart.value_axis
        val_ax.tick_labels.font.name = FONT_NAME
        val_ax.tick_labels.font.size = Pt(val_font_size)
        val_ax.tick_labels.font.color.rgb = TEXT_DIM
        val_ax.format.line.color.rgb = BORDER
        val_ax.has_major_gridlines = True
        val_ax.major_gridlines.format.line.color.rgb = BORDER
        val_ax.major_gridlines.format.line.width = Pt(0.5)
        if min_scale is not None:
            val_ax.minimum_scale = min_scale
        if max_scale is not None:
            val_ax.maximum_scale = max_scale
    except Exception:
        pass


def add_table_styled(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Optional[Sequence[float]] = None,
    font_size: int = 10,
    highlight_row: Optional[int] = None,
) -> None:
    tbl_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = tbl_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0x0B, 0x25, 0x45)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        style_run(r, size=font_size, color=CYAN, bold=True)

    for r_idx, row in enumerate(rows):
        is_hl = highlight_row is not None and r_idx == highlight_row
        bg = RGBColor(0x13, 0x2E, 0x4A) if is_hl else (SURFACE if r_idx % 2 == 0 else SURFACE_ALT)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            txt_col = TEXT_PRIMARY if (c_idx == 0 or is_hl) else TEXT_MUTED
            style_run(r, size=font_size, color=txt_col, bold=(c_idx == 0 or is_hl))


def add_flow_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    subtitle: str = "",
    accent: RGBColor = CYAN,
    fill: RGBColor = SURFACE,
    title_size: int = 10,
    sub_size: int = 8,
) -> None:
    add_card(slide, left, top, width, height, fill_color=fill, border_color=accent, border_pt=1.2)
    if subtitle:
        add_textbox(slide, left + 0.06, top + 0.05, width - 0.12, height * 0.45, title, size=title_size, color=TEXT_PRIMARY, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, left + 0.06, top + height * 0.46, width - 0.12, height * 0.48, subtitle, size=sub_size, color=TEXT_MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)
    else:
        add_textbox(slide, left + 0.06, top + 0.04, width - 0.12, height - 0.08, title, size=title_size, color=TEXT_PRIMARY, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def add_arrow(slide, left: float, top: float, width: float, height: float, direction: str = "right", color: RGBColor = CYAN) -> None:
    shape_type = {
        "right": MSO_SHAPE.RIGHT_ARROW,
        "down": MSO_SHAPE.DOWN_ARROW,
        "left": MSO_SHAPE.LEFT_ARROW,
        "up": MSO_SHAPE.UP_ARROW,
    }[direction]
    arr = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()


# ---------------------------------------------------------------------------
# Slide Builders (1 .. 21)
# ---------------------------------------------------------------------------

def build_slide_01(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_DARK)

    # Top accent line & subtle right panel
    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = CYAN
    top_bar.line.fill.background()

    # Pill tag
    pill = add_card(slide, 0.6, 0.55, 6.2, 0.34, fill_color=RGBColor(0x0B, 0x25, 0x45), border_color=CYAN, border_pt=1.0)
    add_textbox(slide, 0.65, 0.57, 6.1, 0.30, "ACSC502 COMPUTER VISION  •  FINAL PROJECT EVALUATION (PHASE 1 + PHASE 2)", size=9, color=CYAN, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Main Title
    add_textbox(
        slide, 0.6, 1.08, 7.6, 1.55,
        "Intelligent PCB Defect Inspection System Using Classical and Intelligent Computer Vision",
        size=30, color=TEXT_PRIMARY, bold=True,
    )
    add_textbox(
        slide, 0.6, 2.75, 7.5, 0.72,
        "A Reproducible Multi-Model AOI Platform Integrating Deterministic OpenCV Registration, Supervised YOLO11n Defect Detection, and Normal-Only PatchCore Screening",
        size=13, color=TEXT_MUTED,
    )

    # Academic Metadata & Student Placeholders Card
    add_card(slide, 0.6, 3.65, 7.5, 2.55, fill_color=SURFACE, border_color=BORDER, accent_top=BLUE)
    add_bullets(
        slide, 0.78, 3.80, 7.1, 2.30,
        [
            ("Institution:", "East West Institute of Technology (EWIT), Bengaluru"),
            ("Department & Course:", "AI & ML  |  Computer Vision [ACSC502]  |  Academic Year: 2026–27"),
            ("Presented By (Edit):", "[Student Name 1 — USN]   |   [Student Name 2 — USN]"),
            ("Additional Members:", "[Student Name 3 — USN]   |   [Student Name 4 — USN]  (Update before viva)"),
            ("Repository & Branch:", "github.com/druvar-ai/cv_idi  (Branch: phase2-multi-model)"),
            ("Compute Environment:", "Windows 11 + Ubuntu WSL  |  NVIDIA RTX 4060 Laptop GPU (CUDA)"),
        ],
        size=11, space_after=6,
    )

    # Right preview column
    add_card(slide, 8.45, 0.55, 4.35, 5.65, fill_color=BG_HEADER, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 8.60, 0.68, 4.05, 0.28, "DUAL-DOMAIN INSPECTION OVERVIEW", size=10, color=CYAN, bold=True, align=PP_ALIGN.CENTER)
    add_picture_fit(slide, ASSETS_DIR / "test_yolo11_vis.png", 8.65, 1.02, 3.95, 2.45, "Module A: Bare PCB (DeepPCB + YOLO11n Detection)")
    add_picture_fit(slide, SHOTS_DIR / "pcba_bounding_boxes.png", 8.65, 3.62, 3.95, 2.45, "Module B: Assembled PCBA (Classical SMT Verification)")

    add_textbox(slide, 0.6, 6.50, 11.2, 0.40, "Project Evaluation Scope: Phase 1 Classical CV Baseline + Phase 2 ML/DL Extension + Strict Leakage-Free Benchmarking", size=10, color=TEXT_DIM)
    add_textbox(slide, 11.6, 7.17, 1.33, 0.24, f"Slide 1 / {TOTAL_SLIDES}", size=8, color=TEXT_DIM, bold=True, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = (
        "Welcome to the final Phase 2 evaluation presentation for ACSC502 Computer Vision. "
        "Note to presenter: Update the student names and USNs in the metadata box on Slide 1 before final submission. "
        "This deck covers the complete Phase 1 Classical CV baseline (Bare PCB and PCBA) and its verified Phase 2 extension "
        "using YOLO11n and PatchCore evaluated strictly on a group-disjoint DeepPCB test split (332 pairs)."
    )


def build_slide_02(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 2, "01 • Context & Motivation",
        "Problem Statement: Bare PCB vs. Assembled PCBA Inspection",
        "High-density copper traces and fine-pitch SMD placements make manual optical inspection slow, subjective, and error-prone.",
        "Highlight why bare PCB and assembled PCBA are fundamentally different inspection domains. Bare PCB detects copper pattern flaws on unpopulated boards, whereas PCBA detects physical component presence, translation, and angular orientation defects.",
    )

    # Bare PCB Card
    add_card(slide, 0.45, 1.15, 4.15, 4.45, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.60, 1.28, 3.85, 0.30, "Domain A: Bare PCB Fabrication Defects", size=13, color=CYAN, bold=True)
    add_bullets(
        slide, 0.60, 1.65, 3.85, 2.20,
        [
            ("Copper Deficit Flaws:", "Open circuit breaks, trace edge mouse bites, and internal pin holes disrupt conductivity."),
            ("Copper Excess Flaws:", "Short-circuit bridging, trace spurs, and spurious copper islands risk electrical failure."),
            ("Visual Nature:", "High-contrast 2D binary copper geometry against dielectric substrate; sensitive to micro-scale registration."),
        ],
        size=10, space_after=6,
    )
    add_picture_fit(slide, ASSETS_DIR / "deeppcb_test_gt_sample.png", 0.70, 3.72, 3.65, 1.78, "DeepPCB Sample (640×640, 6 Annotated Classes)")

    # PCBA Card
    add_card(slide, 4.78, 1.15, 4.15, 4.45, fill_color=SURFACE, border_color=BORDER, accent_top=BLUE)
    add_textbox(slide, 4.93, 1.28, 3.85, 0.30, "Domain B: Assembled PCBA Anomalies", size=13, color=BLUE, bold=True)
    add_bullets(
        slide, 4.93, 1.65, 3.85, 2.20,
        [
            ("Placement & Presence:", "Missing SMD components, shifted XY placement beyond pad tolerances, and rotated parts."),
            ("Visual Complexity:", "3D reflections, silkscreen markings, component height shadows, and sparse labeled failure sets."),
            ("Dataset Constraint:", "Separate domain requiring XML nominal coordinates and cross-correlation, not copper subtraction."),
        ],
        size=10, space_after=6,
    )
    add_picture_fit(slide, SHOTS_DIR / "pcba_test.png", 5.03, 3.72, 3.65, 1.78, "PCBA Benchmark Board (60 XML Component ROIs)")

    # Manual Limitations & Need Card
    add_card(slide, 9.10, 1.15, 3.78, 4.45, fill_color=SURFACE_ALT, border_color=ROSE, accent_top=ROSE)
    add_textbox(slide, 9.25, 1.28, 3.48, 0.30, "Why Manual Inspection Fails", size=13, color=ROSE, bold=True)
    add_bullets(
        slide, 9.25, 1.68, 3.48, 3.70,
        [
            ("Inspector Fatigue:", "Human accuracy drops rapidly under repetitive microscopic inspection of dense trace routing."),
            ("Subjectivity:", "Inconsistent PASS/FAIL thresholds across shifts without quantitative overlap or tolerance logging."),
            ("Traceability Gap:", "Manual checks lack per-defect bounding-box provenance, confidence metrics, and audit records."),
            ("Deterministic + AI Need:", "Industry requires repeatable image-based inspection combining interpretable classical rules with learned semantics."),
        ],
        size=10, space_after=8, lead_color=ROSE,
    )

    # Bottom Takeaway Banner
    add_card(slide, 0.45, 5.78, 12.43, 1.15, fill_color=RGBColor(0x0B, 0x25, 0x45), border_color=CYAN)
    add_textbox(
        slide, 0.65, 5.88, 12.0, 0.95,
        "Core Design Principle: Bare PCB copper defect detection and Assembled PCBA placement verification require distinct computer vision representations. "
        "Our system enforces strict domain separation rather than forcing a single model across incompatible visual domains.",
        size=11, color=TEXT_PRIMARY, bold=False, anchor=MSO_ANCHOR.MIDDLE,
    )


def build_slide_03(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 3, "01 • Context & Motivation",
        "Objectives and Project Scope",
        "Progressive two-phase engineering roadmap delivering a reproducible, locally deployable AOI software application.",
        "State both the five core project objectives and the realistic engineering boundaries. Emphasize to evaluators that this is an offline/uploaded image AOI platform rather than live factory hardware automation.",
    )

    # Left: Objectives
    add_card(slide, 0.45, 1.15, 7.35, 5.75, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.65, 1.30, 6.95, 0.30, "Primary Engineering Objectives (Phase 1 + Phase 2)", size=14, color=CYAN, bold=True)

    obj_items = [
        ("1. Classical CV Baseline (Phase 1):", "Build deterministic image validation, ORB/homography alignment, dual-polarity subtraction, CCA defect classification, and SMT NCC/moment checks."),
        ("2. Known Bare PCB Classification (Phase 2):", "Train and benchmark supervised YOLO11 models across all 6 DeepPCB defect classes with strict group-disjoint leakage control."),
        ("3. Normal-Only Anomaly Screening (Phase 2):", "Implement PatchCore memory-bank screening using defect-free training templates to localize unexpected visual anomalies without defect labels."),
        ("4. Hybrid Evidence Correlation & Comparison:", "Integrate Classical CV, YOLO11n, and PatchCore into an auditable PASS/FAIL/REVIEW engine and benchmark Phase 1 vs. Phase 2 fairly."),
        ("5. Unified Integrated Application:", "Preserve all 5 Streamlit pages, SQLite audit persistence, downloadable JSON/CSV/PDF reports, and CPU fallback operation."),
    ]
    y = 1.72
    for title_o, desc_o in obj_items:
        add_card(slide, 0.65, y, 6.95, 0.92, fill_color=SURFACE_ALT, border_color=BORDER)
        add_textbox(slide, 0.80, y + 0.06, 6.65, 0.26, title_o, size=11, color=TEXT_PRIMARY, bold=True)
        add_textbox(slide, 0.80, y + 0.34, 6.65, 0.52, desc_o, size=10, color=TEXT_MUTED)
        y += 1.02

    # Right: Scope Boundary
    add_card(slide, 8.05, 1.15, 4.83, 2.75, fill_color=SURFACE, border_color=EMERALD, accent_top=EMERALD)
    add_textbox(slide, 8.23, 1.28, 4.48, 0.28, "Verified Operational Scope (Implemented)", size=13, color=EMERALD, bold=True)
    add_bullets(
        slide, 8.23, 1.65, 4.48, 2.15,
        [
            ("Uploaded Image Inspection:", "Inspects reference/test bare PCB and PCBA pairs plus curated benchmark datasets locally."),
            ("Offline Inference Ready:", "Local YOLO11n + PatchCore weights load safely with GPU/CPU fallback and SHA-256 checks."),
            ("Auditability:", "Stores every verdict, latency, device, and defect table in SQLite with CSV/JSON/PDF export."),
        ],
        size=10, lead_color=EMERALD, space_after=6,
    )

    add_card(slide, 8.05, 4.10, 4.83, 2.80, fill_color=SURFACE, border_color=AMBER, accent_top=AMBER)
    add_textbox(slide, 8.23, 4.23, 4.48, 0.28, "Explicit Scope Boundaries (Not Claimed)", size=13, color=AMBER, bold=True)
    add_bullets(
        slide, 8.23, 4.60, 4.48, 2.20,
        [
            ("No Live Factory Hardware:", "No live industrial camera capture, PLC triggers, conveyor belts, or robotic reject actuators."),
            ("PCBA DL Deferred:", "Available PCBA benchmark contains only 1 ref + 1 defective board; Classical CV retained."),
            ("Siamese Learning Deferred:", "Insufficient independent component-pair training data to train/validate a Siamese model."),
        ],
        size=10, lead_color=AMBER, space_after=6,
    )


def build_slide_04(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 4, "02 • Literature Review",
        "Literature Survey and Existing Approaches",
        "Verified technical foundations and datasets documented in the repository, contrasting classical and intelligent paradigms.",
        "Only verified works present in repository audits and official references are cited here. Contrast classical reference-based pipelines (brittle under alignment drift) with supervised YOLO11 detection and unsupervised PatchCore anomaly scoring.",
    )

    pillars = [
        (
            "1. Reference-Based & Classical CV",
            "Bradski (2000) — OpenCV Library",
            CYAN,
            [
                ("Methodology:", "Image registration via ORB features + RANSAC homography, CLAHE, Otsu thresholding, image subtraction, and connected-component geometry."),
                ("Strengths:", "Zero training data needed; transparent, deterministic defect masks and physical measurements."),
                ("Gap Addressed:", "Fragile semantic class heuristics under trace/pad shape diversity."),
            ],
        ),
        (
            "2. Supervised Bare PCB Detection",
            "Tang et al. (2019) — DeepPCB (arXiv:1902.06197) + Ultralytics YOLO11",
            BLUE,
            [
                ("Methodology:", "Real-time single-stage object detection predicting bounding boxes and defect probabilities directly from PCB imagery."),
                ("Benchmark Dataset:", "DeepPCB introduces 1,500 annotated template–test pairs (MIT License) across 6 canonical bare PCB classes."),
                ("Gap Addressed:", "High class-aware accuracy at GPU real-time latency (~9.18 ms/board)."),
            ],
        ),
        (
            "3. Unsupervised Anomaly Detection",
            "Roth et al. (CVPR 2022) — PatchCore (arXiv:2106.08265)",
            INDIGO,
            [
                ("Methodology:", "Aggregates mid-level ImageNet CNN patch features across nominal boards, compresses via greedy coreset, and scores k-NN patch distance."),
                ("Key Advantage:", "Trains exclusively on defect-free templates without needing annotated failure examples."),
                ("Scope Note:", "Outputs anomaly scores/heatmaps, not 6-class labels."),
            ],
        ),
        (
            "4. Assembled PCBA Benchmarks",
            "Pradhan (NanoNets, MIT) & Mineo et al. (ICCVW 2023)",
            EMERALD,
            [
                ("NanoNets PCBA Checker:", "Public MIT-licensed high-resolution template vs. defective PCBA board with 60 XML SMD component specifications."),
                ("PCB-SAID (Mineo et al., 2023):", "Few-shot camera SMD inspection dataset; verified as access-restricted upon repository dataset audit."),
                ("Architectural Decision:", "Insufficient independent PCBA boards precludes deep learning; Classical NCC + moments retained."),
            ],
        ),
    ]

    positions = [(0.45, 1.15), (6.75, 1.15), (0.45, 4.10), (6.75, 4.10)]
    for (title_p, cite_p, col, bullets), (lx, ty) in zip(pillars, positions):
        add_card(slide, lx, ty, 6.13, 2.78, fill_color=SURFACE, border_color=BORDER, accent_top=col)
        add_textbox(slide, lx + 0.16, ty + 0.10, 5.81, 0.28, title_p, size=13, color=col, bold=True)
        add_textbox(slide, lx + 0.16, ty + 0.39, 5.81, 0.24, cite_p, size=9, color=TEXT_PRIMARY, italic=True)
        add_bullets(slide, lx + 0.16, ty + 0.70, 5.81, 1.98, bullets, size=10, lead_color=col, space_after=5)


def build_slide_05(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 5, "03 • Dataset Foundation",
        "Dataset Description: DeepPCB Bare PCB Benchmark",
        "1,500 paired 640×640 template–defective images spanning 6 fabrication classes (MIT License).",
        "Explain the DeepPCB reference/template and defective image relationship: each sample has a clean _temp.jpg master layout and a corresponding _test.jpg with synthetic-style binary PCB defects across 6 classes. Note MIT attribution to Tang et al. (2019).",
    )

    # Left Metadata Cards
    add_card(slide, 0.45, 1.15, 3.85, 5.75, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 1.28, 3.50, 0.28, "DeepPCB Dataset Specification", size=13, color=CYAN, bold=True)
    add_bullets(
        slide, 0.62, 1.65, 3.50, 5.10,
        [
            ("Source:", "github.com/tangsanli5201/DeepPCB (Tang et al., 2019, arXiv:1902.06197)."),
            ("License:", "MIT License — free use and redistribution with copyright notice preserved."),
            ("Corpus Scale:", "1,500 pairs (3,000 images), 640 × 640 px RGB binary-pattern board crops, 10,013 total boxes."),
            ("Image Pairing:", "Each sample provides defect-free template (*_temp.jpg) + defective board (*_test.jpg) + axis-aligned [x1,y1,x2,y2,cls] labels."),
            ("Defect Taxonomy (0–5):", "0: open, 1: short, 2: mouse_bite, 3: spur, 4: pin_hole, 5: spurious_copper."),
            ("Class Balance:", "Well-balanced across 6 classes (~313 to ~447 GT instances per class in strict test split)."),
        ],
        size=10, space_after=7,
    )

    # Middle Chart: Strict Test Split Ground-Truth Class Counts
    add_card(slide, 4.48, 1.15, 4.35, 5.75, fill_color=SURFACE, border_color=BORDER, accent_top=BLUE)
    add_textbox(slide, 4.65, 1.28, 4.00, 0.28, "Strict Test Class Distribution (332 Pairs)", size=12, color=BLUE, bold=True)
    add_textbox(slide, 4.65, 1.54, 4.00, 0.22, "Total = 2,095 verified ground-truth bounding boxes", size=9, color=TEXT_DIM)

    chart_data = CategoryChartData()
    chart_data.categories = ["open", "mouse_bite", "pin_hole", "short", "spurious_cp", "spur"]
    chart_data.add_series("GT Boxes (Strict Test)", (447, 376, 325, 318, 316, 313))
    cframe = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(4.56), Inches(1.85), Inches(4.18), Inches(4.90), chart_data
    )
    style_chart(cframe.chart, [CYAN], show_legend=False, value_format="0", max_scale=520, min_scale=0, cat_font_size=8)

    # Right Genuine Samples
    add_card(slide, 9.00, 1.15, 3.88, 5.75, fill_color=SURFACE, border_color=BORDER, accent_top=EMERALD)
    add_textbox(slide, 9.16, 1.28, 3.56, 0.28, "Genuine Template vs. Test Pair", size=12, color=EMERALD, bold=True)
    add_picture_fit(slide, ASSETS_DIR / "deeppcb_template_sample.png", 9.18, 1.65, 3.52, 2.45, "Template (*_temp.jpg): Nominal Copper Traces")
    add_picture_fit(slide, ASSETS_DIR / "deeppcb_test_gt_sample.png", 9.18, 4.25, 3.52, 2.50, "Defective (*_test.jpg): Board 90100009 (13 GT Boxes)")


def build_slide_06(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 6, "04 • Phase 1 Classical Baseline",
        "Phase 1: Classical Computer Vision Architecture",
        "Deterministic, two-domain modular AOI pipeline preserved intact alongside Phase 2 models.",
        "Walk through each stage of the preserved Phase 1 system: input validation (50 MB limit, 32–8192 px, contrast >= 8.0), filtering/CLAHE/Otsu preprocessing, domain routing into Module A vs Module B, geometric classification, PASS/FAIL/REVIEW rules, and SQLite/PDF reporting.",
    )

    # Top Stage Row (Shared Front-End)
    add_flow_box(slide, 0.45, 1.25, 2.75, 1.15, "1. Image Acquisition & Validator", "RGB/Grayscale ingest, 32–8192 px\nContrast std >= 8.0", CYAN)
    add_arrow(slide, 3.28, 1.68, 0.35, 0.28)
    add_flow_box(slide, 3.70, 1.25, 3.15, 1.15, "2. Preprocessing Subsystem", "Gaussian 5×5 (σ=1.0), Median 3×3\nCLAHE Contrast, Otsu Binarization", CYAN)
    add_arrow(slide, 6.93, 1.68, 0.35, 0.28)
    add_flow_box(slide, 7.35, 1.25, 2.45, 1.15, "3. Domain Router", "Bare PCB (Module A)\nvs. Assembled PCBA (Module B)", BLUE)
    add_arrow(slide, 9.88, 1.68, 0.35, 0.28)
    add_flow_box(slide, 10.30, 1.25, 2.58, 1.15, "4. Unified Decision Engine", "PASS / FAIL / REVIEW Rules\n+ Registration Sanity Check", EMERALD)

    # Two Parallel Branches (Module A & Module B)
    add_card(slide, 0.45, 2.70, 6.05, 3.05, fill_color=SURFACE, border_color=CYAN, accent_top=CYAN)
    add_textbox(slide, 0.62, 2.84, 5.70, 0.28, "Module A — Bare PCB Classical Pipeline (Preserved)", size=13, color=CYAN, bold=True)
    add_bullets(
        slide, 0.62, 3.20, 5.70, 2.40,
        [
            ("ORB + RANSAC Alignment:", "1,500 ORB keypoints + Lowe ratio 0.75 + RANSAC homography."),
            ("Dual-Polarity Subtraction:", "Deficit (Ref − Test) vs. Excess (Test − Ref) polarities."),
            ("8-Connectivity CCA:", "Area >= 12 px filtering, bounding boxes, contour extraction."),
            ("Geometric Feature Taxonomy:", "Elongation, fill ratio, solidity, endpoints -> 6 DeepPCB classes."),
        ],
        size=10, space_after=6,
    )

    add_card(slide, 6.83, 2.70, 6.05, 3.05, fill_color=SURFACE, border_color=BLUE, accent_top=BLUE)
    add_textbox(slide, 7.00, 2.84, 5.70, 0.28, "Module B — Assembled PCBA Pipeline (Preserved)", size=13, color=BLUE, bold=True)
    add_bullets(
        slide, 7.00, 3.20, 5.70, 2.40,
        [
            ("Macro Homography Alignment:", "Full-board ORB/RANSAC warp aligning high-res PCBA images."),
            ("XML Nominal ROI Extraction:", "Reads 60 expected component bounding boxes per board."),
            ("Normalized Cross-Correlation:", "Searches ±24 px window for peak correlation & XY shift vector."),
            ("Central Moments Orientation:", "Computes principal axis Δθ via mu_20, mu_02, mu_11 moments."),
        ],
        size=10, space_after=6, lead_color=BLUE,
    )

    # Bottom Output Layer
    add_flow_box(slide, 0.45, 5.95, 3.95, 0.98, "5a. Annotated Visualization", "Class boxes, contours, dual-polarity diff maps", INDIGO)
    add_arrow(slide, 4.48, 6.30, 0.30, 0.25)
    add_flow_box(slide, 4.85, 5.95, 3.95, 0.98, "5b. SQLite Inspection History", "Timestamp, board ID, verdict, latency, defects JSON", INDIGO)
    add_arrow(slide, 8.88, 6.30, 0.30, 0.25)
    add_flow_box(slide, 9.25, 5.95, 3.63, 0.98, "5c. Automated Exports", "ReportLab PDF + CSV + Structured JSON", INDIGO)


def build_slide_07(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 7, "04 • Phase 1 Classical Baseline",
        "Phase 1 Bare PCB Inspection: Differential & Morphological CV",
        "ORB-RANSAC registration followed by dual-polarity subtraction, Canny/contour filtering, and rule-based classification.",
        "Highlight the genuine intermediate visual outputs captured from docs/screenshots/. Explain how deficit polarity maps to open/mouse_bite/pin_hole while excess polarity maps to short/spur/spurious_copper.",
    )

    add_card(slide, 0.45, 1.15, 5.15, 5.75, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 1.28, 4.80, 0.30, "Stage-by-Stage Classical Pipeline", size=13, color=CYAN, bold=True)
    add_bullets(
        slide, 0.62, 1.65, 4.80, 5.10,
        [
            ("1. ORB-RANSAC Registration:", "Aligns test image to template; rejects poor warps (inlier ratio < 0.40 or alignment error > 25 px -> REVIEW)."),
            ("2. Dual-Polarity Subtraction:", "Separately thresholds Reference−Test (copper missing: Blue) and Test−Reference (copper excess: Red) after morphological cleaning."),
            ("3. Canny & Contours:", "Extracts 8-connected components >= 12 px and outer geometric contours with bounding boxes."),
            ("4. Topological Defect Logic:", "Classifies Deficit blobs into open / mouse_bite / pin_hole and Excess blobs into short / spur / spurious_copper using morphological bridge/edge touches."),
            ("5. Legacy Phase 1 Check:", "On 25 curated pairs (group00041, Win OpenCV 5.0.0.93): Localization F1 = 0.8241 (separate legacy protocol)."),
        ],
        size=10, space_after=7,
    )

    # 2x2 Genuine Intermediate Grid
    add_picture_fit(slide, SHOTS_DIR / "bare_pcb_reference.png", 5.82, 1.15, 3.45, 2.78, "1. Reference Template (*_temp)")
    add_picture_fit(slide, SHOTS_DIR / "bare_pcb_aligned.png", 9.42, 1.15, 3.45, 2.78, "2. ORB-RANSAC Aligned Test Image")
    add_picture_fit(slide, SHOTS_DIR / "bare_pcb_difference.png", 5.82, 4.08, 3.45, 2.82, "3. Dual-Polarity Diff (Red=Excess, Blue=Deficit)")
    add_picture_fit(slide, SHOTS_DIR / "bare_pcb_bounding_boxes.png", 9.42, 4.08, 3.45, 2.82, "4. Classified Defect Bounding Boxes")


def build_slide_08(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 8, "04 • Phase 1 Classical Baseline",
        "Phase 1 Assembled PCBA Inspection (Module B)",
        "XML-guided SMT component verification using Homography, Normalized Cross-Correlation, and Central Moments.",
        "Be strictly accurate about supported PCBA anomaly classes: Missing, Shifted, and Rotated components only. Never claim solder-bridge or burn detection. Cite the 60-component legacy PCBA evaluation result (F1=0.6429, 9 TP, 41 TN, 5 FP, 5 FN).",
    )

    add_card(slide, 0.45, 1.15, 4.85, 5.75, fill_color=SURFACE, border_color=BORDER, accent_top=BLUE)
    add_textbox(slide, 0.62, 1.28, 4.50, 0.30, "Implemented SMT Verification Method", size=13, color=BLUE, bold=True)
    add_bullets(
        slide, 0.62, 1.65, 4.50, 3.25,
        [
            ("Board Alignment & ROI Crop:", "Global homography warp followed by cropping each nominal component bounding box defined in XML annotations (60 parts)."),
            ("Normalized Cross-Correlation:", "TM_CCOEFF_NORMED search within ±24 px neighborhood measures component visual presence and translation displacement (Δx, Δy)."),
            ("Orientation via Central Moments:", "Computes principal axis angle θ = 0.5 · atan2(2μ₁₁, μ₂₀ − μ₀₂) comparing template vs. test ROI."),
            ("Supported Anomalies:", "Detects Missing (low NCC score), Shifted (euclidean shift > tolerance), and Rotated (Δθ > threshold) parts."),
        ],
        size=10, space_after=6, lead_color=BLUE,
    )

    # Scope clarification box
    add_card(slide, 0.62, 5.05, 4.50, 1.68, fill_color=SURFACE_ALT, border_color=AMBER)
    add_textbox(slide, 0.75, 5.13, 4.25, 0.24, "PCBA Benchmark & Scope Note", size=10, color=AMBER, bold=True)
    add_textbox(
        slide, 0.75, 5.40, 4.25, 1.25,
        "Legacy 60-part check (1 ref vs. 1 defective PCBA): TP=9, TN=41, FP=5, FN=5 (F1=0.6429). "
        "System does NOT claim reliable solder-bridge or surface-burn detection on PCBA.",
        size=9, color=TEXT_MUTED,
    )

    add_picture_fit(slide, SHOTS_DIR / "pcba_bounding_boxes.png", 5.50, 1.15, 7.38, 3.30, "Detected SMT Anomalies (Red=Missing 53_ac, Orange=Shifted, Magenta=Rotated, Green=Nominal)")
    add_picture_fit(slide, SHOTS_DIR / "pcba_difference_heatmap.png", 5.50, 4.58, 7.38, 2.32, "Photometric Difference Heatmap Highlighting Displaced & Missing Components")


def build_slide_09(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 9, "05 • Phase 2 Motivation",
        "Phase 1 Limitations and Motivation for Phase 2",
        "Strict group-disjoint evaluation exposes critical gaps in handcrafted classical rules that intelligent vision solves.",
        "Explain honestly why Phase 1 failed on generalization: on strict 332-pair test, Classical CV finds defects (Localization Recall = 0.9594) but struggles with semantic classification (Class-Aware F1 = 0.3676) and produces 2,737 FPs due to edge alignment noise.",
    )

    lims = [
        ("1. Registration Sensitivity", "Minor ORB warp jitter creates thin alignment artifacts along dense copper trace edges, flooding subtraction masks with false positives.", ROSE),
        ("2. Handcrafted Rule Fragility", "Geometric heuristics misclassify visually overlapping classes (e.g., mouse_bite Class F1 = 0.0285, open Class F1 = 0.1815 on strict test).", ROSE),
        ("3. Poor Class-Aware F1 (0.3676)", "Despite 0.9594 localization recall, strict 332-pair Class-Aware F1 drops to 0.3676 with 2,737 false positives across 332 boards.", AMBER),
        ("4. No Unknown Anomaly Signal", "Fixed polarity rules require a perfectly matched reference and cannot summarize unexpected visual shifts via learned representations.", AMBER),
        ("5. Latency Bottleneck (362.68 ms)", "CPU sequential registration + morphological + CCA loop operates at ~2.8 FPS, too slow for responsive high-volume screening.", BLUE),
    ]

    y = 1.18
    for title_l, desc_l, col in lims:
        add_card(slide, 0.45, y, 7.15, 1.02, fill_color=SURFACE, border_color=BORDER, accent_top=col)
        add_textbox(slide, 0.65, y + 0.10, 6.75, 0.26, title_l, size=11, color=col, bold=True)
        add_textbox(slide, 0.65, y + 0.40, 6.75, 0.54, desc_l, size=10, color=TEXT_MUTED)
        y += 1.14

    # Right Bridge Panel
    add_card(slide, 7.85, 1.18, 5.03, 5.64, fill_color=RGBColor(0x0B, 0x25, 0x45), border_color=CYAN, accent_top=CYAN)
    add_textbox(slide, 8.05, 1.32, 4.63, 0.32, "Why Phase 2 Selects Dual ML/DL", size=14, color=CYAN, bold=True)

    add_card(slide, 8.05, 1.80, 4.63, 1.48, fill_color=SURFACE, border_color=EMERALD)
    add_textbox(slide, 8.20, 1.88, 4.33, 0.26, "A. Supervised YOLO11n (Known 6 Classes)", size=11, color=EMERALD, bold=True)
    add_textbox(slide, 8.20, 2.18, 4.33, 1.00, "• Learns subtle semantic context (mouse_bite vs. pin_hole vs. open vs. short) directly from 640×640 boards.\n• Eliminates ORB edge-jitter noise & cuts latency from 362.7 ms to 9.18 ms.", size=9.5, color=TEXT_MUTED)

    add_card(slide, 8.05, 3.45, 4.63, 1.48, fill_color=SURFACE, border_color=INDIGO)
    add_textbox(slide, 8.20, 3.53, 4.33, 0.26, "B. Normal-Only PatchCore (Anomaly Screen)", size=11, color=INDIGO, bold=True)
    add_textbox(slide, 8.20, 3.83, 4.33, 1.00, "• Models nominal copper layouts using pretrained WideResNet-50-2 embeddings on clean templates alone.\n• Flags unusual surface deviations via dense anomaly heatmaps without defect training labels.", size=9.5, color=TEXT_MUTED)

    add_card(slide, 8.05, 5.10, 4.63, 1.52, fill_color=SURFACE, border_color=CYAN)
    add_textbox(slide, 8.20, 5.18, 4.33, 0.26, "C. Classical CV + Hybrid Arbitration", size=11, color=CYAN, bold=True)
    add_textbox(slide, 8.20, 5.48, 4.33, 1.04, "• Preserves Phase 1 Classical CV & PCBA baseline.\n• Combines YOLO11n, PatchCore, and OpenCV through IoU-based spatial correlation to prevent double-counting.", size=9.5, color=TEXT_MUTED)


def build_slide_10(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 10, "06 • Phase 2 Architecture",
        "Phase 2 Multi-Model Inspection Architecture",
        "Domain-aware routing separating Bare PCB multi-model inference from preserved PCBA Classical CV.",
        "Walk through the architecture diagram. Emphasize domain separation: Module A supports 4 selectable modes (YOLO11 Recommended, Classical CV, PatchCore, Experimental Hybrid), while Module B keeps Classical CV because verified PCBA datasets are insufficient for DL or Siamese training.",
    )

    # Top Input + Domain Router
    add_flow_box(slide, 0.45, 1.20, 2.35, 0.90, "Image Acquisition", "Upload / Benchmark Pair\nFormat & Contrast Check", CYAN)
    add_arrow(slide, 2.86, 1.52, 0.30, 0.24)
    add_flow_box(slide, 3.22, 1.20, 2.35, 0.90, "Domain Selector", "Module A: Bare PCB\nModule B: Assembled PCBA", BLUE)
    add_arrow(slide, 5.63, 1.52, 0.30, 0.24)
    add_flow_box(slide, 5.98, 1.20, 6.90, 0.90, "Model Readiness & Safe Artifact Loader", "Cached GPU/CPU inference | SHA-256 & manifest version validation | CPU fallback", INDIGO)

    # Module A Container
    add_card(slide, 0.45, 2.32, 8.55, 3.45, fill_color=SURFACE, border_color=CYAN, accent_top=CYAN)
    add_textbox(slide, 0.65, 2.45, 8.15, 0.28, "Module A — Bare PCB Inspection Modes (4 Selectable Engines)", size=13, color=CYAN, bold=True)

    add_flow_box(slide, 0.65, 2.86, 2.55, 1.35, "YOLO11n [Recommended]", "Supervised 6-class detector\n640×640, conf=0.45, 9.18 ms\nBest precision/speed trade-off", EMERALD, SURFACE_ALT, 10, 8.5)
    add_flow_box(slide, 3.45, 2.86, 2.55, 1.35, "PatchCore [Anomaly]", "WideResNet-50-2 (L1+L2)\n320×320, 1% coreset (18.12 MB)\nNormal-only anomaly heatmap", INDIGO, SURFACE_ALT, 10, 8.5)
    add_flow_box(slide, 6.25, 2.86, 2.55, 1.35, "Classical CV [Baseline]", "Preserved Phase 1 OpenCV\nORB+RANSAC & dual subtraction\nInterpretable deterministic baseline", BLUE, SURFACE_ALT, 10, 8.5)

    add_arrow(slide, 4.55, 4.26, 0.28, 0.25, "down")
    add_flow_box(slide, 0.65, 4.56, 8.15, 1.02, "Experimental Hybrid Engine + Decision Arbitration", "Spatial matching (IoU >= 0.25) across Classical CV, YOLO11n & PatchCore heatmap ratio -> PASS / FAIL / REVIEW", AMBER, SURFACE_ALT, 11, 9)

    # Module B Container
    add_card(slide, 9.20, 2.32, 3.68, 3.45, fill_color=SURFACE, border_color=AMBER, accent_top=AMBER)
    add_textbox(slide, 9.35, 2.45, 3.38, 0.28, "Module B — PCBA Inspection", size=13, color=AMBER, bold=True)
    add_flow_box(slide, 9.38, 2.88, 3.32, 1.10, "Classical SMT CV (Retained)", "Homography + XML ROIs + NCC + Moments", BLUE, SURFACE_ALT)
    add_card(slide, 9.38, 4.15, 3.32, 1.43, fill_color=RGBColor(0x2B, 0x1E, 0x1A), border_color=ROSE)
    add_textbox(slide, 9.50, 4.23, 3.08, 0.24, "DL & Siamese NOT Implemented", size=10, color=ROSE, bold=True)
    add_textbox(
        slide, 9.50, 4.50, 3.08, 1.02,
        "• PCBA PatchCore: Deferred (only 1 ref + 1 test board).\n"
        "• Siamese ROI Net: Deferred (insufficient valid pairs).\n"
        "• Clean interface documented only.",
        size=8.5, color=TEXT_MUTED,
    )

    # Output Bar
    add_flow_box(slide, 0.45, 5.96, 12.43, 0.95, "Unified Output Layer: Per-Detection Source Attribution • Defect/Heatmap Overlays • PASS / FAIL / REVIEW Verdict • SQLite History & PDF/CSV/JSON Reports", "", CYAN)


def build_slide_11(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 11, "07 • Data Rigor & Leakage Audit",
        "Dataset Preparation and Group-Disjoint Leakage Prevention",
        "Master-board groups were strictly isolated across Train, Validation, and Test — quarantining 168 overlapping upstream test pairs.",
        "Critical audit finding: upstream DeepPCB test.txt shares master board groups with training/val. Explain clearly how 168 leaking pairs were quarantined, leaving 332 strict unseen-group test pairs, while 25 curated pairs (group00041) remain separated ONLY for legacy Phase 1 comparison.",
    )

    # Left: Chart of Split Pairs
    add_card(slide, 0.45, 1.15, 5.55, 5.75, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 1.28, 5.20, 0.28, "Corrected DeepPCB Split Distribution (1,500 Pairs)", size=12, color=CYAN, bold=True)
    add_textbox(slide, 0.62, 1.54, 5.20, 0.22, "Deterministic Seed = 42  |  Zero Shared Group IDs Across Train/Val/Test", size=9, color=TEXT_DIM)

    chart_data = CategoryChartData()
    chart_data.categories = ["Train\n(4 Groups)", "Val\n(3 Groups)", "Strict Test\n(4 Groups)", "Quarantined\n(Overlap)", "Legacy\nHoldout*"]
    chart_data.add_series("Image Pairs", (775, 200, 332, 168, 25))
    cframe = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.85), Inches(5.32), Inches(4.85), chart_data
    )
    style_chart(cframe.chart, [CYAN], show_legend=False, value_format="0", max_scale=900, min_scale=0, cat_font_size=8.5)

    # Right Top: Group Allocation Table
    add_table_styled(
        slide, 6.20, 1.15, 6.68, 2.95,
        ["Split", "Pairs", "Boxes", "Master Board Groups", "Usage Policy"],
        [
            ["Train", "775", "5,508", "group00041, 13000, 20085, 92000", "YOLO11 + PatchCore (773 uniq templates)"],
            ["Validation", "200", "1,185", "group44000, 50600, 77000", "Model selection & threshold calibration"],
            ["Strict Test", "332", "2,095", "group12000, 12100, 12300, 90100", "Untouched final benchmark evaluation"],
            ["Quarantined", "168", "1,045", "Shared upstream test overlaps", "Excluded to prevent group leakage"],
            ["Curated Holdout*", "25", "180", "00041000..024 (group00041)", "Legacy Phase 1 evaluator ONLY"],
        ],
        col_widths=[1.25, 0.65, 0.72, 2.08, 1.98],
        font_size=9,
        highlight_row=2,
    )

    # Right Bottom: Verification Callouts
    add_card(slide, 6.20, 4.28, 6.68, 2.62, fill_color=SURFACE_ALT, border_color=EMERALD, accent_top=EMERALD)
    add_textbox(slide, 6.38, 4.40, 6.30, 0.28, "Cryptographic Leakage Audit & Warnings", size=12, color=EMERALD, bold=True)
    add_bullets(
        slide, 6.38, 4.74, 6.30, 2.08,
        [
            ("0 Shared Groups / 0 Shared Hashes:", "Verified 0 group overlaps and 0 image SHA-256 collisions across Train, Validation, and Strict Test."),
            ("Split Manifest Tracking:", "Split hash 2e020191... (deeppcb_split_manifest.json) binds model artifacts to exact splits."),
            ("*Legacy Curated Warning:", "The 25-sample curated holdout shares master layout group00041 with Train — NOT an independent generalization set; never mixed into strict 332-pair results."),
        ],
        size=9.5, lead_color=EMERALD, space_after=6,
    )


def build_slide_12(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 12, "08 • Supervised Detection (YOLO11)",
        "YOLO11n Model Development & Selection",
        "Transfer learning on DeepPCB (640×640, RTX 4060 GPU) with validation-driven YOLO11n vs. YOLO11s selection.",
        "Explain why YOLO11n beat YOLO11s as the selected checkpoint: although YOLO11s achieved slightly higher raw mAP@0.5 on validation (0.9202 vs 0.9116), YOLO11n achieved higher Class-Aware F1 (0.8638 vs 0.8453) and Loc F1 (0.8927 vs 0.8748) at 1/3 weight size (5.25 MB vs 18.29 MB) and half VRAM (55.8 MB vs 110.6 MB).",
    )

    # Left Top: Config Summary
    add_card(slide, 0.45, 1.15, 5.20, 2.45, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 1.28, 4.85, 0.26, "Training & Inference Configuration", size=12, color=CYAN, bold=True)
    add_bullets(
        slide, 0.62, 1.60, 4.85, 1.90,
        [
            ("Model & Backbone:", "Ultralytics YOLO11n pretrained transfer learning on 6 DeepPCB classes."),
            ("Hyperparameters:", "imgsz=640, batch=16, AdamW, cosine LR, patience=12 (early stopped Epoch 40), seed=42."),
            ("Calibration & Deployment:", "conf=0.45 calibrated on Val (n=200); AGPL-3.0 compliance notice documented; best.pt=5.25 MB, best.onnx=10.14 MB."),
        ],
        size=9.5, space_after=5,
    )

    # Left Bottom: Genuine Training Plot
    add_picture_fit(slide, YOLO_RUN_DIR / "results.png", 0.45, 3.74, 5.20, 3.16, "Genuine Training & Validation Curves (yolo11n_e50, 40 Epochs)")

    # Right Top: Native Chart YOLO11n vs YOLO11s on Validation
    add_card(slide, 5.85, 1.15, 7.03, 3.75, fill_color=SURFACE, border_color=BORDER, accent_top=BLUE)
    add_textbox(slide, 6.02, 1.28, 6.68, 0.26, "Model Selection Benchmark on Strict Validation Split (n = 200 Pairs)", size=12, color=BLUE, bold=True)
    chart_data = CategoryChartData()
    chart_data.categories = ["mAP@0.5", "mAP@0.5:0.95", "Loc F1", "Class F1", "Precision", "Recall"]
    chart_data.add_series("YOLO11n (Selected)", (0.9116, 0.6902, 0.8927, 0.8638, 0.8244, 0.9072))
    chart_data.add_series("YOLO11s (Candidate)", (0.9202, 0.7119, 0.8748, 0.8453, 0.7837, 0.9173))
    cframe = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(5.95), Inches(1.58), Inches(6.82), Inches(3.22), chart_data
    )
    style_chart(cframe.chart, [CYAN, INDIGO], show_legend=True, value_format="0.000", max_scale=1.08, min_scale=0.5, cat_font_size=8.5, data_label_size=8)

    # Right Bottom: Resource Table + Rationale
    add_table_styled(
        slide, 5.85, 5.05, 7.03, 1.85,
        ["Candidate", "Class F1 (Val)", "mAP@0.5", "Pt Size", "Peak VRAM", "Val Latency", "Decision"],
        [
            ["YOLO11n", "0.8638", "0.9116", "5.25 MB", "55.8 MB", "8.83 ms", "SELECTED"],
            ["YOLO11s", "0.8453", "0.9202", "18.29 MB", "110.6 MB", "8.06 ms", "Rejected (3.5x size)"],
        ],
        col_widths=[1.05, 1.00, 0.88, 0.85, 0.98, 0.95, 1.32],
        font_size=9,
        highlight_row=0,
    )


def build_slide_13(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 13, "08 • Supervised Detection (YOLO11)",
        "YOLO11n Strict Test Results (n = 332 Unseen-Group Pairs)",
        "Strong generalization across 2,095 GT defects: mAP@0.5 = 0.9674, Class-Aware F1 = 0.9324 at 108.9 FPS (9.18 ms median).",
        "Report every verified metric accurately. Explain that Precision/Recall/F1 are computed at conf=0.45 and IoU>=0.33 matching, with TP=2015, FP=212, FN=80, Mean IoU=0.8680. Note 'short' has the lowest class F1 (0.8468) due to thin trace bridges.",
    )

    # Top KPI Strip (6 cards)
    kpis = [
        ("mAP@0.5", "0.9674", "COCO / DeepPCB IoU=0.50", CYAN),
        ("mAP@0.5:0.95", "0.7572", "Strict Localization Averaged", CYAN),
        ("CLASS-AWARE F1", "0.9324", "TP=2015, FP=212, FN=80", EMERALD),
        ("LOCALIZATION F1", "0.9417", "Class-agnostic IoU>=0.33", EMERALD),
        ("PRECISION / RECALL", "0.905 / 0.962", "P=0.9048 | R=0.9618", BLUE),
        ("MEDIAN LATENCY", "9.18 ms", "~108.9 FPS (RTX 4060 GPU)", INDIGO),
    ]
    x = 0.45
    for lbl, val, sub, acc in kpis:
        add_kpi_card(slide, x, 1.12, 1.98, 0.98, lbl, val, sub, acc, value_size=18)
        x += 2.09

    # Left Native Chart: Per-Class Class-Aware F1 & AP@0.5
    add_card(slide, 0.45, 2.25, 7.65, 4.65, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 2.38, 7.30, 0.26, "Per-Class Strict Test Performance (conf=0.45, IoU>=0.33)", size=12, color=CYAN, bold=True)
    chart_data = CategoryChartData()
    chart_data.categories = ["open", "short", "mouse_bite", "spur", "pin_hole", "spurious_copper"]
    chart_data.add_series("Class-Aware F1", (0.9548, 0.8468, 0.9573, 0.9681, 0.9191, 0.9401))
    chart_data.add_series("AP@0.5", (0.9797, 0.8778, 0.9867, 0.9853, 0.9933, 0.9818))
    cframe = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(2.68), Inches(7.45), Inches(4.12), chart_data
    )
    style_chart(cframe.chart, [EMERALD, CYAN], show_legend=True, value_format="0.000", max_scale=1.08, min_scale=0.60, cat_font_size=8.5, data_label_size=7.5)

    # Right: Genuine Sample Detection + Metric Definitions
    add_card(slide, 8.28, 2.25, 4.60, 4.65, fill_color=SURFACE, border_color=BORDER, accent_top=EMERALD)
    add_picture_fit(slide, ASSETS_DIR / "test_yolo11_vis.png", 8.43, 2.40, 4.30, 3.05, "YOLO11n Prediction on Unseen Test Board 90100009 (14 Dets)")
    add_textbox(slide, 8.43, 5.55, 4.30, 0.24, "Evaluation Definitions", size=10, color=CYAN, bold=True)
    add_textbox(
        slide, 8.43, 5.80, 4.30, 1.00,
        "• Mean Matched IoU: 0.8680 (tight box regression).\n"
        "• Class-Aware F1 requires BOTH IoU >= 0.33 AND matching defect class.\n"
        "• mAP@0.5 integrates P–R across confidence sweeps.",
        size=9, color=TEXT_MUTED,
    )


def build_slide_14(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 14, "09 • Unsupervised Anomaly Screening",
        "PatchCore Anomaly Detection Pipeline",
        "Normal-only feature modeling built from 773 defect-free templates — zero defective images used in training.",
        "Walk cleanly through the PatchCore pipeline: 320x320 ImageNet-normalized input -> WideResNet-50-2 intermediate features (layer1+layer2) -> 3x3 local neighborhood pooling -> 768-dim L2-normalized embeddings -> 1% greedy coreset (12,368 patches, 18.12 MB) -> k=9 NN anomaly scoring + heatmap. Reiterate it does NOT perform 6-class semantic classification.",
    )

    # Editable Shape Pipeline (2 rows of 3-4 boxes)
    add_flow_box(slide, 0.45, 1.25, 2.85, 1.25, "1. Normal Input Templates", "773 unique defect-free *_temp.jpg\nResized 320×320 RGB\nImageNet Mean/Std norm", EMERALD)
    add_arrow(slide, 3.38, 1.73, 0.30, 0.25)
    add_flow_box(slide, 3.74, 1.25, 2.85, 1.25, "2. WideResNet-50-2", "Pretrained IMAGENET1K_V1\nFrozen feature extractor\nMid-level layer1 + layer2 maps", CYAN)
    add_arrow(slide, 6.67, 1.73, 0.30, 0.25)
    add_flow_box(slide, 7.03, 1.25, 2.85, 1.25, "3. Local Patch Aggregation", "3×3 average neighborhood pool\n40×40 = 1,600 spatial patches\n768-dim, L2-normalized", BLUE)
    add_arrow(slide, 9.96, 1.73, 0.30, 0.25)
    add_flow_box(slide, 10.32, 1.25, 2.56, 1.25, "4. 1% Greedy Coreset", "1,236,800 -> 12,368 patches\nfloat16 Memory Bank\nSize: 18.12 MB (proj 128-d)", INDIGO)

    # Inference & Localization Cards
    add_card(slide, 0.45, 2.80, 6.10, 2.85, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 2.94, 5.75, 0.28, "Inference & Localization Mechanism", size=13, color=CYAN, bold=True)
    add_bullets(
        slide, 0.62, 3.30, 5.75, 2.25,
        [
            ("Patch Nearest-Neighbor Distance:", "Each test patch searches the 12,368-patch nominal memory bank using k=9 distance reweighting."),
            ("Image-Level Anomaly Score:", "Maximum distance over the 40×40 patch map quantifies departure from nominal copper geometry."),
            ("Calibrated Threshold:", "Validation-selected threshold = 0.397429 (max F1 operating point on val n=200)."),
            ("Heatmap Generation:", "Bilinear upsampling to 640×640 + Gaussian smoothing (σ=4.0) highlights unexpected spatial regions."),
        ],
        size=10, space_after=6,
    )

    add_card(slide, 6.78, 2.80, 6.10, 2.85, fill_color=SURFACE, border_color=BORDER, accent_top=INDIGO)
    add_textbox(slide, 6.95, 2.94, 5.75, 0.28, "Memory Bank Specification", size=13, color=INDIGO, bold=True)
    add_table_styled(
        slide, 6.95, 3.32, 5.75, 2.15,
        ["Parameter", "Configured / Measured Value"],
        [
            ["Backbone / Layers", "wide_resnet50_2 (layer1 + layer2)"],
            ["Patch Embedding", "768-dim uncompressed, L2-normalized"],
            ["Training Data", "773 unique normal templates ONLY (Train)"],
            ["Coreset Subsampling", "1.0% greedy k-center (12,368 patches)"],
            ["Artifact Footprint", "18.12 MB (float16 coreset bank)"],
        ],
        col_widths=[2.15, 3.60],
        font_size=9.5,
    )

    # Critical Clarifier Banner
    add_card(slide, 0.45, 5.86, 12.43, 1.05, fill_color=RGBColor(0x2B, 0x1E, 0x1A), border_color=AMBER, accent_top=AMBER)
    add_textbox(
        slide, 0.65, 5.95, 12.0, 0.90,
        "CRITICAL DESIGN DISTINCTION: PatchCore measures structural novelty relative to normal bare PCB templates and generates anomaly scores + localization heatmaps. "
        "It does NOT classify the 6 DeepPCB defect categories (open, short, mouse_bite, spur, pin_hole, spurious_copper).",
        size=11, color=TEXT_PRIMARY, bold=True, anchor=MSO_ANCHOR.MIDDLE,
    )


def build_slide_15(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 15, "09 • Unsupervised Anomaly Screening",
        "PatchCore Evaluation and Limitations (Strict Test)",
        "Strict test (332 normal + 332 defective): Image AUROC = 0.7848, FPR = 0.2319 — useful screening cue, unsuitable as standalone arbiter.",
        "Be completely transparent about PatchCore's limitations: Image AUROC drops from 0.8589 (val) to 0.7848 (strict unseen test), FPR is 23.19% on normal test boards, and pixel AUROC/AUPRO cannot be measured because DeepPCB only has bounding-box ground truth, not pixel masks.",
    )

    kpis = [
        ("IMAGE AUROC", "0.7848", "332 normal vs 332 defective", INDIGO),
        ("SENSITIVITY / RECALL", "0.6355", "TP=211, FN=121 (thr=0.3974)", CYAN),
        ("SPECIFICITY", "0.7681", "TN=255, FP=77", EMERALD),
        ("FALSE POSITIVE RATE", "0.2319", "23.19% normal boards flagged", ROSE),
        ("PRECISION / F1", "0.733 / 0.681", "P=0.7326 | F1=0.6806", BLUE),
        ("MEDIAN LATENCY", "21.41 ms", "~46.7 FPS (GPU WideResNet)", CYAN),
    ]
    x = 0.45
    for lbl, val, sub, acc in kpis:
        add_kpi_card(slide, x, 1.12, 1.98, 0.98, lbl, val, sub, acc, value_size=18)
        x += 2.09

    # Left Native Chart: Val vs Test Trade-offs
    add_card(slide, 0.45, 2.25, 6.20, 4.65, fill_color=SURFACE, border_color=BORDER, accent_top=INDIGO)
    add_textbox(slide, 0.62, 2.38, 5.85, 0.26, "Domain Shift Across Unseen Boards: Val vs. Strict Test", size=12, color=INDIGO, bold=True)
    chart_data = CategoryChartData()
    chart_data.categories = ["Image AUROC", "Sensitivity", "Specificity", "FPR (Lower Better)", "Precision", "Image F1"]
    chart_data.add_series("Validation (n=200/200)", (0.8589, 0.9050, 0.6700, 0.3300, 0.7328, 0.8098))
    chart_data.add_series("Strict Test (n=332/332)", (0.7848, 0.6355, 0.7681, 0.2319, 0.7326, 0.6806))
    cframe = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(2.68), Inches(6.00), Inches(4.12), chart_data
    )
    style_chart(cframe.chart, [BLUE, ROSE], show_legend=True, value_format="0.000", max_scale=1.05, min_scale=0.0, cat_font_size=8, data_label_size=7.5)

    # Right Heatmap + Limitations
    add_card(slide, 6.82, 2.25, 6.06, 4.65, fill_color=SURFACE, border_color=BORDER, accent_top=AMBER)
    add_picture_fit(slide, ASSETS_DIR / "test_patchcore_heatmap.png", 7.00, 2.38, 3.15, 2.85, "Board 90100009 (score=0.430 >= 0.397)")
    add_textbox(slide, 10.28, 2.40, 2.45, 0.28, "Audit Findings", size=11, color=AMBER, bold=True)
    add_bullets(
        slide, 10.28, 2.74, 2.45, 2.55,
        [
            ("No Pixel Masks:", "Pixel AUROC & AUPRO are N/A (DeepPCB supplies bboxes only)."),
            ("Weak Heatmap Ratio:", "Mean GT/BG contrast = 1.241×; peak near GT = 0.6114."),
        ],
        size=9, lead_color=AMBER, space_after=6,
    )
    add_card(slide, 7.00, 5.36, 5.70, 1.38, fill_color=SURFACE_ALT, border_color=ROSE)
    add_textbox(slide, 7.15, 5.44, 5.40, 0.24, "Why PatchCore Is Not the Standalone Final Decision-Maker", size=10, color=ROSE, bold=True)
    add_textbox(
        slide, 7.15, 5.72, 5.40, 0.94,
        "A 23.19% normal-board false-positive rate reflects template style variation on unseen board layouts under 1% coreset compression. "
        "Therefore, PatchCore acts as a screening/corroboration signal rather than a standalone rejection gate.",
        size=9, color=TEXT_MUTED,
    )


def build_slide_16(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 16, "10 • Multi-Model Arbitration",
        "Hybrid Inspection Engine (Experimental Integration)",
        "Validation-calibrated spatial correlation of Classical CV, YOLO11n, and PatchCore — preventing double-counting.",
        "Explain the hybrid correlation rules accurately from phase2_routing.yaml: matches CV + YOLO boxes if IoU>=0.25 (or containment IoU>=0.05), keeps uncorroborated YOLO if conf>=0.55, promotes unmatched CV only if PatchCore ratio >= 1.15. Conclude honestly: Hybrid adds only +0.34% F1 over YOLO11n while running ~46x slower (421.47 ms vs 9.18 ms), so YOLO11n remains recommended default.",
    )

    # Top Architecture Strip
    add_flow_box(slide, 0.45, 1.18, 2.45, 0.92, "1. Parallel Signals", "YOLO11n + Classical CV\n+ PatchCore Heatmap", CYAN)
    add_arrow(slide, 2.96, 1.50, 0.28, 0.24)
    add_flow_box(slide, 3.30, 1.18, 3.25, 0.92, "2. Spatial Matching (No Double-Count)", "Merge CV + YOLO if IoU >= 0.25\n(or containment IoU >= 0.05)", BLUE)
    add_arrow(slide, 6.61, 1.50, 0.28, 0.24)
    add_flow_box(slide, 6.95, 1.18, 3.05, 0.92, "3. Evidence Calibration (Val)", "Uncorr. YOLO >= 0.55 conf\nCV-only requires PC ratio >= 1.15", INDIGO)
    add_arrow(slide, 10.06, 1.50, 0.28, 0.24)
    add_flow_box(slide, 10.40, 1.18, 2.48, 0.92, "4. Final Decision", "FAIL / REVIEW / PASS\nRetains Source Model Tag", EMERALD)

    # Left Card: Strict Test Numbers & Decision Distribution
    add_card(slide, 0.45, 2.30, 4.75, 4.60, fill_color=SURFACE, border_color=BORDER, accent_top=AMBER)
    add_textbox(slide, 0.62, 2.42, 4.40, 0.28, "Strict Test Metrics (n = 332 Pairs)", size=12, color=AMBER, bold=True)
    add_table_styled(
        slide, 0.62, 2.78, 4.40, 2.20,
        ["Metric", "Hybrid Result", "vs. YOLO11n"],
        [
            ["Localization F1", "0.9451", "+0.0034"],
            ["Class-Aware F1", "0.9358", "+0.0034"],
            ["Precision / Recall", "0.9121 / 0.9609", "+0.73% P / -0.09% R"],
            ["Median Latency", "421.47 ms (2.2 FPS)", "45.9x Slower"],
        ],
        col_widths=[1.65, 1.45, 1.30],
        font_size=9.5,
    )
    add_textbox(slide, 0.62, 5.12, 4.40, 0.26, "Decision Outcome Breakdown", size=11, color=CYAN, bold=True)
    add_bullets(
        slide, 0.62, 5.42, 4.40, 1.35,
        [
            ("332 Defective Boards:", "285 FAIL (85.8%)  |  47 REVIEW (14.2%)  |  0 PASS (0% missed defects)."),
            ("50 Normal Boards:", "50 PASS (100%)  |  0 FAIL  |  0 REVIEW (zero false alarms)."),
        ],
        size=9.5, space_after=6,
    )

    # Middle Visual: Hybrid Overlay
    add_card(slide, 5.38, 2.30, 3.85, 4.60, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_picture_fit(slide, ASSETS_DIR / "test_hybrid_vis.png", 5.52, 2.45, 3.57, 3.75, "Hybrid Attribution Tags [PC+CV+PC] on Board 90100009")
    add_textbox(slide, 5.52, 6.26, 3.57, 0.55, "Every retained box retains original source tag (YOLO, Classical CV, PatchCore) without converting anomaly score into class probability.", size=8.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)

    # Right Takeaway Card
    add_card(slide, 9.40, 2.30, 3.48, 4.60, fill_color=RGBColor(0x2B, 0x1E, 0x1A), border_color=ROSE, accent_top=ROSE)
    add_textbox(slide, 9.56, 2.44, 3.16, 0.28, "Engineering Trade-Off Verdict", size=12, color=ROSE, bold=True)
    add_bullets(
        slide, 9.56, 2.84, 3.16, 3.90,
        [
            ("Marginal Gain (+0.34%):", "Hybrid improves Class-Aware F1 from 0.9324 to just 0.9358 (~2 fewer FNs/18 fewer FPs)."),
            ("46x Latency Penalty:", "Running ORB+RANSAC + WideResNet-50-2 alongside YOLO11n raises latency from 9.18 ms to 421.47 ms."),
            ("Deployment Conclusion:", "Do NOT deploy Hybrid as the everyday default. Keep Hybrid available as an experimental audit mode; recommend YOLO11n for routine inspection."),
        ],
        size=10, lead_color=ROSE, space_after=8,
    )


def build_slide_17(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 17, "11 • Comparative Evaluation",
        "Phase 1 vs. Phase 2 Comparison (Strict 332-Pair Benchmark)",
        "Head-to-head quantitative comparison on identical held-out unseen boards — clearly separating metrics and legacy benchmarks.",
        "Highlight the massive jump from Classical CV Class F1 (0.3676) to YOLO11n (0.9324) and ~40x speedup (362.68 ms down to 9.18 ms). Keep PatchCore AUROC (0.7848) strictly separate from detection F1, and clearly isolate the legacy 25-sample curated evaluation (F1=0.8241) in its own warning card.",
    )

    # Left Chart: Localization F1 & Class-Aware F1 across 3 detection/hybrid methods
    add_card(slide, 0.45, 1.15, 5.75, 4.55, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 1.28, 5.40, 0.26, "Detection Performance (332 Disjoint Test Pairs, IoU>=0.33)", size=11.5, color=CYAN, bold=True)
    chart_data = CategoryChartData()
    chart_data.categories = ["Phase 1:\nClassical CV", "Phase 2:\nYOLO11n", "Phase 2:\nHybrid (Exp.)"]
    chart_data.add_series("Localization F1 (Class-Agnostic)", (0.6791, 0.9417, 0.9451))
    chart_data.add_series("Class-Aware F1 (6 Classes)", (0.3676, 0.9324, 0.9358))
    cframe = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.58), Inches(5.55), Inches(4.02), chart_data
    )
    style_chart(cframe.chart, [BLUE, EMERALD], show_legend=True, value_format="0.000", max_scale=1.08, min_scale=0.0, cat_font_size=9.5, data_label_size=9)

    # Bottom Left: Separate PatchCore AUROC card (never mixed on F1 axis)
    add_card(slide, 0.45, 5.84, 5.75, 1.06, fill_color=SURFACE_ALT, border_color=INDIGO, accent_top=INDIGO)
    add_textbox(slide, 0.62, 5.93, 5.40, 0.24, "Separate Metric Family — PatchCore Normal-Only Screening", size=10, color=INDIGO, bold=True)
    add_textbox(slide, 0.62, 6.20, 5.40, 0.62, "Image-Level AUROC = 0.7848  |  Image F1 = 0.6806  |  FPR = 0.2319  |  21.41 ms (46.7 FPS)\n(Image-level anomaly ranking metric — NOT directly comparable to object-level detection F1.)", size=9, color=TEXT_MUTED)

    # Right Top: Comparison Table
    add_table_styled(
        slide, 6.38, 1.15, 6.50, 2.55,
        ["Approach", "Loc F1", "Class F1", "Mean IoU", "Latency", "FPS", "Role"],
        [
            ["Classical CV (Ph. 1)", "0.6791", "0.3676", "0.6759", "362.68 ms", "2.8", "Baseline"],
            ["YOLO11n (Ph. 2)", "0.9417", "0.9324", "0.8680", "9.18 ms", "108.9", "DEFAULT"],
            ["Hybrid (Ph. 2 Exp.)", "0.9451", "0.9358", "0.8682", "421.47 ms", "2.2", "Audit Only"],
        ],
        col_widths=[1.48, 0.74, 0.76, 0.80, 0.92, 0.60, 1.20],
        font_size=9,
        highlight_row=1,
    )

    # Right Middle: Side-by-side visuals on same board
    add_card(slide, 6.38, 3.84, 6.50, 1.92, fill_color=SURFACE, border_color=BORDER)
    add_picture_fit(slide, ASSETS_DIR / "test_classical_vis.png", 6.52, 3.92, 3.00, 1.76, "Classical CV (Mislabels spur/mouse_bite)")
    add_picture_fit(slide, ASSETS_DIR / "test_yolo11_vis.png", 9.74, 3.92, 3.00, 1.76, "YOLO11n (Accurate 6-Class Labels)")

    # Right Bottom: Legacy warning card
    add_card(slide, 6.38, 5.88, 6.50, 1.02, fill_color=RGBColor(0x2B, 0x1E, 0x1A), border_color=AMBER)
    add_textbox(slide, 6.54, 5.95, 6.18, 0.24, "Legacy Protocol Isolation Note (Do Not Mix)", size=9.5, color=AMBER, bold=True)
    add_textbox(
        slide, 6.54, 6.22, 6.18, 0.62,
        "Legacy Phase 1 evaluator (25 curated samples, group00041, Win OpenCV 5.0.0.93) reported Localization F1 = 0.8241 "
        "(60.2 ms). It used a different protocol/board group and is kept separate from strict 332-pair results.",
        size=8.5, color=TEXT_MUTED,
    )


def build_slide_18(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 18, "12 • Integrated Application",
        "Application Demonstration: Live Streamlit AOI Interface",
        "Genuine screenshots captured directly from the running local application (http://127.0.0.1:8502) across all 5 modules.",
        "Walk evaluators through the live workflow: Input pair selection/upload -> Domain & Mode routing -> Real-time GPU/CPU inference -> Overlays & Verdict -> SQLite history and Report exports.",
    )

    # Workflow Ribbon
    add_flow_box(slide, 0.45, 1.08, 12.43, 0.44, "Workflow:  1. Image Upload/Select  →  2. Validation & Registration  →  3. Model Inference (Classical / YOLO11 / PatchCore / Hybrid)  →  4. Overlays & Heatmap  →  5. PASS/FAIL/REVIEW  →  6. SQLite + Reports", "", CYAN, BG_HEADER, 9.5)

    # Top row: 2 Primary Inspector screenshots
    add_picture_fit(slide, ASSETS_DIR / "ui_page2_bare_pcb.png", 0.45, 1.62, 6.10, 2.85, "Page 2: Bare PCB Inspector (4 Modes, GPU Inference, Defect Overlays)")
    add_picture_fit(slide, ASSETS_DIR / "ui_page3_pcba.png", 6.78, 1.62, 6.10, 2.85, "Page 3: Assembled PCBA Inspector (60 Parts, Missing/Shifted/Rotated)")

    # Bottom row: Dashboard, History, System Info
    add_picture_fit(slide, ASSETS_DIR / "ui_page1_dashboard.png", 0.45, 4.60, 4.00, 2.40, "Page 1: Executive AOI Dashboard")
    add_picture_fit(slide, ASSETS_DIR / "ui_page4_history.png", 4.66, 4.60, 4.00, 2.40, "Page 4: SQLite Audit Trail & Exports")
    add_picture_fit(slide, ASSETS_DIR / "ui_page5_system_info.png", 8.88, 4.60, 4.00, 2.40, "Page 5: Architecture & System Specs")


def build_slide_19(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 19, "13 • Honest Audit & Roadmap",
        "Current Limitations and Future Scope",
        "Explicit separation between verified engineering boundaries today and concrete directions for future development.",
        "Faculty evaluators value honest self-assessment. Clearly state that PCBA deep learning, Siamese pairing, and hardware conveyor integration are NOT implemented yet due to data/hardware scope, and explain how each limitation motivates concrete future work.",
    )

    # Left: Current Limitations
    add_card(slide, 0.45, 1.15, 6.08, 5.75, fill_color=SURFACE, border_color=ROSE, accent_top=ROSE)
    add_textbox(slide, 0.65, 1.30, 5.68, 0.30, "Current Limitations (Verified Scope Boundaries)", size=14, color=ROSE, bold=True)
    add_bullets(
        slide, 0.65, 1.72, 5.68, 5.00,
        [
            ("No Factory Hardware Integration:", "Offline uploaded/selected image inspection only; no live camera grabber, PLC handshake, conveyor, or robotic sorter."),
            ("PCBA Deep Learning Deferred:", "Available open PCBA benchmark provides only 1 template + 1 defective board; insufficient independent boards to train PCBA PatchCore."),
            ("Siamese Learning Deferred:", "Too few independent normal/defective component ROI pairs; Classical NCC + central moments retained."),
            ("PatchCore False-Positive Rate:", "23.19% normal-board FPR on unseen boards, and DeepPCB lacks pixel-level masks for exact pixel AUROC/AUPRO."),
            ("Hybrid Latency Penalty:", "Running OpenCV registration + WideResNet-50-2 makes Hybrid ~46× slower (421.47 ms) than standalone YOLO11n (9.18 ms)."),
            ("Dataset Generalization Bounds:", "Trained on clean 640×640 binary-pattern DeepPCB crops; natural optical glare and solder textures remain untested."),
        ],
        size=11, lead_color=ROSE, space_after=10,
    )

    # Right: Future Scope
    add_card(slide, 6.80, 1.15, 6.08, 5.75, fill_color=SURFACE, border_color=EMERALD, accent_top=EMERALD)
    add_textbox(slide, 7.00, 1.30, 5.68, 0.30, "Future Scope (Planned Engineering Extensions)", size=14, color=EMERALD, bold=True)
    add_bullets(
        slide, 7.00, 1.72, 5.68, 5.00,
        [
            ("Diverse Multi-Board PCBA Dataset:", "Acquire multi-lighting, multi-board SMD images covering solder bridges, tombstones, and polarity reversals."),
            ("Train PCBA DL & Siamese Models:", "Validate the deferred Siamese component ROI comparator and separate PCBA PatchCore memory bank on multi-board data."),
            ("Refine Anomaly Calibration:", "Evaluate multi-scale tiling, higher coreset ratios where VRAM permits, and score normalization for lower FPR."),
            ("Optimize Hybrid Execution:", "Offload image alignment/subtraction to GPU or trigger PatchCore selectively on low-confidence YOLO11n crops."),
            ("Industrial Imaging Evaluation:", "Benchmark robustness under real camera lens distortion, uneven dome lighting, and conveyor motion."),
            ("Edge Deployment Optimization:", "Quantize and benchmark ONNX / TensorRT INT8/FP16 inference on embedded factory edge nodes."),
        ],
        size=11, lead_color=EMERALD, space_after=10,
    )


def build_slide_20(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 20, "14 • Summary & Bibliography",
        "Conclusion and Verified References",
        "Summary of validated ACSC502 outcomes and traceable open-source / academic citations.",
        "Wrap up the key findings succinctly: Phase 1 classical pipelines preserved, YOLO11n verified as the best practical deployment default (0.9674 mAP@0.5, 0.9324 Class F1, 9.18 ms), PatchCore adds normal-only anomaly screening, and Hybrid validates correlation mechanics without premature overclaiming.",
    )

    # Left: Conclusion
    add_card(slide, 0.45, 1.15, 5.95, 5.75, fill_color=SURFACE, border_color=CYAN, accent_top=CYAN)
    add_textbox(slide, 0.65, 1.30, 5.55, 0.30, "Key Project Conclusions", size=14, color=CYAN, bold=True)
    add_bullets(
        slide, 0.65, 1.72, 5.55, 4.95,
        [
            ("1. Phase 1 Baseline Preserved:", "Classical Bare PCB (ORB+RANSAC + Dual Subtraction) and PCBA (NCC + Central Moments) pipelines remain fully intact and tested."),
            ("2. Strongest Practical Detector — YOLO11n:", "Achieves mAP@0.5 = 0.9674, Class-Aware F1 = 0.9324, and 9.18 ms latency (108.9 FPS) on strict group-disjoint testing — selected as the operational default."),
            ("3. Complementary Anomaly Screening:", "PatchCore (773 normal templates, 18.12 MB) achieves Image AUROC = 0.7848 for general novelty flagging, though its 23.19% FPR keeps it non-standalone."),
            ("4. Honest Hybrid Evaluation:", "Experimental Hybrid yields 0.9358 F1 (+0.34%) and 50/50 normal PASS at 421.47 ms — proving empirical measurement overrides intuition."),
            ("5. Full QA & Reproducibility:", "Zero leakage (0 shared group IDs), offline weights with SHA-256 checks, Ultralytics AGPL-3.0 transparency, and 44 automated tests passing."),
        ],
        size=11, space_after=10,
    )

    # Right: References
    add_card(slide, 6.60, 1.15, 6.28, 5.75, fill_color=SURFACE, border_color=BLUE, accent_top=BLUE)
    add_textbox(slide, 6.80, 1.30, 5.88, 0.30, "Verified References & Provenance", size=14, color=BLUE, bold=True)
    refs = [
        ("[1] DeepPCB Dataset:", "Tang, S., He, F., Huang, X., & Yang, J. (2019). 'Online PCB Defect Detector on a New PCB Defect Dataset.' arXiv:1902.06197. github.com/tangsanli5201/DeepPCB (MIT License)."),
        ("[2] PatchCore:", "Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). 'Towards Total Recall in Industrial Anomaly Detection.' IEEE/CVF CVPR 2022. arXiv:2106.08265."),
        ("[3] Ultralytics YOLO11:", "Ultralytics YOLO11 Documentation & Framework. docs.ultralytics.com/models/yolo11/ | github.com/ultralytics/ultralytics (AGPL-3.0 License notice documented)."),
        ("[4] PCBA Benchmark:", "Pradhan, L. NanoNets / Enics PCBA Component Checker Benchmark. github.com/LalitPradhan/NanoNetsPCBChecker (MIT License)."),
        ("[5] PCB-SAID (Audited):", "Mineo, C., et al. (2023). 'PCB-SAID: A Low-Cost Camera-Based Dataset for Few-Shot SMD Assembly Inspection.' ICCV Workshops 2023 (Verified access-restricted)."),
        ("[6] Classical CV & Torch:", "Bradski, G. (2000). 'The OpenCV Library.' Dr. Dobb's Journal (opencv.org); PyTorch / torchvision WideResNet-50-2 (IMAGENET1K_V1)."),
    ]
    add_bullets(slide, 6.80, 1.72, 5.88, 5.05, refs, size=10.5, lead_color=BLUE, space_after=9, bullet_char="")


def build_slide_21(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 21, "15 • Technical Viva & Questions",
        "Questions & Answers",
        "Thank you for your time — ready for live demonstration and technical evaluation.",
        "Quick-reference card summarizing key numbers for oral viva defense: Strict test n=332 disjoint pairs, YOLO11n mAP@0.5=0.9674 / F1=0.9324 / 9.18ms, Classical CV F1=0.3676 / 362.68ms (legacy curated 25-pair F1=0.8241), PatchCore AUROC=0.7848 / FPR=0.2319, Hybrid F1=0.9358 / 421.47ms.",
    )

    add_card(slide, 1.0, 1.55, 11.33, 2.35, fill_color=RGBColor(0x0B, 0x25, 0x45), border_color=CYAN, accent_top=CYAN)
    add_textbox(slide, 1.3, 1.80, 10.73, 0.70, "Thank You!  Questions & Viva Discussion", size=30, color=TEXT_PRIMARY, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(
        slide, 1.3, 2.65, 10.73, 0.95,
        "Intelligent PCB Defect Inspection System Using Classical and Intelligent Computer Vision\n"
        "Repository: https://github.com/druvar-ai/cv_idi  |  Branch: phase2-multi-model  |  East West Institute of Technology",
        size=13, color=TEXT_MUTED, align=PP_ALIGN.CENTER,
    )

    # Quick Viva Reference Cards
    cards = [
        ("Recommended Engine", "YOLO11n (5.25 MB)\nmAP@0.5 = 0.9674\nClass F1 = 0.9324 | 9.18 ms", EMERALD),
        ("Leakage Prevention", "332 Strict Unseen Test Pairs\n0 Shared Master Groups\n168 Overlap Pairs Quarantined", CYAN),
        ("PatchCore & Hybrid", "PatchCore AUROC = 0.7848\nHybrid F1 = 0.9358 (421.5 ms)\nKept Screening / Experimental", INDIGO),
        ("Verified Quality", "44 Automated Tests Passed\nOffline SHA-256 Weights Check\nAGPL-3.0 + MIT Documented", BLUE),
    ]
    cx = 0.65
    for title_c, body_c, col in cards:
        add_card(slide, cx, 4.30, 2.85, 2.15, fill_color=SURFACE, border_color=col, accent_top=col)
        add_textbox(slide, cx + 0.14, 4.46, 2.57, 0.30, title_c, size=12, color=col, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(slide, cx + 0.14, 4.90, 2.57, 1.35, body_c, size=10.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)
        cx += 3.06


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    builders = [
        build_slide_01, build_slide_02, build_slide_03, build_slide_04, build_slide_05,
        build_slide_06, build_slide_07, build_slide_08, build_slide_09, build_slide_10,
        build_slide_11, build_slide_12, build_slide_13, build_slide_14, build_slide_15,
        build_slide_16, build_slide_17, build_slide_18, build_slide_19, build_slide_20,
        build_slide_21,
    ]
    for fn in builders:
        fn(prs)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Generated {OUT_PPTX} with {len(prs.slides)} slides.")


if __name__ == "__main__":
    main()
