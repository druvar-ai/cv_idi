"""Reproducible 10-Slide Phase 2 Final Presentation Generator for ACSC502.

Generates `deliverables/final_phase2_presentation.pptx` (EXACTLY 10 slides, 16:9 widescreen)
strictly using verified repository artifacts, split manifests, and strict test metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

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
TOTAL_SLIDES = 10


def set_slide_bg(slide, color: RGBColor = BG_DARK) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def style_run(
    run,
    size: int = 11,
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
    size: int = 11,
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
    size: int = 10,
    lead_color: RGBColor = CYAN,
    body_color: RGBColor = TEXT_MUTED,
    space_after: int = 4,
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
        p.line_spacing = 1.12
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
    border_color: Optional[RGBColor] = BORDER,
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
            Inches(0.042),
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
    value_size: int = 18,
) -> None:
    add_card(slide, left, top, width, height, fill_color=SURFACE, border_color=BORDER, accent_top=accent)
    add_textbox(slide, left + 0.08, top + 0.07, width - 0.16, 0.22, label, size=8.5, color=TEXT_DIM, bold=True)
    add_textbox(slide, left + 0.08, top + 0.28, width - 0.16, 0.36, value, size=value_size, color=accent, bold=True)
    if sub:
        add_textbox(slide, left + 0.08, top + 0.65, width - 0.16, 0.24, sub, size=8, color=TEXT_MUTED)


def add_picture_fit(
    slide,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_w: float,
    box_h: float,
    caption: Optional[str] = None,
    cap_height: float = 0.23,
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

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.92))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = BG_HEADER
    hdr.line.fill.background()

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.35), Inches(0.15), Inches(0.07), Inches(0.60))
    bar.fill.solid()
    bar.fill.fore_color.rgb = CYAN
    bar.line.fill.background()

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.91), Inches(13.333), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    add_textbox(slide, 0.52, 0.11, 8.0, 0.21, section_tag.upper(), size=8.5, color=CYAN, bold=True)
    add_textbox(slide, 0.52, 0.29, 11.8, 0.36, title, size=21, color=TEXT_PRIMARY, bold=True)
    add_textbox(slide, 0.52, 0.66, 12.2, 0.22, subtitle, size=9.5, color=TEXT_DIM)

    fline = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.4), Inches(7.14), Inches(12.533), Inches(0.01))
    fline.fill.solid()
    fline.fill.fore_color.rgb = BORDER
    fline.line.fill.background()

    add_textbox(
        slide,
        0.4,
        7.17,
        9.6,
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
    value_format: str = "0.000",
    max_scale: Optional[float] = None,
    min_scale: Optional[float] = None,
    cat_font_size: int = 8.5,
    val_font_size: int = 8.5,
    data_label_size: int = 7.5,
    legend_pos: XL_LEGEND_POSITION = XL_LEGEND_POSITION.TOP,
) -> None:
    chart.has_title = False
    chart.has_legend = show_legend
    if show_legend and chart.legend is not None:
        chart.legend.position = legend_pos
        chart.legend.include_in_layout = False
        chart.legend.font.name = FONT_NAME
        chart.legend.font.size = Pt(8.5)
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
    font_size: int = 9.5,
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
    title_size: int = 9.5,
    sub_size: int = 8,
) -> None:
    add_card(slide, left, top, width, height, fill_color=fill, border_color=accent, border_pt=1.1)
    if subtitle:
        add_textbox(
            slide, left + 0.06, top + 0.04, width - 0.12, height * 0.42,
            title, size=title_size, color=TEXT_PRIMARY, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
        )
        add_textbox(
            slide, left + 0.06, top + height * 0.44, width - 0.12, height * 0.50,
            subtitle, size=sub_size, color=TEXT_MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP,
        )
    else:
        add_textbox(
            slide, left + 0.06, top + 0.04, width - 0.12, height - 0.08,
            title, size=title_size, color=TEXT_PRIMARY, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
        )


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
# Exact 10-Slide Deck Builders
# ---------------------------------------------------------------------------

def build_slide_01(prs: Presentation) -> None:
    """Slide 1 — Title and Project Overview."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_DARK)

    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = CYAN
    top_bar.line.fill.background()

    add_card(slide, 0.55, 0.48, 6.45, 0.34, fill_color=RGBColor(0x0B, 0x25, 0x45), border_color=CYAN, border_pt=1.0)
    add_textbox(
        slide, 0.60, 0.50, 6.35, 0.30,
        "ACSC502 COMPUTER VISION  •  FINAL EVALUATION (PHASE 1 + PHASE 2)",
        size=9, color=CYAN, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
    )

    add_textbox(
        slide, 0.55, 1.00, 7.65, 1.50,
        "Intelligent PCB Defect Inspection System Using Classical and Intelligent Computer Vision",
        size=29, color=TEXT_PRIMARY, bold=True,
    )

    # One-sentence objective banner
    add_card(slide, 0.55, 2.66, 7.60, 0.96, fill_color=RGBColor(0x0B, 0x25, 0x45), border_color=BLUE)
    add_textbox(
        slide, 0.72, 2.74, 7.26, 0.80,
        "Objective: Build and rigorously benchmark a reproducible, multi-model AOI system that extends preserved Phase 1 OpenCV baselines "
        "with YOLO11n defect detection and normal-only PatchCore anomaly screening under strict leakage-free validation.",
        size=11, color=TEXT_MUTED, anchor=MSO_ANCHOR.MIDDLE,
    )

    # Academic & Team Metadata Card (Editable placeholders preserved)
    add_card(slide, 0.55, 3.82, 7.60, 2.68, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_bullets(
        slide, 0.74, 3.98, 7.22, 2.40,
        [
            ("College:", "East West Institute of Technology (EWIT), Bengaluru"),
            ("Department & Course:", "Department of AI & ML  |  Computer Vision [ACSC502]  |  Academic Year: 2026–27"),
            ("Students (Editable):", "[Student Name 1 — USN]   |   [Student Name 2 — USN]"),
            ("Additional Members:", "[Student Name 3 — USN]   |   [Student Name 4 — USN]  (Update before presentation)"),
            ("Repository & Branch:", "github.com/druvar-ai/cv_idi  (branch: phase2-multi-model)"),
            ("Hardware Environment:", "Windows 11 + Ubuntu WSL  |  NVIDIA RTX 4060 Laptop GPU (CUDA)"),
        ],
        size=11, space_after=6,
    )

    # Right Preview Panel
    add_card(slide, 8.40, 0.48, 4.42, 6.02, fill_color=BG_HEADER, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 8.55, 0.62, 4.12, 0.26, "DUAL-DOMAIN INSPECTION BENCHMARKS", size=10, color=CYAN, bold=True, align=PP_ALIGN.CENTER)
    add_picture_fit(slide, ASSETS_DIR / "test_yolo11_vis.png", 8.60, 0.98, 4.02, 2.60, "Module A: Bare PCB (DeepPCB + YOLO11n)")
    add_picture_fit(slide, SHOTS_DIR / "pcba_bounding_boxes.png", 8.60, 3.74, 4.02, 2.60, "Module B: Assembled PCBA (Classical SMT)")

    add_textbox(
        slide, 0.55, 7.17, 10.5, 0.24,
        "ACSC502 Computer Vision  |  Intelligent PCB Defect Inspection System (Phase 1 + Phase 2)  |  EWIT 2026–27",
        size=8, color=TEXT_DIM,
    )
    add_textbox(slide, 11.6, 7.17, 1.33, 0.24, f"Slide 1 / {TOTAL_SLIDES}", size=8, color=TEXT_DIM, bold=True, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = (
        "Introduce the project title, course (ACSC502), EWIT AI&ML department, and 1-sentence objective. "
        "Note for presenter: replace the bracketed student names and USNs on this slide before your viva. "
        "Emphasize that Phase 1 classical pipelines are preserved and Phase 2 extends Module A (Bare PCB) with "
        "YOLO11n and PatchCore evaluated strictly on a group-disjoint 332-pair DeepPCB test split."
    )


def build_slide_02(prs: Presentation) -> None:
    """Slide 2 — Problem Statement, Objectives and Literature."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 2, "01 • Problem, Objectives & Literature",
        "Problem Statement, Objectives and Literature Foundation",
        "Contrasting manual AOI limitations against Bare PCB/PCBA vision requirements, project goals, and verified literature.",
        "Walk evaluators through three linked points: (1) Bare PCB defects affect copper patterns whereas PCBA defects affect SMD placement; "
        "(2) handcrafted CV struggles with semantic generalization while manual checks fail under fatigue; "
        "(3) cite only verified papers/repos present in the project audits (Tang et al. DeepPCB, Roth et al. PatchCore, Ultralytics YOLO11, Pradhan NanoNets, Mineo et al. PCB-SAID, OpenCV).",
    )

    # Left Top: Problem Statement
    add_card(slide, 0.45, 1.08, 6.20, 2.78, fill_color=SURFACE, border_color=BORDER, accent_top=ROSE)
    add_textbox(slide, 0.62, 1.20, 5.86, 0.26, "Problem Statement: Manual & Domain Challenges", size=12.5, color=ROSE, bold=True)
    add_bullets(
        slide, 0.62, 1.52, 5.86, 2.22,
        [
            ("Bare PCB Defects:", "Open, short, mouse bite, spur, pin hole, and spurious copper jeopardize electrical continuity on high-density binary trace boards."),
            ("Assembled PCBA Anomalies:", "Missing, shifted, and rotated SMD components require XML nominal alignment and cross-correlation—distinct from bare copper subtraction."),
            ("Manual Inspection Limits:", "Human visual checks suffer fatigue, subjective tolerances, slow throughput, and lack quantitative box/score audit trails."),
        ],
        size=10, lead_color=ROSE, space_after=6,
    )

    # Left Bottom: Existing Approaches & Verified Literature
    add_card(slide, 0.45, 4.02, 6.20, 2.95, fill_color=SURFACE, border_color=BORDER, accent_top=BLUE)
    add_textbox(slide, 0.62, 4.14, 5.86, 0.26, "Existing Approaches & Verified Literature", size=12.5, color=BLUE, bold=True)
    add_bullets(
        slide, 0.62, 4.46, 5.86, 2.40,
        [
            ("Classical CV (Bradski, 2000 — OpenCV):", "Feature registration, morphological subtraction, and geometric rules; interpretable yet brittle on shape/alignment drift."),
            ("Supervised Detection (Tang et al., 2019; Ultralytics YOLO11):", "DeepPCB (arXiv:1902.06197, MIT) + single-stage YOLO11 anchor-free detector for high-speed 6-class localization."),
            ("Anomaly Screening (Roth et al., CVPR 2022 — PatchCore):", "ImageNet WideResNet patch memory bank + greedy coreset (arXiv:2106.08265) flagging structural novelty without defect labels."),
            ("PCBA Datasets:", "Pradhan NanoNets Benchmark (MIT, 60 XML parts); Mineo et al. (2023) PCB-SAID verified access-restricted."),
        ],
        size=9.5, lead_color=BLUE, space_after=5,
    )

    # Right Column: Project Objectives
    add_card(slide, 6.85, 1.08, 6.03, 5.89, fill_color=SURFACE, border_color=CYAN, accent_top=CYAN)
    add_textbox(slide, 7.05, 1.20, 5.63, 0.28, "Project Objectives (Phase 1 + Phase 2)", size=13, color=CYAN, bold=True)

    objectives = [
        ("1. Preserve Classical CV Baseline (Phase 1)", "Maintain deterministic Bare PCB (ORB-RANSAC + dual subtraction) and PCBA (NCC + central moments) pipelines plus SQLite/PDF reporting.", CYAN),
        ("2. Train Supervised Bare PCB Detector (Phase 2)", "Benchmark YOLO11n vs. YOLO11s on leakage-free DeepPCB splits and select the best accuracy/latency/footprint model.", EMERALD),
        ("3. Implement Normal-Only PatchCore Screener", "Construct a nominal template memory bank (WideResNet-50-2) producing image anomaly scores and localization heatmaps.", INDIGO),
        ("4. Calibrate Hybrid Evidence & Evaluate Fairly", "Correlate Classical CV, YOLO11n, and PatchCore without double-counting and benchmark Phase 1 vs. Phase 2 on identical disjoint test boards.", AMBER),
        ("5. Deliver Locally Deployable Streamlit AOI", "Integrate all modes into the 5-page web interface with offline SHA-256 weight checks, CPU fallback, and reproducible setup.", BLUE),
    ]
    oy = 1.60
    for otitle, odesc, ocol in objectives:
        add_card(slide, 7.05, oy, 5.63, 0.94, fill_color=SURFACE_ALT, border_color=ocol, border_pt=0.9)
        add_textbox(slide, 7.20, oy + 0.06, 5.33, 0.24, otitle, size=10.5, color=ocol, bold=True)
        add_textbox(slide, 7.20, oy + 0.32, 5.33, 0.56, odesc, size=9.2, color=TEXT_MUTED)
        oy += 1.04


def build_slide_03(prs: Presentation) -> None:
    """Slide 3 — Dataset and System Architecture."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 3, "02 • Dataset & System Architecture",
        "DeepPCB Dataset, Leakage-Free Splits and Multi-Model Architecture",
        "Strict master-board group separation across 1,500 DeepPCB pairs (quarantining 168 leaking upstream test pairs) and unified AOI routing.",
        "Explain the DeepPCB leakage fix clearly: upstream test.txt shared master board templates/groups with training. We quarantined those 168 overlapping test pairs so Train (775), Val (200), and Strict Test (332) have 0 shared board groups and 0 shared template hashes. Keep legacy curated holdout (25 pairs, group00041) strictly separate.",
    )

    # Left Top: Dataset & Split Table
    add_card(slide, 0.45, 1.08, 6.00, 3.62, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 1.18, 5.66, 0.26, "DeepPCB Benchmark & Group-Disjoint Split (MIT)", size=12, color=CYAN, bold=True)
    add_textbox(
        slide, 0.62, 1.44, 5.66, 0.36,
        "1,500 original 640×640 pairs (10,013 boxes, 6 classes: open, short, mouse_bite, spur, pin_hole, spurious_copper). Zero shared group IDs or image hashes across Train / Val / Strict Test.",
        size=9, color=TEXT_MUTED,
    )
    add_table_styled(
        slide, 0.60, 1.88, 5.70, 2.70,
        ["Split", "Pairs", "Boxes", "Master Groups / Policy"],
        [
            ["Train", "775", "5,508", "group00041, 13000, 20085, 92000 (773 uniq)"],
            ["Validation", "200", "1,185", "group44000, 50600, 77000 (Model/thr sel.)"],
            ["Strict Test", "332", "2,095", "group12000, 12100, 12300, 90100 (Untouched)"],
            ["Quarantined", "168", "1,045", "Excluded (shared upstream test groups)"],
            ["Curated Holdout*", "25", "180", "group00041 — Legacy Phase 1 check ONLY"],
        ],
        col_widths=[1.25, 0.58, 0.68, 3.19],
        font_size=8.8,
        highlight_row=2,
    )

    # Left Bottom: Genuine Template vs Test Sample
    add_card(slide, 0.45, 4.84, 6.00, 2.13, fill_color=SURFACE, border_color=BORDER)
    add_picture_fit(slide, ASSETS_DIR / "deeppcb_template_sample.png", 0.60, 4.94, 2.75, 1.92, "Template (*_temp.jpg, Nominal)")
    add_picture_fit(slide, ASSETS_DIR / "deeppcb_test_gt_sample.png", 3.52, 4.94, 2.75, 1.92, "Test (*_test.jpg, Board 90100009, 13 GT)")

    # Right Column: Overall Phase 1 + Phase 2 Editable Architecture
    add_card(slide, 6.65, 1.08, 6.23, 5.89, fill_color=SURFACE, border_color=BLUE, accent_top=BLUE)
    add_textbox(slide, 6.82, 1.20, 5.88, 0.26, "Integrated Phase 1 + Phase 2 Architecture", size=12.5, color=BLUE, bold=True)

    add_flow_box(slide, 6.85, 1.56, 2.75, 0.72, "1. Input & Validator", "Upload / Benchmark Pair\n32–8192 px, Contrast >= 8.0", CYAN)
    add_arrow(slide, 9.66, 1.80, 0.26, 0.22)
    add_flow_box(slide, 9.98, 1.56, 2.70, 0.72, "2. Domain Router", "Bare PCB (Module A)\nvs. Assembled PCBA (Mod B)", BLUE)

    # Module A sub-box
    add_card(slide, 6.85, 2.44, 5.83, 2.28, fill_color=SURFACE_ALT, border_color=CYAN)
    add_textbox(slide, 7.00, 2.52, 5.53, 0.24, "Module A — Bare PCB (4 Selectable Inspection Modes)", size=10, color=CYAN, bold=True)
    add_flow_box(slide, 7.00, 2.82, 1.76, 0.90, "YOLO11n [Default]", "6-class supervised\n9.18 ms | 5.25 MB", EMERALD, SURFACE, 9, 8)
    add_flow_box(slide, 8.88, 2.82, 1.76, 0.90, "PatchCore", "Normal-only screen\n18.12 MB | Heatmap", INDIGO, SURFACE, 9, 8)
    add_flow_box(slide, 10.76, 2.82, 1.76, 0.90, "Classical CV", "Phase 1 OpenCV\nDual diff + CCA", BLUE, SURFACE, 9, 8)
    add_flow_box(slide, 7.00, 3.82, 5.52, 0.76, "Experimental Hybrid Engine + Decision Arbitration", "Spatial correlation (IoU >= 0.25) -> Unified PASS / FAIL / REVIEW", AMBER, SURFACE, 9.5, 8)

    # Module B sub-box
    add_card(slide, 6.85, 4.84, 5.83, 1.12, fill_color=SURFACE_ALT, border_color=AMBER)
    add_textbox(slide, 7.00, 4.92, 5.53, 0.22, "Module B — Assembled PCBA (Classical SMT Retained)", size=10, color=AMBER, bold=True)
    add_textbox(
        slide, 7.00, 5.18, 5.53, 0.70,
        "• Homography alignment + 60 XML ROIs + Normalized Cross-Correlation (±24 px) + Central Moments Δθ.\n"
        "• PCBA Deep Learning & Siamese deferred (insufficient independent training boards/pairs).",
        size=8.8, color=TEXT_MUTED,
    )

    add_flow_box(slide, 6.85, 6.08, 5.83, 0.72, "3. Reporting & Persistence Layer", "Annotated Overlays • Source Attribution • SQLite History • PDF / CSV / JSON", INDIGO)


def build_slide_04(prs: Presentation) -> None:
    """Slide 4 — Phase 1: Classical Computer Vision."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 4, "03 • Phase 1 Classical CV",
        "Phase 1: Classical Computer Vision Methodology",
        "Deterministic image preprocessing, ORB-RANSAC alignment, dual-polarity subtraction, and PCBA component matching.",
        "Walk through both Phase 1 inspection paths with exact parameters verified in computer_vision_methodology.md: "
        "Gaussian 5x5 + Median 3x3 + CLAHE + Otsu -> ORB (1500 keypoints, Lowe 0.75, RANSAC) -> Bare PCB dual-polarity subtraction & 8-connectivity CCA -> PCBA homography, 60 XML ROIs, ±24 px NCC, and central moments orientation.",
    )

    # Left Column: 3 structured technical cards
    add_card(slide, 0.45, 1.08, 5.30, 1.48, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 1.18, 4.96, 0.24, "1. Shared Validation & Preprocessing", size=11.5, color=CYAN, bold=True)
    add_bullets(
        slide, 0.62, 1.46, 4.96, 1.02,
        [
            ("Input Checks:", "Dimension sanity (32–8192 px), contrast std >= 8.0, format validation."),
            ("Enhancement:", "Gaussian blur (5×5, σ=1.0), Median (3×3), CLAHE local contrast, and Otsu adaptive binarization."),
        ],
        size=9.5, space_after=4,
    )

    add_card(slide, 0.45, 2.70, 5.30, 2.22, fill_color=SURFACE, border_color=BORDER, accent_top=BLUE)
    add_textbox(slide, 0.62, 2.80, 4.96, 0.24, "2. Module A — Bare PCB Pipeline", size=11.5, color=BLUE, bold=True)
    add_bullets(
        slide, 0.62, 3.08, 4.96, 1.75,
        [
            ("ORB-RANSAC Registration:", "1,500 ORB keypoints + Lowe ratio 0.75 + RANSAC homography (flags poor alignment to REVIEW)."),
            ("Dual-Polarity Subtraction:", "Deficit (Ref−Test: open, mouse_bite, pin_hole) vs. Excess (Test−Ref: short, spur, spurious_copper)."),
            ("Morphology, Contours & CCA:", "8-connectivity connected components (>= 12 px), contours, aspect ratio/solidity/bridge topology rules."),
        ],
        size=9.5, lead_color=BLUE, space_after=5,
    )

    add_card(slide, 0.45, 5.06, 5.30, 1.91, fill_color=SURFACE, border_color=BORDER, accent_top=EMERALD)
    add_textbox(slide, 0.62, 5.16, 4.96, 0.24, "3. Module B — PCBA Component Pipeline", size=11.5, color=EMERALD, bold=True)
    add_bullets(
        slide, 0.62, 5.44, 4.96, 1.44,
        [
            ("Board Alignment & XML ROIs:", "Homography macro alignment + 60 XML expected SMD regions."),
            ("NCC & Central Moments:", "Normalized Cross-Correlation (±24 px search) measures Missing & Shifted parts; μ₂₀, μ₀₂, μ₁₁ central moments estimate Δθ rotation."),
        ],
        size=9.5, lead_color=EMERALD, space_after=5,
    )

    # Right: Genuine 2x2 Intermediate Outputs
    add_picture_fit(slide, SHOTS_DIR / "bare_pcb_aligned.png", 5.95, 1.08, 3.38, 2.86, "1. Bare PCB: ORB-RANSAC Aligned Test")
    add_picture_fit(slide, SHOTS_DIR / "bare_pcb_difference.png", 9.50, 1.08, 3.38, 2.86, "2. Bare PCB: Dual-Polarity Difference")
    add_picture_fit(slide, SHOTS_DIR / "bare_pcb_bounding_boxes.png", 5.95, 4.10, 3.38, 2.87, "3. Bare PCB: Deterministic Rule Boxes")
    add_picture_fit(slide, SHOTS_DIR / "pcba_bounding_boxes.png", 9.50, 4.10, 3.38, 2.87, "4. PCBA: SMT Missing / Shifted / Rotated")


def build_slide_05(prs: Presentation) -> None:
    """Slide 5 — Phase 1 Results and Limitations."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 5, "03 • Phase 1 Classical CV",
        "Phase 1 Classical CV Results and Limitations",
        "Strict group-disjoint testing exposes severe semantic classification errors despite high raw localization recall.",
        "Explain the three strict 332-pair metrics clearly: Localization F1 = 0.6791 (Recall 0.9594, Precision 0.5255), Class-Aware F1 = 0.3676 (2,737 FPs!), Median latency = 362.68 ms. Keep the separate legacy 25-pair curated F1 = 0.8241 explicitly labeled so evaluators do not confuse it with generalization.",
    )

    # Top KPI Strip
    kpis = [
        ("LOCALIZATION F1 (STRICT)", "0.6791", "P=0.5255 | R=0.9594 (n=332)", BLUE),
        ("CLASS-AWARE F1 (STRICT)", "0.3676", "TP=1,088 | FP=2,737 | FN=1,007", ROSE),
        ("MEDIAN LATENCY (CPU)", "362.68 ms", "~2.8 FPS (ORB+Morph+CCA)", AMBER),
        ("MEAN MATCHED IoU", "0.6759", "50 Normal FPR = 0.00", CYAN),
        ("LEGACY CURATED PROTOCOL*", "0.8241 (Loc)", "25 samples, grp00041 (Not strict)", INDIGO),
    ]
    kx = 0.45
    for lbl, val, sub, acc in kpis:
        add_kpi_card(slide, kx, 1.06, 2.40, 0.96, lbl, val, sub, acc, value_size=17)
        kx += 2.51

    # Left: Genuine Screenshots (Strict Classical Failure + App PCBA Output)
    add_card(slide, 0.45, 2.16, 6.75, 4.82, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 2.28, 6.40, 0.24, "Genuine Phase 1 Inspection Outputs (Strict Bare PCB & Live UI)", size=11.5, color=CYAN, bold=True)
    add_picture_fit(slide, ASSETS_DIR / "test_classical_vis.png", 0.62, 2.62, 2.82, 3.05, "Strict Test 90100009: Mislabels spur/mouse_bite")
    add_picture_fit(slide, ASSETS_DIR / "ui_page3_pcba.png", 3.58, 2.86, 3.46, 2.55, "Live PCBA UI Run (14 anomalies, 60 parts)")
    add_textbox(
        slide, 0.62, 5.84, 6.40, 0.96,
        "Legacy Note*: Separate Phase 1 evaluators reported Localization F1 = 0.8241 on 25 curated Bare PCB pairs (Win OpenCV 5.0.0.93, overlapping group00041) and F1 = 0.6429 on 60 PCBA parts (9 TP, 41 TN, 5 FP, 5 FN).",
        size=8.8, color=TEXT_DIM,
    )

    # Right: Why Phase 2 Was Needed
    add_card(slide, 7.38, 2.16, 5.50, 4.82, fill_color=SURFACE, border_color=ROSE, accent_top=ROSE)
    add_textbox(slide, 7.56, 2.28, 5.14, 0.26, "Why Phase 2 Intelligent Vision Was Needed", size=12.5, color=ROSE, bold=True)
    add_bullets(
        slide, 7.56, 2.64, 5.14, 4.20,
        [
            ("1. Edge Registration Noise (2,737 FPs):", "Sub-pixel ORB-RANSAC alignment drift produces trace-edge residuals, halving Localization Precision (0.5255) across unseen boards."),
            ("2. Brittle Handcrafted Rules (0.3676 Class F1):", "Geometric heuristics collapse on fine semantic distinctions—for instance mouse_bite Class F1 = 0.0285 and open Class F1 = 0.1815."),
            ("3. No Out-of-Distribution Signal:", "Fixed difference thresholds cannot learn nominal layout distributions to screen unforeseen defects without labeled examples."),
            ("4. Slow Sequential Throughput (362.68 ms):", "CPU-bound morphological + CCA loops run at ~2.8 FPS, motivating GPU-accelerated YOLO11n inference (~9.18 ms)."),
        ],
        size=10, lead_color=ROSE, space_after=9,
    )


def build_slide_06(prs: Presentation) -> None:
    """Slide 6 — Phase 2: Intelligent Models."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 6, "04 • Phase 2 Intelligent Models",
        "Phase 2: YOLO11n, PatchCore and Hybrid Correlation Design",
        "Validation-driven model selection, normal-only coreset anomaly screening, and calibrated multi-model arbitration.",
        "Summarize the three Bare PCB intelligent mechanisms cleanly and highlight the val-based YOLO11n selection over YOLO11s. Explicitly state that PCBA deep learning and Siamese learning were deferred because available PCBA datasets lack independent training pairs.",
    )

    # Top Row: 3 Model Cards
    add_card(slide, 0.45, 1.08, 4.02, 3.05, fill_color=SURFACE, border_color=EMERALD, accent_top=EMERALD)
    add_textbox(slide, 0.60, 1.18, 3.72, 0.26, "1. YOLO11n (Selected Default)", size=12, color=EMERALD, bold=True)
    add_bullets(
        slide, 0.60, 1.48, 3.72, 2.55,
        [
            ("Architecture:", "Single-stage anchor-free detector predicting 6 DeepPCB classes (640×640, RTX 4060)."),
            ("Training:", "AdamW, cosine LR, batch=16, seed=42, early stopped Epoch 40 (patience=12); conf=0.45 on Val."),
            ("Selection vs YOLO11s (Val n=200):", "Higher Class F1 (0.8638 vs 0.8453), 3.5× smaller weights (5.25 vs 18.29 MB), half VRAM (55.8 MB)."),
        ],
        size=9.2, lead_color=EMERALD, space_after=5,
    )

    add_card(slide, 4.65, 1.08, 4.02, 3.05, fill_color=SURFACE, border_color=INDIGO, accent_top=INDIGO)
    add_textbox(slide, 4.80, 1.18, 3.72, 0.26, "2. PatchCore (Anomaly Screener)", size=12, color=INDIGO, bold=True)
    add_bullets(
        slide, 4.80, 1.48, 3.72, 2.55,
        [
            ("Backbone & Patches:", "ImageNet WideResNet-50-2 (layer1+layer2, 320×320) -> 3×3 pooled 768-dim L2-norm embeddings."),
            ("Normal-Only Memory Bank:", "Trained exclusively on 773 unique normal templates; 1% greedy coreset (12,368 patches, 18.12 MB)."),
            ("Scoring & Scope:", "k=9 NN distance + σ=4.0 heatmap (thr=0.397429). Detects novelty ONLY—not 6-class taxonomy."),
        ],
        size=9.2, lead_color=INDIGO, space_after=5,
    )

    add_card(slide, 8.85, 1.08, 4.03, 3.05, fill_color=SURFACE, border_color=AMBER, accent_top=AMBER)
    add_textbox(slide, 9.00, 1.18, 3.73, 0.26, "3. Hybrid Correlation (Experimental)", size=12, color=AMBER, bold=True)
    add_bullets(
        slide, 9.00, 1.48, 3.73, 2.55,
        [
            ("Evidence Correlation:", "Runs Classical CV + YOLO11n + PatchCore; merges overlapping boxes (IoU >= 0.25 or containment IoU >= 0.05) to avoid double-counting."),
            ("Val-Calibrated Arbitration:", "Keeps uncorroborated YOLO if conf >= 0.55; promotes CV-only blobs if PatchCore local ratio >= 1.15."),
            ("Verdict Logic:", "Retains per-detection source tag without converting anomaly score into class probability."),
        ],
        size=9.2, lead_color=AMBER, space_after=5,
    )

    # Bottom Left: Genuine YOLO11n Training Curves
    add_picture_fit(slide, YOLO_RUN_DIR / "results.png", 0.45, 4.26, 6.20, 2.72, "Genuine YOLO11n Training & Validation Curves (yolo11n_e50, Stopped Epoch 40)")

    # Bottom Right: Explicit PCBA DL & Siamese Deferral Card
    add_card(slide, 6.85, 4.26, 6.03, 2.72, fill_color=RGBColor(0x2B, 0x1E, 0x1A), border_color=ROSE, accent_top=ROSE)
    add_textbox(slide, 7.03, 4.38, 5.66, 0.28, "PCBA Deep Learning & Siamese Status: Explicitly Deferred", size=12, color=ROSE, bold=True)
    add_bullets(
        slide, 7.03, 4.72, 5.66, 2.15,
        [
            ("PCBA PatchCore Deferred:", "Available open PCBA benchmark provides only 1 nominal + 1 defective board; PCB-SAID is access-restricted. Insufficient independent normal boards to model PCBA appearance."),
            ("Siamese Network Deferred:", "Insufficient labeled normal/defective component ROI pairs for contrastive or triplet training without inventing labels."),
            ("Preserved Architecture:", "Existing Classical SMT CV (Homography + XML + NCC + Moments) retained for Module B with clean extension interfaces."),
        ],
        size=9.5, lead_color=ROSE, space_after=6,
    )


def build_slide_07(prs: Presentation) -> None:
    """Slide 7 — Phase 2 Results."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 7, "05 • Phase 2 Quantitative Results",
        "Phase 2 Results on Strict Disjoint Test Set (n = 332 Pairs)",
        "Verified detection, anomaly screening, and hybrid metrics across 2,095 GT bare PCB defects and 332 normal templates.",
        "Walk through all requested Phase 2 numbers carefully: YOLO11n mAP@0.5=0.9674, mAP@0.5:0.95=0.7572, Class F1=0.9324, P=0.9048, R=0.9618, 9.18ms; "
        "PatchCore AUROC=0.7848, F1=0.6806, FPR=0.2319 (no pixel masks available in DeepPCB); Hybrid Class F1=0.9358, 421.47ms.",
    )

    # Left Column: Exact Metric Cards per Model
    add_card(slide, 0.45, 1.08, 4.65, 2.48, fill_color=SURFACE, border_color=EMERALD, accent_top=EMERALD)
    add_textbox(slide, 0.62, 1.18, 4.30, 0.24, "YOLO11n (Strict Test: 332 Pairs, 2,095 GT)", size=11.5, color=EMERALD, bold=True)
    add_bullets(
        slide, 0.62, 1.46, 4.30, 2.02,
        [
            ("mAP@0.5 / mAP@0.5:0.95:", "0.9674  /  0.7572"),
            ("Class-Aware F1 / Loc F1:", "0.9324  /  0.9417  (TP=2,015, FP=212, FN=80)"),
            ("Precision / Recall:", "0.9048  /  0.9618  (Mean IoU = 0.8680)"),
            ("Median Latency:", "9.18 ms  (~108.9 FPS on RTX 4060 GPU)"),
        ],
        size=9.5, lead_color=EMERALD, space_after=5,
    )

    add_card(slide, 0.45, 3.68, 4.65, 1.72, fill_color=SURFACE, border_color=INDIGO, accent_top=INDIGO)
    add_textbox(slide, 0.62, 3.78, 4.30, 0.24, "PatchCore (332 Normal vs. 332 Defective)", size=11.5, color=INDIGO, bold=True)
    add_bullets(
        slide, 0.62, 4.06, 4.30, 1.28,
        [
            ("Image AUROC / F1:", "0.7848  /  0.6806  (thr=0.397429, 21.41 ms)"),
            ("Normal-Board FPR:", "0.2319  (Sens=0.6355, Spec=0.7681, P=0.7326)"),
            ("Pixel AUROC / AUPRO:", "N/A (DeepPCB lacks pixel-level masks)."),
        ],
        size=9.5, lead_color=INDIGO, space_after=4,
    )

    add_card(slide, 0.45, 5.52, 4.65, 1.46, fill_color=SURFACE, border_color=AMBER, accent_top=AMBER)
    add_textbox(slide, 0.62, 5.62, 4.30, 0.24, "Hybrid Engine (Experimental, n = 332)", size=11.5, color=AMBER, bold=True)
    add_bullets(
        slide, 0.62, 5.90, 4.30, 1.02,
        [
            ("Class-Aware F1 / Loc F1:", "0.9358  /  0.9451  (P=0.9121, R=0.9609)"),
            ("Latency & Decisions:", "421.47 ms (~2.2 FPS)  |  285 FAIL, 47 REVIEW, 0 PASS; 50/50 Normal PASS."),
        ],
        size=9.5, lead_color=AMBER, space_after=4,
    )

    # Right Top: Native Editable Per-Class YOLO11n Chart
    add_card(slide, 5.28, 1.08, 7.60, 3.12, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 5.45, 1.18, 7.26, 0.24, "YOLO11n Per-Class Strict Test Performance (conf=0.45, IoU>=0.33)", size=11.5, color=CYAN, bold=True)
    chart_data = CategoryChartData()
    chart_data.categories = ["open", "short", "mouse_bite", "spur", "pin_hole", "spurious_cp"]
    chart_data.add_series("Class-Aware F1", (0.9548, 0.8468, 0.9573, 0.9681, 0.9191, 0.9401))
    chart_data.add_series("AP@0.5", (0.9797, 0.8778, 0.9867, 0.9853, 0.9933, 0.9818))
    cframe = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(5.36), Inches(1.44), Inches(7.42), Inches(2.68), chart_data
    )
    style_chart(cframe.chart, [EMERALD, CYAN], show_legend=True, value_format="0.000", max_scale=1.08, min_scale=0.60, cat_font_size=8.5, data_label_size=7.5)

    # Right Bottom: Genuine Detection & Heatmap Visualizations
    add_card(slide, 5.28, 4.32, 7.60, 2.66, fill_color=SURFACE, border_color=BORDER)
    add_picture_fit(slide, ASSETS_DIR / "test_yolo11_vis.png", 5.42, 4.42, 2.36, 2.46, "YOLO11n (14 Dets)")
    add_picture_fit(slide, ASSETS_DIR / "test_patchcore_heatmap.png", 7.90, 4.42, 2.36, 2.46, "PatchCore (Score=0.430)")
    add_picture_fit(slide, ASSETS_DIR / "test_hybrid_vis.png", 10.38, 4.42, 2.36, 2.46, "Hybrid [PC+CV+PC] (14)")


def build_slide_08(prs: Presentation) -> None:
    """Slide 8 — Phase 1 vs Phase 2 Comparison."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 8, "06 • Phase 1 vs. Phase 2 Comparison",
        "Phase 1 vs. Phase 2 Quantitative Comparison",
        "Controlled head-to-head benchmark across identical 332 unseen-group test boards (IoU >= 0.33, identical resolution and GPU/CPU timing).",
        "Emphasize three decisive conclusions: (1) YOLO11n boosts Class-Aware F1 from 0.3676 to 0.9324 (+56.5 pts) while running ~39.5x faster than Classical CV; "
        "(2) Hybrid only adds +0.34% F1 over YOLO11n at ~46x latency, so YOLO11n is the best practical deployment choice; (3) PatchCore AUROC (0.7848) is kept separate from detection F1.",
    )

    # Left: Native Editable Comparison Chart
    add_card(slide, 0.45, 1.08, 5.65, 4.46, fill_color=SURFACE, border_color=BORDER, accent_top=CYAN)
    add_textbox(slide, 0.62, 1.20, 5.30, 0.24, "Strict Test Detection F1 Comparison (n = 332 Pairs)", size=11.5, color=CYAN, bold=True)
    chart_data = CategoryChartData()
    chart_data.categories = ["Phase 1:\nClassical CV", "Phase 2:\nYOLO11n", "Phase 2:\nHybrid (Exp.)"]
    chart_data.add_series("Localization F1 (Class-Agnostic)", (0.6791, 0.9417, 0.9451))
    chart_data.add_series("Class-Aware F1 (6 Classes)", (0.3676, 0.9324, 0.9358))
    cframe = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.48), Inches(5.45), Inches(3.96), chart_data
    )
    style_chart(cframe.chart, [BLUE, EMERALD], show_legend=True, value_format="0.000", max_scale=1.08, min_scale=0.0, cat_font_size=9.5, data_label_size=9)

    # Right Top: Requested Comparison Table
    add_table_styled(
        slide, 6.28, 1.08, 6.60, 2.38,
        ["Approach", "Loc F1", "Class-Aware F1", "Median Latency", "FPS", "Status"],
        [
            ["Classical CV", "0.6791", "0.3676", "362.68 ms", "2.8", "Baseline"],
            ["YOLO11n", "0.9417", "0.9324", "9.18 ms", "108.9", "BEST DEFAULT"],
            ["Hybrid (Exp.)", "0.9451", "0.9358", "421.47 ms", "2.2", "Audit Only"],
        ],
        col_widths=[1.30, 0.85, 1.25, 1.28, 0.68, 1.24],
        font_size=9.5,
        highlight_row=1,
    )

    # Right Middle: Key Engineering Takeaways
    add_card(slide, 6.28, 3.60, 6.60, 1.94, fill_color=SURFACE, border_color=EMERALD, accent_top=EMERALD)
    add_textbox(slide, 6.45, 3.70, 6.26, 0.24, "Deployment & Architectural Takeaways", size=11.5, color=EMERALD, bold=True)
    add_bullets(
        slide, 6.45, 3.98, 6.26, 1.48,
        [
            ("Best Practical Balance — YOLO11n:", "Improves Class-Aware F1 by +56.48 percentage points over Classical CV and cuts latency 39.5× (9.18 ms)."),
            ("Hybrid Trade-Off:", "Adds only +0.34% F1 over YOLO11n while incurring a 45.9× latency penalty (421.47 ms) -> keep experimental."),
            ("PatchCore Role:", "Reports image anomaly AUROC = 0.7848 (FPR = 0.2319); complementary novelty screener, NOT a 6-class classifier."),
        ],
        size=9.3, lead_color=EMERALD, space_after=4,
    )

    # Bottom Protocol Clarification Banner
    add_card(slide, 0.45, 5.68, 12.43, 1.30, fill_color=RGBColor(0x2B, 0x1E, 0x1A), border_color=AMBER, accent_top=AMBER)
    add_textbox(slide, 0.65, 5.78, 12.03, 0.24, "Evaluation Protocol & Metric Compatibility Rules", size=10.5, color=AMBER, bold=True)
    add_textbox(
        slide, 0.65, 6.06, 12.03, 0.84,
        "• Matching Protocol: Greedy 1-to-1 IoU >= 0.33 matching across all 332 disjoint test pairs (2,095 GT boxes); warm-up runs preceded median timing.\n"
        "• Metric Separation: Localization F1 ignores class labels; Class-Aware F1 requires exact class match; PatchCore Image AUROC cannot be plotted vs. detection F1.\n"
        "• Legacy Isolation: Separate curated 25-sample Classical CV check (F1 = 0.8241, group00041) is excluded from this strict generalization table.",
        size=8.8, color=TEXT_MUTED,
    )


def build_slide_09(prs: Presentation) -> None:
    """Slide 9 — Application Demonstration."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 9, "07 • Application Demonstration",
        "Application Demonstration: Integrated Streamlit AOI Workbench",
        "Live captures from http://127.0.0.1:8502 demonstrating end-to-end inspection of uploaded / benchmark PCB image pairs.",
        "Walk through the UI captures generated from the running Streamlit app. Explicitly state that the system operates on uploaded image pairs and curated benchmark samples offline—NOT a live factory camera feed.",
    )

    # Top Workflow + Uploaded Image Scope Pill
    add_flow_box(
        slide, 0.45, 1.04, 8.75, 0.44,
        "Workflow:  1. Input Pair  →  2. Processing & Alignment  →  3. Model Inspection  →  4. PASS/FAIL/REVIEW  →  5. SQLite + Report",
        "", CYAN, BG_HEADER, 9.2,
    )
    add_flow_box(
        slide, 9.35, 1.04, 3.53, 0.44,
        "Scope: Uploaded / Local Images Only (No Live Camera)",
        "", AMBER, RGBColor(0x2B, 0x1E, 0x1A), 8.8,
    )

    # Top Row: Bare PCB Inspector + PCBA Inspector
    add_picture_fit(slide, ASSETS_DIR / "ui_page2_bare_pcb.png", 0.45, 1.58, 6.12, 2.86, "Bare PCB Inspector (Mode Selection, CUDA Latency, 12 YOLO11 Detections)")
    add_picture_fit(slide, ASSETS_DIR / "ui_page3_pcba.png", 6.76, 1.58, 6.12, 2.86, "Assembled PCBA Inspector (60 XML Components, Missing/Shifted/Rotated)")

    # Bottom Row: Dashboard, History, System Info
    add_picture_fit(slide, ASSETS_DIR / "ui_page1_dashboard.png", 0.45, 4.56, 4.02, 2.44, "Executive Dashboard (Yield & Latency Telemetry)")
    add_picture_fit(slide, ASSETS_DIR / "ui_page4_history.png", 4.66, 4.56, 4.02, 2.44, "Inspection History (SQLite Audit Trail + CSV/PDF)")
    add_picture_fit(slide, ASSETS_DIR / "ui_page5_system_info.png", 8.86, 4.56, 4.02, 2.44, "System Info (Architecture, Models & Specs)")


def build_slide_10(prs: Presentation) -> None:
    """Slide 10 — Conclusion, Limitations and Future Scope."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 10, "08 • Conclusion, Limitations & Viva",
        "Conclusion, Limitations, Future Scope and Verified References",
        "Summary of validated outcomes, honest engineering boundaries, future roadmap, citations, and viva readiness.",
        "Provide a balanced executive close covering the ACSC502 evaluation rubric: completed Classical+YOLO11n+PatchCore system, YOLO11n practical default selection, PCBA/PatchCore/hardware limitations, concrete future work, and verified references.",
    )

    # Top-Left: Completed System & Model Roles
    add_card(slide, 0.45, 1.06, 6.08, 2.92, fill_color=SURFACE, border_color=EMERALD, accent_top=EMERALD)
    add_textbox(slide, 0.62, 1.16, 5.74, 0.26, "1. Completed System & Model Roles", size=12, color=EMERALD, bold=True)
    add_bullets(
        slide, 0.62, 1.46, 5.74, 2.44,
        [
            ("Preserved Phase 1 Baseline:", "Classical Bare PCB and PCBA SMT pipelines retained with full SQLite auditability and JSON/CSV/PDF exports."),
            ("YOLO11n — Practical Default:", "Strict test mAP@0.5 = 0.9674, Class F1 = 0.9324, 9.18 ms (108.9 FPS), 5.25 MB weights — best accuracy/latency balance."),
            ("PatchCore & Hybrid Roles:", "PatchCore (AUROC = 0.7848) provides normal-only anomaly screening; Hybrid (F1 = 0.9358, 421.47 ms) remains experimental."),
            ("QA & Licensing Compliance:", "44 automated unit tests passing, SHA-256 weight checks, Ultralytics AGPL-3.0 + DeepPCB MIT notices."),
        ],
        size=10, lead_color=EMERALD, space_after=6,
    )

    # Bottom-Left: Current Limitations
    add_card(slide, 0.45, 4.12, 6.08, 2.86, fill_color=SURFACE, border_color=ROSE, accent_top=ROSE)
    add_textbox(slide, 0.62, 4.22, 5.74, 0.26, "2. Current Limitations (Verified Boundaries)", size=12, color=ROSE, bold=True)
    add_bullets(
        slide, 0.62, 4.52, 5.74, 2.38,
        [
            ("PCBA Deep Learning & Siamese Deferred:", "Open PCBA set offers only 1 ref + 1 test board (PCB-SAID restricted); insufficient pairs for DL/Siamese training."),
            ("PatchCore FPR & Mask Limits:", "23.19% normal-board FPR on unseen layouts; DeepPCB lacks pixel masks for pixel AUROC/AUPRO."),
            ("Hybrid Compute Cost:", "Running ORB-RANSAC + WideResNet-50-2 makes Hybrid ~46× slower than YOLO11n."),
            ("No Live Industrial Hardware:", "Operates on uploaded/benchmark images; no live camera, PLC trigger, conveyor, or robotic sorter."),
        ],
        size=10, lead_color=ROSE, space_after=6,
    )

    # Top-Right: Future Scope
    add_card(slide, 6.72, 1.06, 6.16, 2.55, fill_color=SURFACE, border_color=CYAN, accent_top=CYAN)
    add_textbox(slide, 6.90, 1.16, 5.80, 0.26, "3. Future Scope", size=12, color=CYAN, bold=True)
    add_bullets(
        slide, 6.90, 1.46, 5.80, 2.08,
        [
            ("Multi-Board PCBA Collection:", "Acquire diverse optical SMD images covering bridges and tombstones to train PCBA DL & Siamese models."),
            ("Lower-FPR Anomaly Screening:", "Explore multi-scale tiling and tighter nominal feature calibration to reduce PatchCore false positives."),
            ("Speed & Edge Deployment:", "Accelerate Hybrid registration via GPU and benchmark ONNX/TensorRT edge inference under real factory lighting."),
        ],
        size=10, lead_color=CYAN, space_after=7,
    )

    # Bottom-Right: Verified References + Q&A Banner
    add_card(slide, 6.72, 3.74, 6.16, 3.24, fill_color=SURFACE, border_color=BLUE, accent_top=BLUE)
    add_textbox(slide, 6.90, 3.84, 5.80, 0.24, "4. Verified References & Q&A", size=12, color=BLUE, bold=True)
    add_bullets(
        slide, 6.90, 4.12, 5.80, 1.98,
        [
            ("[1] DeepPCB:", "Tang et al. (2019), arXiv:1902.06197, github.com/tangsanli5201/DeepPCB (MIT)."),
            ("[2] PatchCore:", "Roth et al. (CVPR 2022), arXiv:2106.08265; WideResNet-50-2 IMAGENET1K_V1."),
            ("[3] YOLO11:", "Ultralytics YOLO11 Framework (docs.ultralytics.com/models/yolo11/, AGPL-3.0)."),
            ("[4] PCBA & CV:", "Pradhan NanoNets PCBA (MIT); Mineo et al. (2023) PCB-SAID; Bradski (2000) OpenCV."),
        ],
        size=9.5, lead_color=BLUE, space_after=5, bullet_char="",
    )
    add_card(slide, 6.90, 6.14, 5.80, 0.72, fill_color=RGBColor(0x0B, 0x25, 0x45), border_color=CYAN)
    add_textbox(
        slide, 7.00, 6.18, 5.60, 0.64,
        "Thank You! Ready for Questions & Live Demonstration\ngithub.com/druvar-ai/cv_idi  (branch: phase2-multi-model)",
        size=10, color=TEXT_PRIMARY, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
    )


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    builders = [
        build_slide_01,
        build_slide_02,
        build_slide_03,
        build_slide_04,
        build_slide_05,
        build_slide_06,
        build_slide_07,
        build_slide_08,
        build_slide_09,
        build_slide_10,
    ]
    assert len(builders) == TOTAL_SLIDES
    for fn in builders:
        fn(prs)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Generated {OUT_PPTX} with {len(prs.slides)} slides.")


if __name__ == "__main__":
    main()
