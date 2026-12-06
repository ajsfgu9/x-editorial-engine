"""Lightweight 1200x675 Dark-Mode X-Native PNG Visual Card Generator (Pillow).

Renders high-contrast, publication-grade infographic cards engineered for X feed
stopping power, photo-expand dwell time, and copy-link/DM shareability — with
minimal RAM footprint (<15 MB) so it runs smoothly on a 1 GB Ubuntu VPS.
"""

from __future__ import annotations

import logging
import os
import textwrap
from typing import Any

from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger(__name__)

CARD_WIDTH = 1200
CARD_HEIGHT = 675

BG_COLOR = (11, 16, 27)         # Deep slate-navy
PANEL_COLOR = (20, 29, 46)      # Elevated dark card
BORDER_COLOR = (45, 62, 92)     # Crisp muted border
TEXT_PRIMARY = (241, 245, 249)  # Off-white
TEXT_SECONDARY = (156, 174, 200)
TEXT_MUTED = (110, 128, 155)

ACCENT_BY_ARCHETYPE: dict[str, tuple[int, int, int]] = {
    "benchmark_shock": (56, 189, 248),        # Cyan
    "supply_chain_alpha": (16, 185, 129),     # Emerald
    "contrarian_bottleneck": (245, 158, 11),  # Amber
    "david_vs_goliath": (244, 63, 94),        # Rose
    "architecture_breakdown": (129, 140, 248),# Indigo
}

FONT_CANDIDATES_BOLD = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)
FONT_CANDIDATES_REGULAR = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = FONT_CANDIDATES_BOLD if bold else FONT_CANDIDATES_REGULAR
    for path in paths:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def render_visual_card_png(
    card_spec: dict[str, Any],
    output_path: str,
    archetype: str = "contrarian_bottleneck",
) -> str:
    """Render a crisp 1200x675 X-native dark-mode data card to `output_path`."""
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    accent = ACCENT_BY_ARCHETYPE.get(archetype, (56, 189, 248))
    img = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(img)

    # Top accent stripe
    draw.rectangle((0, 0, CARD_WIDTH, 7), fill=accent)

    font_kicker = _load_font(17, bold=True)
    font_headline = _load_font(34, bold=True)
    font_kpi_val = _load_font(30, bold=True)
    font_kpi_lbl = _load_font(14, bold=True)
    font_kpi_note = _load_font(15, bold=False)
    font_tbl_hdr = _load_font(14, bold=True)
    font_tbl_cell = _load_font(16, bold=False)
    font_tbl_dim = _load_font(16, bold=True)
    font_takeaway = _load_font(18, bold=True)
    font_footer = _load_font(14, bold=False)

    margin_x = 48

    # 1. Header Kicker Pill + Cashtag Badge
    kicker = str(card_spec.get("kicker") or "TECHNICAL INTELLIGENCE").upper()[:36]
    pill_w = min(460, max(190, len(kicker) * 12 + 36))
    _draw_rounded_rect(draw, (margin_x, 28, margin_x + pill_w, 62), radius=8, fill=PANEL_COLOR, outline=accent, width=2)
    draw.text((margin_x + 16, 36), kicker, fill=accent, font=font_kicker)

    cashtags = [str(t).strip() for t in (card_spec.get("cashtags") or []) if str(t).strip()][:2]
    if cashtags:
        tag_str = "  ".join(cashtags)
        tag_w = max(110, len(tag_str) * 14 + 30)
        _draw_rounded_rect(
            draw,
            (CARD_WIDTH - margin_x - tag_w, 28, CARD_WIDTH - margin_x, 62),
            radius=8,
            fill=(26, 38, 60),
            outline=BORDER_COLOR,
            width=1,
        )
        draw.text((CARD_WIDTH - margin_x - tag_w + 15, 36), tag_str, fill=TEXT_PRIMARY, font=font_kicker)

    # 2. Headline (up to 2 crisp wrapped lines)
    headline = str(card_spec.get("headline") or "Signal Breakdown").strip()
    h_lines = textwrap.wrap(headline, width=48)[:2]
    y_cursor = 80
    for line in h_lines:
        draw.text((margin_x, y_cursor), line, fill=TEXT_PRIMARY, font=font_headline)
        y_cursor += 42

    # 3. KPI Metric Callout Tiles (1 to 3 tiles across full width)
    kpi_boxes = list(card_spec.get("kpi_boxes") or [])[:3]
    y_kpi_top = max(172, y_cursor + 12)
    y_kpi_bot = y_kpi_top + 116
    if kpi_boxes:
        gap = 20
        usable_w = CARD_WIDTH - 2 * margin_x
        n_boxes = len(kpi_boxes)
        box_w = (usable_w - gap * (n_boxes - 1)) // n_boxes
        for idx, box in enumerate(kpi_boxes):
            x0 = margin_x + idx * (box_w + gap)
            x1 = x0 + box_w
            _draw_rounded_rect(draw, (x0, y_kpi_top, x1, y_kpi_bot), radius=12, fill=PANEL_COLOR, outline=BORDER_COLOR, width=1)
            # Left vertical accent bar inside tile
            draw.rectangle((x0, y_kpi_top + 14, x0 + 5, y_kpi_bot - 14), fill=accent)

            lbl = str(box.get("label") or "KEY METRIC").upper()[:24]
            val = str(box.get("value") or "-")[:20]
            note = str(box.get("note") or "")[:38]
            draw.text((x0 + 18, y_kpi_top + 14), lbl, fill=TEXT_MUTED, font=font_kpi_lbl)
            draw.text((x0 + 18, y_kpi_top + 38), val, fill=accent, font=font_kpi_val)
            draw.text((x0 + 18, y_kpi_top + 82), note, fill=TEXT_SECONDARY, font=font_kpi_note)

    # 4. 3-Row Structured Comparison / Bottleneck Table
    y_tbl_top = y_kpi_bot + 24
    y_tbl_bot = 556
    _draw_rounded_rect(
        draw,
        (margin_x, y_tbl_top, CARD_WIDTH - margin_x, y_tbl_bot),
        radius=12,
        fill=PANEL_COLOR,
        outline=BORDER_COLOR,
        width=1,
    )

    col1_x = margin_x + 20
    col2_x = margin_x + 250
    col3_x = margin_x + 650

    # Header bar
    draw.rectangle((margin_x + 1, y_tbl_top + 1, CARD_WIDTH - margin_x - 1, y_tbl_top + 38), fill=(26, 38, 60))
    draw.text((col1_x, y_tbl_top + 11), "DIMENSION", fill=TEXT_MUTED, font=font_tbl_hdr)
    draw.text((col2_x, y_tbl_top + 11), "BASELINE / CONSENSUS", fill=TEXT_MUTED, font=font_tbl_hdr)
    draw.text((col3_x, y_tbl_top + 11), "NEW EVIDENCE / SHIFT", fill=accent, font=font_tbl_hdr)

    comp_rows = list(card_spec.get("comparison_rows") or [])[:3]
    row_h = (y_tbl_bot - (y_tbl_top + 42)) // max(1, len(comp_rows))
    for r_idx, row in enumerate(comp_rows):
        ry = y_tbl_top + 44 + r_idx * row_h
        if r_idx > 0:
            draw.line((margin_x + 16, ry - 4, CARD_WIDTH - margin_x - 16, ry - 4), fill=BORDER_COLOR, width=1)
        dim = str(row.get("dimension") or "")[:20]
        base = textwrap.shorten(str(row.get("baseline") or ""), width=42, placeholder="...")
        shift = textwrap.shorten(str(row.get("shift") or ""), width=46, placeholder="...")
        draw.text((col1_x, ry + 10), dim, fill=TEXT_PRIMARY, font=font_tbl_dim)
        draw.text((col2_x, ry + 10), base, fill=TEXT_SECONDARY, font=font_tbl_cell)
        draw.text((col3_x, ry + 10), shift, fill=TEXT_PRIMARY, font=font_tbl_cell)

    # 5. Bottom Takeaway Bar + Source Footer
    takeaway = textwrap.shorten(str(card_spec.get("bottom_takeaway") or ""), width=96, placeholder="...")
    _draw_rounded_rect(
        draw,
        (margin_x, 574, CARD_WIDTH - margin_x, 622),
        radius=10,
        fill=(24, 35, 56),
        outline=accent,
        width=1,
    )
    draw.text((margin_x + 18, 588), takeaway, fill=TEXT_PRIMARY, font=font_takeaway)

    footer_src = str(card_spec.get("source_label") or "Primary Technical Source")[:92]
    draw.text((margin_x, 638), footer_src, fill=TEXT_MUTED, font=font_footer)
    draw.text((CARD_WIDTH - margin_x - 210, 638), "X-EDITORIAL-ENGINE", fill=TEXT_MUTED, font=font_footer)

    img.save(output_path, format="PNG", optimize=True)
    log.info("Rendered native 1200x675 visual card: %s", output_path)
    return output_path
