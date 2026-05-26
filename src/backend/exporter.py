"""
ARCTA - Exporter
JSON- und PDF-Generierung (ReportLab) mit UTF-8-Support für deutsche Umlaute.
"""
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger("arcta.exporter")

_FONT_REGISTERED = False


def _get_font_paths() -> List[str]:
    return [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ]


def _register_font():
    global _FONT_REGISTERED
    if _FONT_REGISTERED:
        return

    for path in _get_font_paths():
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont("DejaVuSans", path))
                _FONT_REGISTERED = True
                return
            except Exception:
                pass

    bold_paths = [p for p in _get_font_paths() if "Bold" in p]
    if bold_paths and os.path.exists(bold_paths[0]):
        try:
            pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", bold_paths[0]))
        except Exception:
            pass

    if not _FONT_REGISTERED:
        logger.warning("DejaVuSans font not found, PDF may have encoding issues")
        _FONT_REGISTERED = True


def _format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def export_json(session_data: dict, output_path: str) -> str:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(session_data, f, ensure_ascii=False, indent=2)
    logger.info("JSON exported to %s", output_path)
    return output_path


def export_pdf(session_data: dict, output_path: str) -> str:
    _register_font()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )

    styles = getSampleStyleSheet()
    font_name = "DejaVuSans" if _FONT_REGISTERED else "Helvetica"

    title_style = ParagraphStyle(
        "Title_DE",
        parent=styles["Title"],
        fontName=font_name,
        fontSize=18,
        leading=22,
        spaceAfter=10,
    )
    heading_style = ParagraphStyle(
        "Heading_DE",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=13,
        leading=16,
        spaceAfter=6,
    )
    normal_style = ParagraphStyle(
        "Normal_DE",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10,
        leading=13,
    )
    table_header_style = ParagraphStyle(
        "TableHeader_DE",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9,
        leading=11,
        textColor=colors.white,
    )
    table_cell_style = ParagraphStyle(
        "TableCell_DE",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=8,
        leading=10,
    )

    elements = []

    elements.append(Paragraph("Sprechfunkprotokoll", title_style))
    elements.append(Paragraph("ARCTA – Automated Radio Communication Transcription &amp; Analysis", normal_style))
    elements.append(Spacer(1, 6 * mm))

    meta = session_data.get("session_metadata", {})
    elements.append(Paragraph("Einsatzdaten", heading_style))

    meta_table_data = [
        [Paragraph("<b>Feld</b>", normal_style), Paragraph("<b>Wert</b>", normal_style)],
        [Paragraph("Datum", normal_style), Paragraph(str(meta.get("date", "-")), normal_style)],
        [Paragraph("Einsatzbezeichnung", normal_style), Paragraph(str(meta.get("operation_name", "-")), normal_style)],
        [Paragraph("Beteiligte Parteien", normal_style), Paragraph(", ".join(meta.get("parties", [])), normal_style)],
        [Paragraph("STT-Modell", normal_style), Paragraph(str(meta.get("used_models", {}).get("stt_model", "-")), normal_style)],
        [Paragraph("LLM-Modell", normal_style), Paragraph(str(meta.get("used_models", {}).get("llm_model", "-")), normal_style)],
        [Paragraph("Anzahl Funksprüche", normal_style), Paragraph(str(meta.get("total_transmissions", 0)), normal_style)],
    ]
    meta_table = Table(meta_table_data, colWidths=[50 * mm, 120 * mm])
    meta_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 8 * mm))

    elements.append(Paragraph("Funksprüche (Chronologisch)", heading_style))

    transmissions = session_data.get("transmissions", [])
    if transmissions:
        table_data = [
            [
                Paragraph("<b>Zeit</b>", table_header_style),
                Paragraph("<b>Sender</b>", table_header_style),
                Paragraph("<b>Empfänger</b>", table_header_style),
                Paragraph("<b>Verfeinerter Text</b>", table_header_style),
                Paragraph("<b>Schlüsselwörter</b>", table_header_style),
            ]
        ]
        for tx in transmissions:
            entities = tx.get("entities", {})
            keywords = ", ".join(tx.get("context_tags", []))
            table_data.append([
                Paragraph(str(tx.get("timestamp", "-")), table_cell_style),
                Paragraph(str(entities.get("sender", "-")), table_cell_style),
                Paragraph(str(entities.get("receiver", "-")), table_cell_style),
                Paragraph(str(tx.get("refined_text", "")), table_cell_style),
                Paragraph(keywords or "-", table_cell_style),
            ])

        tx_table = Table(table_data, colWidths=[22 * mm, 25 * mm, 25 * mm, 68 * mm, 30 * mm])
        tx_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ]))
        elements.append(tx_table)
    else:
        elements.append(Paragraph("<i>Keine Funksprüche vorhanden.</i>", normal_style))

    elements.append(Spacer(1, 10 * mm))
    elements.append(Paragraph(f"Erstellt am {datetime.now().strftime('%d.%m.%Y %H:%M')} mit ARCTA", normal_style))

    doc.build(elements)
    logger.info("PDF exported to %s", output_path)
    return output_path
