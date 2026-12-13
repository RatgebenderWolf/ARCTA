"""
ARCTA - Exporter
JSON-Export und PDF-Protokoll (ReportLab, Helvetica, DIN A4, Funkspruch-Tabelle)
sowie Evaluierungs-JSON (LLM-Textvorhersage pro Audiodatei).
"""
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from version import APP_VERSION

logger = logging.getLogger("arcta.exporter")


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


# ---------------------------------------------------------------------------
# Evaluierungs-Export (LLM-Textvorhersage pro Audiodatei)
# ---------------------------------------------------------------------------

# Wandelt die [ORIG→KORR]-Korrekturmarkierungen aus dem LLM-Prompt in den
# korrigierten Wert um (z.B. "[Leiden→Leiben]" -> "Leiben").
_CORRECTION_RE = re.compile(r"\[([^\[\]]*?)→([^\[\]]*?)\]")


def strip_correction_markup(text: str) -> str:
    """Defensives Netz: entfernt etwaige [ORIG→KORR]-Inline-Markierungen.

    Das LLM wird angewiesen, gar keine Markierungen zu erzeugen (siehe
    ``llm_client.SYSTEM_PROMPT_TEMPLATE``). Sollte es dennoch welche liefern,
    wird hier der korrigierte Teil behalten.
    """
    return _CORRECTION_RE.sub(lambda m: m.group(2), text or "")


def build_evaluation_data(
    session_metadata: dict,
    transmissions: List[dict],
    source_file: str,
    created_at: Optional[datetime] = None,
) -> dict:
    """Baut das Evaluierungs-Datenmodell für genau eine Audiodatei.

    - ``text``: vollständiger, LLM-korrigierter Text aller Funksprüche dieser
      Datei (das LLM liefert ihn bereits ohne Korrektur-Markierungen).
    - ``text_raw``: reiner STT-Rohtext (unverändert) derselben Funksprüche.
    - ``user_context``: der vom Benutzer im Browser eingegebene Vorab-Kontext.
    - ``*_runtime_seconds`` / ``*_cost_usd``: Laufzeit bzw. Kosten von STT und
      LLM für genau diese Audiodatei (aus ``session_metadata['file_stats']``).
      Kosten sind nur im Online-Modus verfügbar (sonst 0.0 lokal bzw. ``null``).

    Leere Segmente und Squelch-/Rausch-Platzhalter (raw_text leer) werden in
    beiden Textfeldern übersprungen.
    """
    created_at = created_at or datetime.now()
    used_models = session_metadata.get("used_models", {})
    stats = (session_metadata.get("file_stats") or {}).get(source_file, {})

    texts: List[str] = []
    raw_texts: List[str] = []
    for tx in transmissions:
        if tx.get("source_file") != source_file:
            continue
        raw = (tx.get("raw_text") or "").strip()
        if not raw:
            continue
        raw_texts.append(raw)
        clean = strip_correction_markup(tx.get("refined_text", "")).strip()
        if clean:
            texts.append(clean)

    return {
        "audio": source_file,
        "text": " ".join(texts),
        "text_raw": " ".join(raw_texts),
        "user_context": session_metadata.get("user_context", ""),
        "date": session_metadata.get("date", ""),
        "created_at": created_at.isoformat(timespec="seconds"),
        "stt_model": used_models.get("stt_model", ""),
        "llm_model": used_models.get("llm_model", ""),
        "stt_runtime_seconds": stats.get("stt_runtime_seconds"),
        "llm_runtime_seconds": stats.get("llm_runtime_seconds"),
        "stt_cost_usd": stats.get("stt_cost_usd"),
        "llm_cost_usd": stats.get("llm_cost_usd"),
    }


def evaluation_filename(source_file: str, created_at: Optional[datetime] = None) -> str:
    """Dateiname: <audio-stem>_<YYYYMMDD>_<HHMMSS>.json."""
    created_at = created_at or datetime.now()
    stem = Path(source_file).stem or "audio"
    return f"{stem}_{created_at.strftime('%Y%m%d_%H%M%S')}.json"


def build_evaluation_export(
    session_metadata: dict,
    transmissions: List[dict],
    source_file: str,
    created_at: Optional[datetime] = None,
) -> Tuple[str, dict]:
    """Liefert (Dateiname, Daten) für den Evaluierungs-Export einer Audiodatei.

    Verwendet einen gemeinsamen Zeitstempel für Dateiname und ``created_at``.
    """
    created_at = created_at or datetime.now()
    data = build_evaluation_data(session_metadata, transmissions, source_file, created_at)
    filename = evaluation_filename(source_file, created_at)
    return filename, data


def _build_styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title_ARCTA",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=28,
            spaceAfter=6,
        ),
        "heading": ParagraphStyle(
            "Heading_ARCTA",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "normal": ParagraphStyle(
            "Normal_ARCTA",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
        ),
        "cell": ParagraphStyle(
            "Cell_ARCTA",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
        ),
        "ts": ParagraphStyle(
            "Timestamp_ARCTA",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
        ),
        "body": ParagraphStyle(
            "Body_ARCTA",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            leftIndent=12,
            alignment=4,  # JUSTIFY
        ),
    }


_PRIORITY_COLORS = {
    "MAYDAY": "#c0392b",
    "FLASH": "#e67e22",
    "SEHR_DRINGEND": "#f39c12",
}


def _tx_span(tx: dict) -> Tuple[float, float]:
    ts = tx.get("timestamp_relative") or {}
    if not isinstance(ts, dict):
        return 0.0, 0.0
    start = float(ts.get("start", 0.0) or 0.0)
    return start, float(ts.get("end", start) or start)


def operation_duration(transmissions: list) -> str:
    """Einsatzdauer hh:mm:ss = Beginn des ersten bis Ende des letzten Funkspruchs.

    Squelch-/Rauschsegmente (ohne Rohtext) zählen nicht, sofern es echte Funksprüche gibt.
    """
    content = [tx for tx in transmissions if (tx.get("raw_text") or "").strip()] or transmissions
    if not content:
        return _format_timestamp(0.0)
    spans = [_tx_span(tx) for tx in content]
    return _format_timestamp(max(0.0, max(e for _, e in spans) - min(s for s, _ in spans)))


def sorted_parties(parties: list) -> list:
    """Beteiligte Parteien alphabetisch (ohne Groß-/Kleinschreibung, Umlaute wie Grundlaut).

    Sammeleinträge („A, B und C") werden defensiv in Einzelparteien zerlegt.
    """
    from backend.parties import unique_parties

    table = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})
    return sorted(unique_parties(parties), key=lambda p: (p.casefold().translate(table), p))


def transmission_table_rows(transmissions: list) -> List[Tuple[str, str, str, str, str]]:
    """Zeilen der PDF-Funkspruchtabelle: (Zeit, Empfänger, Sender, korrigierter Text, Priorität)."""
    rows = []
    for tx in sorted(transmissions, key=lambda t: _tx_span(t)[0]):
        ent = tx.get("entities") or {}
        rows.append((
            _format_timestamp(_tx_span(tx)[0]),
            ent.get("receiver") or "?",
            ent.get("sender") or "?",
            tx.get("refined_text", "") or "",
            tx.get("priority", "NORMAL") or "NORMAL",
        ))
    return rows


def conversation_blocks(transmissions: list) -> List[list]:
    """Teilt die chronologisch sortierten Funksprüche in Funkverkehre (Blöcke).

    Ein neuer Block beginnt, sobald sich die ``session_id`` gegenüber dem
    vorherigen Funkspruch ändert. Funksprüche ohne ``session_id`` (Altbestand)
    bilden zusammen mit ihren Nachbarn ohne ID einen Block.
    """
    blocks: List[list] = []
    prev = object()
    for tx in sorted(transmissions, key=lambda t: _tx_span(t)[0]):
        sid = tx.get("session_id")
        if not blocks or sid != prev:
            blocks.append([])
        blocks[-1].append(tx)
        prev = sid
    return blocks


def export_pdf(session_data: dict, output_path: str) -> str:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )

    styles = _build_styles()
    elements = []

    # Title
    elements.append(Paragraph("Sprechfunkprotokoll", styles["title"]))
    elements.append(Paragraph(
        "ARCTA – Automated Radio Communication Transcription &amp; Analysis",
        styles["normal"],
    ))
    elements.append(Spacer(1, 4 * mm))
    elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
    elements.append(Spacer(1, 4 * mm))

    # Metadata table
    meta = session_data.get("session_metadata", {})
    transmissions = session_data.get("transmissions", [])
    elements.append(Paragraph("Einsatzdaten", styles["heading"]))

    parties = sorted_parties(meta.get("parties", []))
    meta_rows = [
        ["Datum", _escape(meta.get("date", "-"))],
        ["Einsatzbezeichnung", _escape(meta.get("operation_name", "") or "-")],
        ["Einsatzdauer", operation_duration(transmissions)],
        ["Beteiligte Einheiten", "<br/>".join(_escape(p) for p in parties) or "-"],
        ["STT-Modell", _escape(meta.get("used_models", {}).get("stt_model", "-"))],
        ["LLM-Modell", _escape(meta.get("used_models", {}).get("llm_model", "-"))],
        ["Anzahl Funksprüche", str(meta.get("total_transmissions", 0))],
    ]
    meta_table = Table(
        [[Paragraph(k, styles["normal"]), Paragraph(v, styles["normal"])] for k, v in meta_rows],
        colWidths=[55 * mm, 125 * mm],
    )
    meta_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f0f0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 6 * mm))

    # Funksprüche als Tabelle: Zeit | Empfänger | Sender | Funkspruch (korrigiert)
    elements.append(Paragraph("Funksprüche (Chronologisch)", styles["heading"]))

    if transmissions:
        cell = styles["cell"]
        header = [Paragraph(f"<b>{h}</b>", cell)
                  for h in ("Zeit", "Empfänger", "Sender", "Funkspruch")]
        rows = [header]
        separators = []  # Zeilenindizes der Leerzeilen zwischen Funkverkehren
        for bi, block in enumerate(conversation_blocks(transmissions)):
            if bi:
                separators.append(len(rows))
                rows.append(["", "", "", ""])
            for ts_str, receiver, sender, text, priority in transmission_table_rows(block):
                ts_color = _PRIORITY_COLORS.get(priority)
                ts_markup = (f'<font color="{ts_color}"><b>{ts_str}</b></font>' if ts_color else ts_str)
                rows.append([
                    Paragraph(ts_markup, cell),
                    Paragraph(_escape(receiver), cell),
                    Paragraph(_escape(sender), cell),
                    Paragraph(_escape(text), cell),
                ])
        tx_table = Table(rows, colWidths=[18 * mm, 36 * mm, 36 * mm, 90 * mm], repeatRows=1)
        table_style = [
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e0e0e0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f7")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        for r in separators:
            # Leerzeile ohne Hintergrund und ohne senkrechte Linien
            table_style += [
                ("SPAN", (0, r), (-1, r)),
                ("BACKGROUND", (0, r), (-1, r), colors.white),
                ("LINEBEFORE", (0, r), (0, r), 1, colors.white),
                ("LINEAFTER", (-1, r), (-1, r), 1, colors.white),
            ]
        tx_table.setStyle(TableStyle(table_style))
        elements.append(tx_table)
    else:
        elements.append(Paragraph("<i>Keine Funksprüche vorhanden.</i>", styles["normal"]))

    elements.append(Spacer(1, 6 * mm))
    elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
    elements.append(Spacer(1, 2 * mm))
    elements.append(Paragraph(
        f"Erstellt am {datetime.now().strftime('%d.%m.%Y %H:%M')} mit ARCTA {APP_VERSION}",
        styles["normal"],
    ))

    doc.build(elements)
    logger.info("PDF exported to %s", output_path)
    return output_path


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
