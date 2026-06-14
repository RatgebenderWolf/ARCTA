"""
ARCTA - UI Views
Drei Pipeline-Schritte: UPLOAD (Ingestion), VALIDATION (Human-in-the-Loop), EXPORTED (Export).
"""
import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
import yaml

from frontend.components import render_metadata_form, render_transmission_table

WORK_DIR = Path(__file__).resolve().parent.parent.parent / "work"
CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"
logger = logging.getLogger("arcta.views")


def _get_session_timeout() -> float:
    """Liest system.session_timeout_seconds aus config.yaml (Default 45s)."""
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return float(cfg.get("system", {}).get("session_timeout_seconds", 45.0))
    except Exception:
        return 45.0


def _log_error(message: str):
    os.makedirs(str(WORK_DIR), exist_ok=True)
    log_path = WORK_DIR / "errors.log"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} [ERROR] {message}\n")


def _add_cost(current, new):
    """Summiert Kostenwerte; bleibt None, solange kein numerischer Wert vorliegt."""
    if new is None:
        return current
    try:
        return (current or 0.0) + float(new)
    except (TypeError, ValueError):
        return current


def render_phase():
    step = st.session_state.get("pipeline_step", "UPLOAD")
    if step == "UPLOAD":
        _render_upload()
    elif step == "VALIDATION":
        _render_validation()
    elif step == "EXPORTED":
        _render_export()


# ---------------------------------------------------------------------------
# Phase 1: UPLOAD
# ---------------------------------------------------------------------------

def _render_upload():
    st.header("Phase 1: Audio-Upload & Kontext")

    uploaded_files = st.file_uploader(
        "Audio-Dateien hochladen (.wav, .opus, .mp3)",
        type=["wav", "opus", "mp3"],
        accept_multiple_files=True,
        key="uploader",
    )
    if uploaded_files:
        st.session_state.uploaded_files = uploaded_files
        st.success(f"{len(uploaded_files)} Datei(en) ausgewählt.")

    user_context = st.text_area(
        "Vorab-Kontext (optional)",
        placeholder="Bekannte Parteien, Einsatzdetails für die KI...",
        value=st.session_state.get("user_context", ""),
        key="context_input",
    )
    st.session_state.user_context = user_context

    st.divider()

    can_start = bool(st.session_state.get("uploaded_files"))
    if st.button("Verarbeitung starten", disabled=not can_start, type="primary"):
        _process_uploaded_files()


def _process_uploaded_files():
    from backend.audio_file import preprocess_audio, segment_audio
    from backend.stt_client import transcribe_segment, get_effective_model_name as _stt_model_name
    from backend.llm_client import refine_transcription, get_effective_model_name as _llm_model_name

    uploaded = st.session_state.get("uploaded_files", [])
    if not uploaded:
        st.warning("Keine Dateien zum Verarbeiten.")
        return

    st.session_state.processing = True
    total_files = len(uploaded)
    transmissions: list = []
    file_stats: dict = {}
    session_offset = 0.0
    user_context = st.session_state.get("user_context", "")

    progress = st.progress(0, text="Verarbeitung gestartet...")
    status_box = st.status("Verarbeitung läuft…", expanded=True)

    for i, uploaded_file in enumerate(uploaded):
        status_box.update(label=f"Datei {i + 1}/{total_files}: {uploaded_file.name}")
        status_box.write(f"📂 **{uploaded_file.name}** — Konvertierung (Mono, 16 kHz) & VAD…")
        suffix = Path(uploaded_file.name).suffix or ".wav"
        stats = {
            "stt_runtime_seconds": 0.0,
            "llm_runtime_seconds": 0.0,
            "stt_cost_usd": None,
            "llm_cost_usd": None,
        }

        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name

            audio = preprocess_audio(tmp_path)
            sample_rate = 16000
            chunks = segment_audio(audio, sample_rate)

            file_duration = len(audio) / sample_rate
            n_chunks = len(chunks)
            status_box.write(
                f"🔊 {n_chunks} Sprachsegment(e) erkannt (Audiodauer {file_duration:.1f}s)."
            )

            for j, chunk in enumerate(chunks):
                global_start = session_offset + chunk.start_time
                global_end = session_offset + chunk.end_time
                seg_label = (
                    f"Segment {j + 1}/{n_chunks} "
                    f"[{_fmt(chunk.start_time)}–{_fmt(chunk.end_time)}]"
                )

                try:
                    status_box.write(f"🎙️ {seg_label}: STT-Transkription…")
                    t0 = time.perf_counter()
                    stt_result = transcribe_segment(
                        chunk.audio, sample_rate, offset_seconds=session_offset
                    )
                    stats["stt_runtime_seconds"] += time.perf_counter() - t0
                    stats["stt_cost_usd"] = _add_cost(
                        stats["stt_cost_usd"], stt_result.get("cost_usd")
                    )
                    raw_text = stt_result.get("raw_text", "")
                except Exception as e:
                    _log_error(f"STT failed for {uploaded_file.name} chunk {j}: {e}")
                    status_box.update(label="STT-Fehler", state="error")
                    st.error(f"STT-Dienst nicht erreichbar: {e}")
                    st.session_state.processing = False
                    return

                done = (i * n_chunks + j + 1) / (total_files * max(n_chunks, 1))

                if len(raw_text.strip()) < 5:
                    logger.info("Segment %s chunk %d: raw_text zu kurz (%d Zeichen), LLM übersprungen.",
                                uploaded_file.name, j, len(raw_text.strip()))
                    status_box.write(
                        f"⏭️ {seg_label}: kein verwertbarer Text (Squelch/Rauschen), LLM übersprungen."
                    )
                    tx = {
                        "transmission_id": str(uuid.uuid4()),
                        "source_file": uploaded_file.name,
                        "timestamp_relative": {"start": global_start, "end": global_end},
                        "timestamp_formatted": (
                            f"{_fmt(chunk.start_time)} - {_fmt(chunk.end_time)}"
                        ),
                        "raw_text": "",
                        "refined_text": "[Kein Text erkannt — mögliches Squelch/Rauschen]",
                        "entities": {"sender": "UNBEKANNT", "receiver": "UNBEKANNT"},
                        "message_type": "Meldung",
                        "priority": "NORMAL",
                        "context_tags": [],
                    }
                    transmissions.append(tx)
                    progress.progress(min(done, 1.0), text=f"{uploaded_file.name} – Segment {j + 1}/{n_chunks}")
                    continue

                status_box.write(f"📝 {seg_label} STT: „{raw_text[:90]}“")
                status_box.write(f"🤖 {seg_label}: LLM-Veredelung…")
                t0 = time.perf_counter()
                llm_result = _refine_with_context(raw_text, user_context, transmissions)
                stats["llm_runtime_seconds"] += time.perf_counter() - t0
                stats["llm_cost_usd"] = _add_cost(
                    stats["llm_cost_usd"], llm_result.get("cost_usd")
                )

                tx = {
                    "transmission_id": str(uuid.uuid4()),
                    "source_file": uploaded_file.name,
                    "timestamp_relative": {"start": global_start, "end": global_end},
                    "timestamp_formatted": (
                        f"{_fmt(chunk.start_time)} - {_fmt(chunk.end_time)}"
                    ),
                    "raw_text": raw_text,
                    "refined_text": llm_result.get("clean_text", raw_text),
                    "entities": {
                        "sender": llm_result.get("sender", "UNBEKANNT"),
                        "receiver": llm_result.get("receiver", "UNBEKANNT"),
                    },
                    "message_type": llm_result.get("message_type", "Meldung"),
                    "priority": llm_result.get("priority", "NORMAL"),
                    "context_tags": llm_result.get("keywords", []),
                }
                transmissions.append(tx)
                status_box.write(
                    f"✅ {seg_label}: {tx['entities']['sender']} → {tx['entities']['receiver']} "
                    f"({tx['message_type']}, {tx['priority']})"
                )

                progress.progress(min(done, 1.0), text=f"{uploaded_file.name} – Segment {j + 1}/{n_chunks}")

            session_offset += file_duration

        except Exception as e:
            _log_error(f"Failed to process {uploaded_file.name}: {e}")
            status_box.write(f"⚠️ Fehler bei {uploaded_file.name}: {e}")
            st.error(f"Fehler bei {uploaded_file.name}: {e}")
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

        # Laufzeit/Kosten für diese Datei abschließen und protokollieren.
        stats["stt_runtime_seconds"] = round(stats["stt_runtime_seconds"], 2)
        stats["llm_runtime_seconds"] = round(stats["llm_runtime_seconds"], 2)
        if stats["stt_cost_usd"] is not None:
            stats["stt_cost_usd"] = round(stats["stt_cost_usd"], 6)
        if stats["llm_cost_usd"] is not None:
            stats["llm_cost_usd"] = round(stats["llm_cost_usd"], 6)
        file_stats[uploaded_file.name] = stats
        _cost_hint = ""
        if stats["stt_cost_usd"] or stats["llm_cost_usd"]:
            _cost_hint = (
                f", Kosten STT ${stats['stt_cost_usd']} / LLM ${stats['llm_cost_usd']}"
            )
        status_box.write(
            f"⏱️ {uploaded_file.name}: STT {stats['stt_runtime_seconds']}s, "
            f"LLM {stats['llm_runtime_seconds']}s{_cost_hint}"
        )

    # Funkverkehr-Gruppierung + Gesamt-Review (Feedback-Loop über jedes Gespräch)
    if transmissions:
        status_box.update(label="Funkverkehr-Review…")
        transmissions = _review_conversations(transmissions, user_context, file_stats, status_box)

    parties = sorted({
        p
        for tx in transmissions
        for p in (tx["entities"]["sender"], tx["entities"]["receiver"])
        if p and p != "UNBEKANNT"
    })

    st.session_state.transmissions_data = transmissions
    st.session_state.session_metadata = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "operation_name": "",
        "parties": parties,
        "user_context": user_context,
        "used_models": {
            "stt_model": _stt_model_name(),
            "llm_model": _llm_model_name(),
        },
        "total_transmissions": len(transmissions),
        "file_stats": file_stats,
    }
    st.session_state.processing = False
    st.session_state.pipeline_step = "VALIDATION"

    status_box.update(label="Verarbeitung abgeschlossen ✅", state="complete", expanded=False)
    st.rerun()


def _dominant_source(transmissions: list) -> str:
    """Häufigste source_file in einer Gruppe (für zusammengeführte Funksprüche)."""
    counts: dict = {}
    for tx in transmissions:
        src = tx.get("source_file", "audio")
        counts[src] = counts.get(src, 0) + 1
    return max(counts, key=counts.get) if counts else "audio"


def _assign_raw_by_overlap(reviewed_items: list, content: list) -> dict:
    """Ordnet jeden Quell-Funkspruch dem Review-Eintrag mit größter Zeitüberlappung
    zu, damit der STT-Rohtext (text_raw) exakt einmal erhalten bleibt."""
    raws: dict = {id(it): [] for it in reviewed_items}
    for seg in content:
        tr = seg.get("timestamp_relative") or {}
        ss, se = float(tr.get("start", 0.0)), float(tr.get("end", 0.0))
        best, best_ov = None, None
        for it in reviewed_items:
            ov = min(se, it["end_time"]) - max(ss, it["start_time"])
            if best_ov is None or ov > best_ov:
                best, best_ov = it, ov
        if best is not None and (seg.get("raw_text") or "").strip():
            raws[id(best)].append(seg["raw_text"])
    return raws


def _build_reviewed_transmissions(reviewed: list, content: list, session_id: str) -> list:
    src = _dominant_source(content)
    raws = _assign_raw_by_overlap(reviewed, content)
    out = []
    for it in reviewed:
        s, e = it["start_time"], it["end_time"]
        out.append({
            "transmission_id": str(uuid.uuid4()),
            "source_file": src,
            "session_id": session_id,
            "timestamp_relative": {"start": s, "end": e},
            "timestamp_formatted": f"{_fmt(s)} - {_fmt(e)}",
            "raw_text": " ".join(raws[id(it)]),
            "refined_text": it["clean_text"],
            "entities": {"sender": it["sender"], "receiver": it["receiver"]},
            "message_type": it["message_type"],
            "priority": it["priority"],
            "context_tags": it["keywords"],
        })
    return out


def _review_conversations(transmissions: list, user_context: str,
                          file_stats: dict, status_box) -> list:
    """Gruppiert die Funksprüche in Funkverkehre und lässt jeden abgeschlossenen
    Verkehr gesamthaft vom LLM erneut prüfen (Feedback-Loop)."""
    from backend.conversation import group_into_conversations
    from backend.llm_client import review_conversation

    groups = group_into_conversations(transmissions, _get_session_timeout())
    status_box.write(f"🧩 {len(groups)} Funkverkehr(e) erkannt — Gesamt-Review läuft…")

    result: list = []
    for gi, group in enumerate(groups, 1):
        session_id = str(uuid.uuid4())
        content = [tx for tx in group if (tx.get("raw_text") or "").strip()]
        squelch = [tx for tx in group if not (tx.get("raw_text") or "").strip()]

        # Zu kleine Verkehre nicht erneut prüfen — nur Session-Zuordnung setzen.
        if len(content) < 2:
            for tx in group:
                tx["session_id"] = session_id
            result.extend(group)
            continue

        status_box.write(f"🔁 Funkverkehr {gi}/{len(groups)}: {len(content)} Funksprüche werden gesamthaft geprüft…")
        t0 = time.perf_counter()
        rev = review_conversation(content, user_context)
        dt = time.perf_counter() - t0

        src = _dominant_source(content)
        if src in file_stats:
            file_stats[src]["llm_runtime_seconds"] = round(
                file_stats[src].get("llm_runtime_seconds", 0.0) + dt, 2)
            file_stats[src]["llm_cost_usd"] = _add_cost(
                file_stats[src].get("llm_cost_usd"), rev.get("cost_usd"))
            if file_stats[src]["llm_cost_usd"] is not None:
                file_stats[src]["llm_cost_usd"] = round(file_stats[src]["llm_cost_usd"], 6)

        reviewed = rev.get("transmissions")
        if not reviewed:
            for tx in group:
                tx["session_id"] = session_id
            result.extend(group)
            status_box.write(f"⚠️ Funkverkehr {gi}: Review ohne Ergebnis — Originale behalten.")
            continue

        new_txs = _build_reviewed_transmissions(reviewed, content, session_id)
        for tx in squelch:
            tx["session_id"] = session_id
        merged = sorted(new_txs + squelch, key=lambda t: t["timestamp_relative"]["start"])
        result.extend(merged)
        status_box.write(f"✅ Funkverkehr {gi}: {len(content)} → {len(new_txs)} Funksprüche nach Review.")

    return result


def _refine_with_context(raw_text: str, user_context: str, history: list) -> dict:
    from backend.llm_client import refine_transcription

    try:
        return refine_transcription(
            raw_text=raw_text,
            user_context=user_context,
            previous_transmissions=history,
        )
    except Exception as e:
        _log_error(f"LLM refinement failed: {e}")
        st.warning(f"Segment ohne LLM-Veredelung (Dienst nicht erreichbar): {e}")
        return {"clean_text": raw_text, "sender": "UNBEKANNT", "receiver": "UNBEKANNT",
                "message_type": "Meldung", "priority": "NORMAL", "keywords": []}


# ---------------------------------------------------------------------------
# Phase 2: VALIDATION
# ---------------------------------------------------------------------------

def _render_validation():
    st.header("Phase 2: Human-in-the-Loop Validierung & Self-Healing")

    transmissions = st.session_state.get("transmissions_data", [])
    if not transmissions:
        st.warning("Keine Transkriptionen vorhanden.")
        if st.button("Zurück zum Upload"):
            st.session_state.pipeline_step = "UPLOAD"
            st.rerun()
        return

    st.subheader("Erkannte Funksprüche")
    render_transmission_table(transmissions)

    st.divider()
    st.subheader("Metadaten bearbeiten")

    meta = st.session_state.get("session_metadata", {})
    date_val, op_val, parties_val = render_metadata_form(meta)

    meta_changed = (
        date_val != meta.get("date", "")
        or op_val != meta.get("operation_name", "")
        or parties_val != ", ".join(meta.get("parties", []))
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Protokoll neu synchronisieren", disabled=not meta_changed, type="secondary"):
            # Update metadata first
            st.session_state.session_metadata["date"] = date_val
            st.session_state.session_metadata["operation_name"] = op_val
            st.session_state.session_metadata["parties"] = [
                p.strip() for p in parties_val.split(",") if p.strip()
            ]
            _perform_self_healing(op_val, parties_val, date_val)

    with col2:
        if st.button("Protokoll validieren & abschließen", type="primary"):
            st.session_state.session_metadata["date"] = date_val
            st.session_state.session_metadata["operation_name"] = op_val
            st.session_state.session_metadata["parties"] = [
                p.strip() for p in parties_val.split(",") if p.strip()
            ]
            st.session_state.session_metadata["total_transmissions"] = len(transmissions)
            st.session_state.pipeline_step = "EXPORTED"
            st.rerun()


def _perform_self_healing(op_val: str, parties_val: str, date_val: str):
    from backend.llm_client import correct_transmission

    corrections = (
        f"Einsatzname: {op_val}\n"
        f"Beteiligte Parteien: {parties_val}\n"
        f"Datum: {date_val}"
    )
    transmissions = st.session_state.get("transmissions_data", [])
    updated = []
    bar = st.progress(0, text="Self-Healing läuft...")

    for i, tx in enumerate(transmissions):
        try:
            result = correct_transmission(
                raw_text=tx["raw_text"],
                refined_text=tx["refined_text"],
                corrections=corrections,
            )
            tx["refined_text"] = result.get("clean_text", tx["refined_text"])
            tx["entities"]["sender"] = result.get("sender", tx["entities"].get("sender", "UNBEKANNT"))
            tx["entities"]["receiver"] = result.get("receiver", tx["entities"].get("receiver", "UNBEKANNT"))
            tx["message_type"] = result.get("message_type", tx.get("message_type", "Meldung"))
            tx["priority"] = result.get("priority", tx.get("priority", "NORMAL"))
            tx["context_tags"] = result.get("keywords", tx.get("context_tags", []))
        except Exception as e:
            _log_error(f"Self-healing failed for tx {i}: {e}")
        updated.append(tx)
        bar.progress((i + 1) / max(len(transmissions), 1))

    st.session_state.transmissions_data = updated
    bar.empty()
    st.success("Self-Healing abgeschlossen.")
    st.rerun()


# ---------------------------------------------------------------------------
# Phase 3: EXPORTED
# ---------------------------------------------------------------------------

def _render_export():
    st.header("Phase 3: Protokoll-Vorschau & Export")

    transmissions = st.session_state.get("transmissions_data", [])
    meta = st.session_state.get("session_metadata", {})

    if not transmissions:
        st.warning("Keine Funksprüche vorhanden.")
        if st.button("Zurück zum Upload"):
            st.session_state.pipeline_step = "UPLOAD"
            st.rerun()
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Datum", meta.get("date", "-"))
    col2.metric("Einsatz", meta.get("operation_name", "-") or "-")
    col3.metric("Funksprüche", meta.get("total_transmissions", 0))

    st.subheader("Chronologische Timeline")
    render_transmission_table(transmissions)

    st.divider()
    st.subheader("Export")

    col_j, col_p = st.columns(2)
    with col_j:
        if st.button("output.json herunterladen", type="primary", use_container_width=True):
            _export_json(meta, transmissions)
    with col_p:
        if st.button("protokoll.pdf herunterladen", type="primary", use_container_width=True):
            _export_pdf(meta, transmissions)

    st.divider()
    _render_evaluation_export(meta, transmissions)

    st.divider()
    if st.button("Neue Sitzung starten", type="secondary"):
        _reset_session()
        st.rerun()


def _render_evaluation_export(meta: dict, transmissions: list):
    """Pro Audiodatei ein Evaluierungs-JSON (LLM-Textvorhersage) zum Download."""
    from backend.exporter import build_evaluation_export

    st.subheader("Evaluierungs-Export (LLM-Textvorhersage)")
    st.caption(
        "Pro Audiodatei: vollständiger LLM-korrigierter Text plus Metadaten "
        "(Datum, STT-/LLM-Modell). Für die externe Evaluierung."
    )

    source_files = sorted({tx.get("source_file", "audio") for tx in transmissions})
    for src in source_files:
        filename, eval_data = build_evaluation_export(meta, transmissions, src)
        content = json.dumps(eval_data, ensure_ascii=False, indent=2)
        st.download_button(
            label=f"⬇️ Evaluierungs-JSON: {src}",
            data=content,
            file_name=filename,
            mime="application/json",
            key=f"eval_dl_{src}",
            use_container_width=True,
        )


def _export_json(meta: dict, transmissions: list):
    from backend.exporter import export_json

    os.makedirs(str(WORK_DIR), exist_ok=True)
    output_path = str(WORK_DIR / "output.json")
    session_data = {"session_metadata": meta, "transmissions": transmissions}

    try:
        export_json(session_data, output_path)
        with open(output_path, "r", encoding="utf-8") as f:
            content = f.read()
        st.download_button(
            label="💾 output.json speichern",
            data=content,
            file_name="output.json",
            mime="application/json",
        )
        st.success(f"JSON exportiert: {output_path}")
        _cleanup_temp_audio()
    except Exception as e:
        _log_error(f"JSON export failed: {e}")
        st.error(f"Fehler beim JSON-Export: {e}")


def _export_pdf(meta: dict, transmissions: list):
    from backend.exporter import export_pdf

    os.makedirs(str(WORK_DIR), exist_ok=True)
    output_path = str(WORK_DIR / "protokoll.pdf")
    session_data = {"session_metadata": meta, "transmissions": transmissions}

    try:
        export_pdf(session_data, output_path)
        with open(output_path, "rb") as f:
            content = f.read()
        st.download_button(
            label="💾 protokoll.pdf speichern",
            data=content,
            file_name="protokoll.pdf",
            mime="application/pdf",
        )
        st.success(f"PDF exportiert: {output_path}")
        _cleanup_temp_audio()
    except Exception as e:
        _log_error(f"PDF export failed: {e}")
        st.error(f"Fehler beim PDF-Export: {e}")


def _cleanup_temp_audio():
    """Nach erfolgreichem Export alle temporären Audio-Fragmente in work/ löschen."""
    for path in WORK_DIR.iterdir():
        if path.suffix in {".wav", ".opus", ".mp3", ".flac"} and path.is_file():
            try:
                path.unlink()
                logger.info("Deleted temp file: %s", path)
            except OSError as e:
                _log_error(f"Cleanup failed for {path}: {e}")


def _reset_session():
    _cleanup_temp_audio()
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state.pipeline_step = "UPLOAD"
    st.session_state.user_context = ""
    st.session_state.transmissions_data = []
    st.session_state.session_metadata = {}
    st.session_state.uploaded_files = []
    st.session_state.processing = False


def _fmt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
