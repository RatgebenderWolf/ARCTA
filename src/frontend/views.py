"""
ARCTA - UI Views
Rendert die 3 Phasen: Ingestion, Validation, Export.
"""
import logging
import threading
import tempfile
import time
import os
import shutil
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.frontend.components import (
    render_metadata_form,
    render_transmission_table,
    render_safety_confirmation,
    render_progress_bar,
)


WORK_DIR = Path("work")


def _log_error(message: str):
    os.makedirs(str(WORK_DIR), exist_ok=True)
    log_path = WORK_DIR / "errors.log"
    timestamp = datetime.now().isoformat()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def render_phase():
    phase = st.session_state.get("phase", "ingestion")

    if phase == "ingestion":
        _render_ingestion()
    elif phase == "validation":
        _render_validation()
    elif phase == "export":
        _render_export()


def _render_ingestion():
    st.header("Phase 1: Audio-Erfassung & Kontext")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Datei-Upload")
        uploaded_files = st.file_uploader(
            "Audio-Dateien hochladen",
            type=["wav", "opus", "mp3"],
            accept_multiple_files=True,
            key="uploader",
        )
        if uploaded_files:
            st.session_state.uploaded_files = uploaded_files
            st.success(f"{len(uploaded_files)} Datei(en) ausgewählt.")

    with col2:
        st.subheader("Live-Aufnahme")
        if not st.session_state.get("recording", False):
            if st.button("Live-Aufnahme starten", type="primary", use_container_width=True):
                _start_live_recording()
        else:
            if st.button("Aufnahme stoppen", type="secondary", use_container_width=True):
                st.session_state.confirm_stop = True

        if st.session_state.get("confirm_stop", False):
            render_safety_confirmation()
            # The safety confirmation is handled inline with its own buttons
            # We need to handle the confirm/cancel flow
            st.stop()

    context_text = st.text_area(
        "Vorab-Kontext (optional)",
        placeholder="Bekannte Parteien, Einsatzdetails für die KI...",
        value=st.session_state.get("context_text", ""),
        key="context_input",
    )
    st.session_state.context_text = context_text

    st.divider()

    can_start = False
    if st.session_state.get("uploaded_files"):
        can_start = True
        st.caption("Bereit für Datei-Upload-Verarbeitung.")
    if st.session_state.get("recording", False):
        can_start = False
        st.caption("Live-Aufnahme läuft... Beenden Sie die Aufnahme, um fortzufahren.")

    if st.button("Verarbeitung starten", disabled=not can_start, type="primary"):
        _process_uploaded_files()

    if st.session_state.get("recording", False):
        _poll_live_segments()


def _start_live_recording():
    from src.backend.audio_live import AudioSegment
    import sounddevice as sd
    import numpy as np
    import queue

    try:
        sample_rate = 16000
        chunk_duration = 0.03  # 30ms
        chunk_size = int(sample_rate * chunk_duration)

        q = queue.Queue(maxsize=200)
        stop_event = threading.Event()

        def audio_callback(indata, frames, time_info, status):
            if status:
                _log_error(f"Audio callback status: {status}")
            try:
                q.put_nowait(indata.copy().flatten())
            except queue.Full:
                pass

        stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            callback=audio_callback,
            blocksize=chunk_size,
            dtype=np.float32,
        )

        st.session_state.recording = True
        st.session_state.audio_queue = q
        st.session_state.stop_event = stop_event
        st.session_state.audio_stream = stream
        st.session_state.live_segments = []
        st.session_state.live_buffer = []

        stream.start()
        st.rerun()
    except Exception as e:
        _log_error(f"Failed to start recording: {e}")
        st.error(f"Fehler beim Starten der Aufnahme: {e}")


def _poll_live_segments():
    from src.backend.audio_live import AudioSegment
    import webrtcvad
    import numpy as np

    q = st.session_state.get("audio_queue")
    if not q:
        return

    sample_rate = 16000
    frame_duration_ms = 30
    frame_size = int(sample_rate * frame_duration_ms / 1000)
    silence_timeout = 10.0
    silence_frames = int(silence_timeout * 1000 / frame_duration_ms)

    vad = webrtcvad.Vad(1)

    st.markdown("**Live-Aufnahme läuft...**")
    placeholder = st.empty()

    start_time = time.time()
    if "live_start_time" not in st.session_state:
        st.session_state.live_start_time = start_time

    try:
        new_frames = []
        while not q.empty():
            try:
                chunk = q.get_nowait()
                new_frames.append(chunk)
            except queue.Empty:
                break
    except Exception:
        pass

    if "live_buffer" not in st.session_state:
        st.session_state.live_buffer = []
    if "live_vad_state" not in st.session_state:
        st.session_state.live_vad_state = {"in_speech": False, "speech_buf": [], "silence_count": 0, "speech_start_frame": 0}

    state = st.session_state.live_vad_state

    for frame_data in new_frames:
        frame = frame_data[:frame_size] if len(frame_data) >= frame_size else np.pad(frame_data, (0, max(0, frame_size - len(frame_data))))
        pcm = (np.clip(frame, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        try:
            is_speech = vad.is_speech(pcm, sample_rate)
        except Exception:
            is_speech = False

        st.session_state.live_buffer.append(frame)

        if is_speech:
            if not state["in_speech"]:
                state["in_speech"] = True
                state["speech_buf"] = [frame]
                state["speech_start_frame"] = len(st.session_state.live_buffer) - 1
            else:
                state["speech_buf"].append(frame)
            state["silence_count"] = 0
        else:
            if state["in_speech"]:
                state["silence_count"] += 1
                state["speech_buf"].append(frame)
                if state["silence_count"] >= silence_frames:
                    seg_audio = np.concatenate(state["speech_buf"]).astype(np.float32)
                    seg = AudioSegment(
                        audio=seg_audio,
                        sample_rate=sample_rate,
                        start_time=state["speech_start_frame"] * frame_duration_ms / 1000.0,
                        end_time=len(st.session_state.live_buffer) * frame_duration_ms / 1000.0,
                    )
                    st.session_state.live_segments.append(seg)
                    state["in_speech"] = False
                    state["speech_buf"] = []
                    state["silence_count"] = 0

    elapsed = time.time() - st.session_state.live_start_time
    num_segments = len(st.session_state.get("live_segments", []))
    placeholder.info(f"Laufzeit: {int(elapsed)}s | Erkannte Segmente: {num_segments}")


def _process_uploaded_files():
    from src.backend.audio_file import preprocess_audio, save_temp_wav
    from src.backend.audio_live import segment_audio, segment_file
    from src.backend.stt_client import transcribe_audio
    from src.backend.llm_client import refine_transcription

    uploaded = st.session_state.get("uploaded_files", [])
    if not uploaded:
        st.warning("Keine Dateien zum Verarbeiten.")
        return

    st.session_state.processing = True
    total_files = len(uploaded)
    raw_transmissions = []
    session_timeline_offset = 0.0

    progress_bar = st.progress(0, text="Verarbeitung gestartet...")
    status_text = st.empty()

    for i, uploaded_file in enumerate(uploaded):
        status_text.text(f"Verarbeite Datei {i + 1}/{total_files}: {uploaded_file.name}")

        try:
            with tempfile.NamedTemporaryFile(suffix=Path(uploaded_file.name).suffix, delete=False) as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name

            audio = preprocess_audio(tmp_path)
            sample_rate = 16000

            segments = segment_audio(audio, sample_rate)

            for j, seg in enumerate(segments):
                timestamp_start = _format_seconds(session_timeline_offset + seg.start_time)
                timestamp_end = _format_seconds(session_timeline_offset + seg.end_time)
                timestamp = f"{timestamp_start} - {timestamp_end}"

                try:
                    raw_text = transcribe_audio(seg.audio, sample_rate)
                except Exception as e:
                    _log_error(f"STT failed for segment in {uploaded_file.name}: {e}")
                    raw_text = "[Transkriptionsfehler]"

                refined = _refine_with_context(raw_text, session_history=raw_transmissions)

                tx = {
                    "source_file": uploaded_file.name,
                    "timestamp": timestamp,
                    "raw_text": raw_text,
                    "refined_text": refined.get("refined_text", raw_text),
                    "entities": {
                        "sender": refined.get("sender", ""),
                        "receiver": refined.get("receiver", ""),
                    },
                    "context_tags": refined.get("keywords", []),
                    "notes": refined.get("notes", ""),
                }
                raw_transmissions.append(tx)

                progress_bar.progress(
                    (i * len(segments) + j + 1) / (total_files * max(len(segments), 1)),
                    text=f"Verarbeitung: {uploaded_file.name} Segment {j + 1}/{len(segments)}",
                )

            session_timeline_offset += len(audio) / sample_rate

            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        except Exception as e:
            _log_error(f"Failed to process {uploaded_file.name}: {e}")
            st.error(f"Fehler bei {uploaded_file.name}: {e}")

    st.session_state.raw_transmissions = raw_transmissions
    st.session_state.refined_transmissions = raw_transmissions[:]

    meta = raw_transmissions[0].get("entities", {}) if raw_transmissions else {}
    all_keywords = set()
    for tx in raw_transmissions:
        all_keywords.update(tx.get("context_tags", []))
    parties = set()
    for tx in raw_transmissions:
        e = tx.get("entities", {})
        if e.get("sender"):
            parties.add(e["sender"])
        if e.get("receiver"):
            parties.add(e["receiver"])

    st.session_state.session_metadata = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "operation_name": "",
        "parties": list(parties),
        "used_models": {
            "stt_model": "Whisper-Local-REST",
            "llm_model": "qwen3.5:9b",
        },
        "total_transmissions": len(raw_transmissions),
    }

    st.session_state.edit_date = st.session_state.session_metadata["date"]
    st.session_state.edit_operation_name = ""
    st.session_state.edit_parties = ", ".join(parties)
    st.session_state.dirty_entities = False
    st.session_state.processing = False
    st.session_state.processing_complete = True
    st.session_state.phase = "validation"

    status_text.empty()
    st.rerun()


def _refine_with_context(raw_text, session_history):
    from src.backend.llm_client import refine_transcription

    context = st.session_state.get("context_text", "")
    metadata = st.session_state.get("session_metadata", {})
    date = metadata.get("date", "")
    operation = metadata.get("operation_name", "")
    parties = metadata.get("parties", [])

    history_text = ""
    for prev in session_history[-5:]:
        history_text += f"[{prev.get('timestamp', '')}] {prev.get('refined_text', '')}\n"

    try:
        return refine_transcription(
            raw_text=raw_text,
            known_parties=", ".join(parties) if parties else context,
            operation_name=operation,
            date=date,
            session_history=history_text,
            user_context=context,
        )
    except Exception as e:
        _log_error(f"LLM refinement failed: {e}")
        return {"refined_text": raw_text, "sender": "", "receiver": "", "keywords": [], "notes": f"LLM-Fehler: {e}"}


def _format_seconds(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _render_validation():
    st.header("Phase 2: Metadaten-Validierung & Self-Healing")

    transmissions = st.session_state.get("refined_transmissions", [])
    if not transmissions:
        st.warning("Keine Transkriptionen vorhanden.")
        if st.button("Zurück zur Erfassung"):
            st.session_state.phase = "ingestion"
            st.rerun()
        return

    st.subheader("Erkannte Übertragungen (Vorschau)")
    render_transmission_table(transmissions, show_raw=True)

    st.divider()
    st.subheader("Metadaten bearbeiten")

    date_val, op_val, parties_val = render_metadata_form()

    meta_changed = (
        date_val != st.session_state.get("edit_date", "") or
        op_val != st.session_state.get("edit_operation_name", "") or
        parties_val != st.session_state.get("edit_parties", "")
    )

    st.session_state.edit_date = date_val
    st.session_state.edit_operation_name = op_val
    st.session_state.edit_parties = parties_val

    st.session_state.session_metadata["date"] = date_val
    st.session_state.session_metadata["operation_name"] = op_val
    st.session_state.session_metadata["parties"] = [p.strip() for p in parties_val.split(",") if p.strip()]

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Daten aktualisieren (Self-Healing)", disabled=not meta_changed, type="secondary"):
            _perform_self_healing()

    with col2:
        if st.button("OK, Daten korrekt - Weiter zum Export", type="primary"):
            st.session_state.dirty_entities = False
            st.session_state.phase = "export"
            st.session_state.export_ready = True
            st.rerun()


def _perform_self_healing():
    from src.backend.llm_client import correct_transmission

    old_parties = st.session_state.edit_parties
    new_parties = st.session_state.get("edit_parties", old_parties)

    corrections = f"Parteien aktualisiert auf: {new_parties}"
    if st.session_state.get("edit_operation_name"):
        corrections += f"\nEinsatzbezeichnung: {st.session_state.edit_operation_name}"
    if st.session_state.get("edit_date"):
        corrections += f"\nDatum: {st.session_state.edit_date}"

    transmissions = st.session_state.get("refined_transmissions", [])
    updated = []

    progress_bar = st.progress(0, text="Self-Healing läuft...")

    for i, tx in enumerate(transmissions):
        try:
            result = correct_transmission(
                raw_text=tx["raw_text"],
                refined_text=tx["refined_text"],
                corrections=corrections,
            )
            tx["refined_text"] = result.get("refined_text", tx["refined_text"])
            tx["entities"]["sender"] = result.get("sender", tx["entities"].get("sender", ""))
            tx["entities"]["receiver"] = result.get("receiver", tx["entities"].get("receiver", ""))
            tx["context_tags"] = result.get("keywords", tx.get("context_tags", []))
            tx["notes"] = result.get("notes", "")
            updated.append(tx)
        except Exception as e:
            _log_error(f"Self-healing failed for transmission {i}: {e}")
            updated.append(tx)

        if len(transmissions) > 1:
            progress_bar.progress((i + 1) / len(transmissions))

    st.session_state.refined_transmissions = updated
    st.session_state.dirty_entities = False
    progress_bar.empty()
    st.success("Self-Healing abgeschlossen: Alle Übertragungen aktualisiert.")
    st.rerun()


def _render_export():
    st.header("Phase 3: Protokoll-Vorschau & Export")

    transmissions = st.session_state.get("refined_transmissions", [])
    meta = st.session_state.get("session_metadata", {})

    if not transmissions:
        st.warning("Keine Funksprüche für den Export vorhanden.")
        if st.button("Zurück zur Erfassung"):
            st.session_state.phase = "ingestion"
            st.rerun()
        return

    st.subheader("Einsatzmetadaten")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Datum", meta.get("date", "-"))
    with col2:
        st.metric("Einsatz", meta.get("operation_name", "-"))
    with col3:
        st.metric("Funksprüche", meta.get("total_transmissions", 0))

    st.subheader("Chronologische Timeline")
    render_transmission_table(transmissions, show_raw=True)

    st.divider()
    st.subheader("Export")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("output.json herunterladen", type="primary", use_container_width=True):
            _export_json()

    with col2:
        if st.button("protokoll.pdf herunterladen", type="primary", use_container_width=True):
            _export_pdf()

    st.divider()

    if st.button("Neue Sitzung starten", type="secondary"):
        _reset_session()
        st.rerun()


def _export_json():
    from src.backend.exporter import export_json

    os.makedirs(str(WORK_DIR), exist_ok=True)
    output_path = str(WORK_DIR / "output.json")

    session_data = {
        "session_metadata": st.session_state.get("session_metadata", {}),
        "transmissions": st.session_state.get("refined_transmissions", []),
    }

    try:
        export_json(session_data, output_path)
        with open(output_path, "r", encoding="utf-8") as f:
            content = f.read()
        st.download_button(
            label="output.json speichern",
            data=content,
            file_name="output.json",
            mime="application/json",
        )
        st.success(f"JSON exportiert nach: {output_path}")
    except Exception as e:
        _log_error(f"JSON export failed: {e}")
        st.error(f"Fehler beim JSON-Export: {e}")


def _export_pdf():
    from src.backend.exporter import export_pdf

    os.makedirs(str(WORK_DIR), exist_ok=True)
    output_path = str(WORK_DIR / "protokoll.pdf")

    session_data = {
        "session_metadata": st.session_state.get("session_metadata", {}),
        "transmissions": st.session_state.get("refined_transmissions", []),
    }

    try:
        export_pdf(session_data, output_path)
        with open(output_path, "rb") as f:
            content = f.read()
        st.download_button(
            label="protokoll.pdf speichern",
            data=content,
            file_name="protokoll.pdf",
            mime="application/pdf",
        )
        st.success(f"PDF exportiert nach: {output_path}")
    except Exception as e:
        _log_error(f"PDF export failed: {e}")
        st.error(f"Fehler beim PDF-Export: {e}")


def _cleanup_temp_files():
    tmp_dir = WORK_DIR / "tmp"
    if tmp_dir.exists():
        try:
            shutil.rmtree(str(tmp_dir))
            logger = logging.getLogger("arcta")
            logger.info("Temporary files cleaned up.")
        except OSError as e:
            _log_error(f"Cleanup failed: {e}")


def _reset_session():
    from src.backend.audio_live import AudioSegment

    _cleanup_temp_files()

    if st.session_state.get("recording"):
        stop_event = st.session_state.get("stop_event")
        if stop_event:
            stop_event.set()
        stream = st.session_state.get("audio_stream")
        if stream:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    keys_to_keep = {"phase", "recording", "audio_queue", "stop_event"}
    for key in list(st.session_state.keys()):
        if key not in keys_to_keep:
            del st.session_state[key]

    st.session_state.phase = "ingestion"
    st.session_state.mode = None
    st.session_state.context_text = ""
    st.session_state.raw_transmissions = []
    st.session_state.refined_transmissions = []
    st.session_state.session_metadata = {}
    st.session_state.edit_date = ""
    st.session_state.edit_operation_name = ""
    st.session_state.edit_parties = ""
    st.session_state.dirty_entities = False
    st.session_state.processing_complete = False
    st.session_state.export_ready = False
    st.session_state.recording = False
    st.session_state.recording_thread = None
    st.session_state.stop_event = None
    st.session_state.audio_queue = None
    st.session_state.confirm_stop = False
    st.session_state.live_segments = []
    st.session_state.live_buffer = []
    st.session_state.uploaded_files = []
    st.session_state.processing = False
