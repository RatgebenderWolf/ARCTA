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
from difflib import SequenceMatcher
from pathlib import Path

import streamlit as st
import yaml

from backend.parties import parties_from_transmissions, unique_parties
from frontend import project_state
from frontend.components import PARTIES_KEY, render_metadata_form, render_transmission_table
from frontend.progress import PipelineProgress, stt_part

WORK_DIR = Path(__file__).resolve().parent.parent.parent / "work"
CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"
logger = logging.getLogger("arcta.views")

# Fix definierte Modell-Auswahl für die Einstellungsseite (Online-Modelle, OpenRouter).
STT_MODEL_CHOICES = [
    "mistralai/voxtral-mini-transcribe",
    "microsoft/mai-transcribe-1.5",
    "openai/gpt-4o-transcribe",
]
LLM_MODEL_CHOICES = [
    "openai/gpt-5.5",
    "google/gemini-3.5-flash",
    "google/gemini-3.5-flash:nitro",
    "qwen/qwen3.7-max",
    "minimax/minimax-m3",
    "xiaomi/mimo-v2.5-pro",
    "deepseek/deepseek-v4-flash",
]


def _seed_state(key: str, value):
    """Setzt einen Default in session_state, ohne eine vorhandene Auswahl zu überschreiben."""
    if key not in st.session_state:
        st.session_state[key] = value


def _model_options(choices: list, current: str) -> list:
    """Fixe Auswahlliste; ein abweichendes aktuelles Modell wird voran gestellt, damit es wählbar bleibt."""
    return choices if current in choices else [current, *choices]


def render_settings_sidebar():
    """Sitzungs-Einstellungen: Modus (local/online) und Online-Modell je Service.

    Persistiert NICHT auf Platte — die Auswahl liegt in session_state und wird in
    ``main.py`` vor jedem Rerun als Prozess-Override (``os.environ``) angewandt. Nach
    einem App-Neustart gelten wieder die Werte aus ``config.yaml`` / ``.env``.
    """
    from backend.stt_client import _get_mode as _stt_mode, _get_online_model as _stt_online_model
    from backend.llm_client import _get_mode as _llm_mode, _get_online_model as _llm_online_model

    # Defaults aus dem aktuell effektiven Zustand (respektiert bereits gesetzte Overrides).
    _seed_state("set_stt_mode", _stt_mode() if _stt_mode() in ("local", "online") else "online")
    _seed_state("set_stt_model", _stt_online_model())
    _seed_state("set_llm_mode", _llm_mode() if _llm_mode() in ("local", "online") else "online")
    _seed_state("set_llm_model", _llm_online_model())

    with st.sidebar.expander("⚙️ Einstellungen", expanded=False):
        st.caption("Gilt nur für diese Sitzung — wird nicht gespeichert.")

        st.markdown("**STT (Spracherkennung)**")
        st.radio("Modus", ["local", "online"], key="set_stt_mode", horizontal=True)
        stt_opts = _model_options(STT_MODEL_CHOICES, st.session_state["set_stt_model"])
        st.selectbox(
            "Online-Modell", stt_opts, key="set_stt_model",
            disabled=(st.session_state["set_stt_mode"] == "local"),
            help="Nur im Online-Modus wirksam. Lokal läuft Whisper (REST).",
        )

        st.divider()
        st.markdown("**LLM (Veredelung)**")
        st.radio("Modus", ["local", "online"], key="set_llm_mode", horizontal=True)
        llm_opts = _model_options(LLM_MODEL_CHOICES, st.session_state["set_llm_model"])
        st.selectbox(
            "Online-Modell", llm_opts, key="set_llm_model",
            disabled=(st.session_state["set_llm_mode"] == "local"),
            help="Nur im Online-Modus wirksam. Lokal läuft Ollama (config.yaml).",
        )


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

    _render_saved_projects()


_STEP_LABELS = {"UPLOAD": "Upload", "VALIDATION": "Validierung", "EXPORTED": "Export"}


def _render_saved_projects():
    """Liste der gespeicherten Projekte: fortsetzen oder endgültig löschen."""
    from backend.project_store import list_projects

    projects = list_projects()
    if not projects:
        return
    st.divider()
    st.subheader("📁 Gespeicherte Projekte")
    st.caption("Projekte bleiben gespeichert, bis sie beendet werden — auch nach einem "
               "Browser-Refresh oder Neustart der App.")
    for p in projects:
        c_info, c_open, c_del = st.columns([6, 2, 2], vertical_alignment="center")
        c_info.markdown(
            f"**{p['title']}**  \n"
            f"Phase: {_STEP_LABELS.get(p['pipeline_step'], p['pipeline_step'])} · "
            f"{p['transmissions']} Funksprüche · Datum {p['date'] or '–'} · "
            f"zuletzt geändert {p['updated_at'].replace('T', ' ')}")
        c_open.button("▶️ Fortsetzen", key=f"proj_open_{p['project_id']}",
                      on_click=project_state.open_project, args=(p["project_id"],),
                      width="stretch")
        with c_del.popover("🗑️ Löschen", width="stretch"):
            st.warning(f"Projekt „{p['title']}“ endgültig löschen?")
            st.button("Endgültig löschen", key=f"proj_del_{p['project_id']}", type="primary",
                      on_click=_delete_saved_project, args=(p["project_id"],))


def _delete_saved_project(project_id: str):
    from backend.project_store import delete_project

    if project_id == project_state.active_project_id():
        _end_project()
    else:
        delete_project(project_id)


def render_project_sidebar():
    """Sidebar-Block für das aktive Projekt: schließen (bleibt gespeichert) oder beenden."""
    if not project_state.active_project_id():
        return
    from backend.project_store import project_title

    title = project_title({k: st.session_state.get(k) for k in
                           ("session_metadata", "transmissions_data")})
    with st.sidebar.container(border=True):
        st.markdown(f"📁 **Projekt:** {title}")
        st.caption("Wird automatisch gespeichert — ein Refresh verliert nichts.")
        st.button("Projekt schließen", key="proj_close", width="stretch",
                  help="Zurück zum Upload. Das Projekt bleibt gespeichert und kann "
                       "später fortgesetzt werden.",
                  on_click=project_state.close_project)
        _render_end_project_popover("proj_end_sidebar", st.sidebar)


def _render_end_project_popover(key: str, where=st):
    with where.popover("🗑️ Projekt beenden", width="stretch"):
        st.warning("Das Projekt wird **endgültig gelöscht** (Funksprüche, Metadaten, "
                   "LLM-Protokoll, temporäre Audiodateien). Exporte vorher herunterladen!")
        st.button("Projekt beenden & löschen", key=key, type="primary",
                  on_click=_end_project)


def _process_uploaded_files():
    from backend.audio_file import preprocess_audio, segment_audio
    from backend.stt_client import transcribe_segment, get_effective_model_name as _stt_model_name
    from backend.llm_client import get_effective_model_name as _llm_model_name
    from backend.llm_client import reset_llm_trace

    uploaded = st.session_state.get("uploaded_files", [])
    if not uploaded:
        st.warning("Keine Dateien zum Verarbeiten.")
        return

    reset_llm_trace()

    st.session_state.processing = True
    total_files = len(uploaded)
    transmissions: list = []
    file_stats: dict = {}
    session_offset = 0.0
    user_context = st.session_state.get("user_context", "")

    progress = PipelineProgress()
    status_box = st.status("Verarbeitung läuft…", expanded=True)

    for i, uploaded_file in enumerate(uploaded):
        status_box.update(label=f"Datei {i + 1}/{total_files}: {uploaded_file.name}")
        status_box.write(f"📂 **{uploaded_file.name}** — Konvertierung (Mono, 16 kHz) & VAD…")
        file_label = f"Datei {i + 1}/{total_files} ({uploaded_file.name})"
        progress.update("stt", i / total_files, f"{file_label} · Konvertierung & VAD")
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
            progress.update("stt", stt_part(i, total_files, 0, n_chunks),
                            f"{file_label} · {n_chunks} Segment(e) erkannt")

            for j, chunk in enumerate(chunks):
                global_start = session_offset + chunk.start_time
                global_end = session_offset + chunk.end_time
                seg_label = (
                    f"Segment {j + 1}/{n_chunks} "
                    f"[{_fmt(chunk.start_time)}–{_fmt(chunk.end_time)}]"
                )

                try:
                    progress.update("stt", stt_part(i, total_files, j, n_chunks),
                                    f"{file_label} · Segment {j + 1}/{n_chunks}")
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

                # Reines STT — keine LLM-Veredelung pro Segment mehr. Die
                # Korrektur/Klassifikation erfolgt gesamthaft pro Funkverkehr
                # nach Abschluss der STT-Phase (_refine_conversations).
                base = {
                    "transmission_id": str(uuid.uuid4()),
                    "source_file": uploaded_file.name,
                    "timestamp_relative": {"start": global_start, "end": global_end},
                    "timestamp_formatted": (
                        f"{_fmt(chunk.start_time)} - {_fmt(chunk.end_time)}"
                    ),
                    "entities": {"sender": "UNBEKANNT", "receiver": "UNBEKANNT"},
                    "message_type": "Meldung",
                    "priority": "NORMAL",
                    "context_tags": [],
                }

                if len(raw_text.strip()) < 3:
                    logger.info("Segment %s chunk %d: raw_text zu kurz (%d Zeichen), als Squelch markiert.",
                                uploaded_file.name, j, len(raw_text.strip()))
                    status_box.write(
                        f"⏭️ {seg_label}: kein verwertbarer Text (Squelch/Rauschen)."
                    )
                    tx = {
                        **base,
                        "raw_text": "",
                        "refined_text": "[Kein Text erkannt — mögliches Squelch/Rauschen]",
                    }
                else:
                    status_box.write(f"📝 {seg_label} STT: „{raw_text[:90]}“")
                    # refined_text vorläufig = raw_text (wird beim Verkehrs-Review ersetzt).
                    tx = {**base, "raw_text": raw_text, "refined_text": raw_text}

                transmissions.append(tx)
                progress.update("stt", stt_part(i, total_files, j + 1, n_chunks),
                                f"{file_label} · Segment {j + 1}/{n_chunks}")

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

    # STT-Phase abgeschlossen — jetzt Funkverkehre abgrenzen (LLM-Grenzprüfung)
    # und jeden Verkehr gesamthaft in EINEM LLM-Call veredeln.
    operation_name = ""
    if transmissions:
        status_box.update(label="Funkverkehr-Veredelung…")
        transmissions = _refine_conversations(transmissions, user_context, file_stats,
                                              status_box, progress)
        progress.update("name", 0.0, "LLM schlägt eine Einsatzbezeichnung vor")
        operation_name = _suggest_operation_name(transmissions, user_context, file_stats, status_box)
    progress.finish()

    # Einzelparteien: Mehrfach-Empfänger („A, B und C") werden aufgeteilt.
    parties = sorted(parties_from_transmissions(transmissions), key=str.casefold)

    st.session_state.transmissions_data = transmissions
    st.session_state.session_metadata = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "operation_name": operation_name,
        # Unveränderter KI-Vorschlag (operation_name selbst ist vom Nutzer überschreibbar).
        "operation_name_suggestion": operation_name,
        "parties": parties,
        "user_context": user_context,
        "used_models": {
            "stt_model": _stt_model_name(),
            "llm_model": _llm_model_name(),
        },
        "total_transmissions": len(transmissions),
        "file_stats": file_stats,
    }
    # Formular-State der Validierung verwerfen, damit die neuen Metadaten vorbelegt werden.
    for key in ("field_date", "field_operation_name", "field_parties_list"):
        st.session_state.pop(key, None)
    st.session_state.processing = False
    st.session_state.pipeline_step = "VALIDATION"
    # Ab hier ist der Stand ein „Projekt": gespeichert unter work/projects/, übersteht Refresh.
    project_state.start_project()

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


def _attribute_llm_cost(file_stats: dict, src: str, dt: float, cost) -> None:
    """Schreibt LLM-Laufzeit (dt) und -Kosten einem File in file_stats gut."""
    if src not in file_stats:
        return
    if dt:
        file_stats[src]["llm_runtime_seconds"] = round(
            file_stats[src].get("llm_runtime_seconds", 0.0) + dt, 2)
    new_cost = _add_cost(file_stats[src].get("llm_cost_usd"), cost)
    file_stats[src]["llm_cost_usd"] = round(new_cost, 6) if new_cost is not None else None


def _attach_squelch(refined: list, squelch: list) -> None:
    """Ordnet jeden Squelch-Eintrag dem zeitlich nächsten veredelten Funkspruch
    zu (übernimmt dessen session_id)."""
    if not refined:
        sid = str(uuid.uuid4())
        for s in squelch:
            s["session_id"] = sid
        return
    for s in squelch:
        ss = s["timestamp_relative"]["start"]
        nearest = min(refined, key=lambda t: abs(t["timestamp_relative"]["start"] - ss))
        s["session_id"] = nearest["session_id"]


def _refine_conversations(transmissions: list, user_context: str,
                          file_stats: dict, status_box, progress=None) -> list:
    """Grenzt die Rohsegmente in Funkverkehre ab (Heuristik + LLM-Grenzprüfung)
    und veredelt jeden Verkehr gesamthaft in EINEM LLM-Call."""
    from backend.conversation import group_into_conversations
    from backend.llm_client import review_conversation, segment_conversations

    content = [tx for tx in transmissions if (tx.get("raw_text") or "").strip()]
    squelch = [tx for tx in transmissions if not (tx.get("raw_text") or "").strip()]

    if not content:
        sid = str(uuid.uuid4())
        for tx in squelch:
            tx["session_id"] = sid
        return squelch

    # 1. Heuristische Vorgruppierung (Timing + ENDE im Rohtext) — dient als Fallback.
    heuristic = group_into_conversations(content, _get_session_timeout())

    # 2. LLM-Grenzprüfung: verifiziert/korrigiert die Verkehrsgrenzen (nicht nur ENDE).
    status_box.write("🧩 LLM prüft die Funkverkehr-Grenzen…")
    if progress:
        progress.update("segment", 0.0, "LLM prüft, wo Funkverkehre beginnen und enden")
    t0 = time.perf_counter()
    seg = segment_conversations(content, user_context)
    _attribute_llm_cost(file_stats, _dominant_source(content),
                        time.perf_counter() - t0, seg.get("cost_usd"))
    groups = seg.get("groups") or heuristic
    if seg.get("groups"):
        status_box.write(f"✅ {len(groups)} Funkverkehr(e) vom LLM bestätigt/korrigiert.")
    else:
        status_box.write(f"⚠️ LLM-Grenzprüfung ohne Ergebnis — heuristische Gruppierung ({len(groups)}).")

    # 3. Jeden Verkehr gesamthaft veredeln (ein LLM-Call pro Funkverkehr).
    result: list = []
    for gi, group in enumerate(groups, 1):
        session_id = str(uuid.uuid4())
        status_box.write(f"🔁 Funkverkehr {gi}/{len(groups)}: {len(group)} Funksprüche werden veredelt…")
        if progress:
            progress.update("review", (gi - 1) / len(groups),
                            f"Funkverkehr {gi}/{len(groups)} ({len(group)} Funksprüche)")
        t0 = time.perf_counter()
        rev = review_conversation(group, user_context)
        _attribute_llm_cost(file_stats, _dominant_source(group),
                            time.perf_counter() - t0, rev.get("cost_usd"))

        reviewed = rev.get("transmissions")
        if not reviewed:
            for tx in group:
                tx["session_id"] = session_id
            result.extend(group)
            err = rev.get("error") or "kein gültiges LLM-Ergebnis"
            status_box.write(f"⚠️ Funkverkehr {gi}: Veredelung fehlgeschlagen ({err}) — Rohtext behalten.")
            st.warning(f"LLM-Veredelung für Funkverkehr {gi} fehlgeschlagen: {err}")
            continue

        new_txs = _build_reviewed_transmissions(reviewed, group, session_id)
        result.extend(new_txs)
        status_box.write(f"✅ Funkverkehr {gi}: {len(group)} → {len(new_txs)} Funksprüche nach Veredelung.")

    # 4. Squelch den Verkehren zeitlich zuordnen und alles chronologisch sortieren.
    _attach_squelch(result, squelch)
    return sorted(result + squelch, key=lambda t: t["timestamp_relative"]["start"])


def _suggest_operation_name(transmissions: list, user_context: str,
                            file_stats: dict, status_box) -> str:
    """KI-Vorschlag für die Einsatzbezeichnung (Vorbelegung im Metadaten-Formular)."""
    from backend.llm_client import suggest_operation_name

    status_box.write("🏷️ LLM schlägt eine Einsatzbezeichnung vor…")
    t0 = time.perf_counter()
    res = suggest_operation_name(transmissions, user_context)
    _attribute_llm_cost(file_stats, _dominant_source(transmissions),
                        time.perf_counter() - t0, res.get("cost_usd"))
    name = res.get("operation_name") or ""
    status_box.write(f"✅ Einsatzbezeichnung: {name}" if name
                     else "⚠️ Kein Vorschlag für die Einsatzbezeichnung.")
    return name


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

    _render_healing_notice()

    st.subheader("Erkannte Funksprüche")
    render_transmission_table(transmissions)

    st.divider()
    st.subheader("Metadaten bearbeiten")

    meta = st.session_state.get("session_metadata", {})
    date_val, op_val, parties_val = render_metadata_form(meta)

    col1, col2 = st.columns(2)

    # Immer aktiv: auch ohne neue Änderung (z. B. nach einem unterbrochenen Lauf) kann
    # das gesamte Protokoll erneut mit den aktuellen Angaben geprüft werden.
    heal_clicked = col1.button(
        "Protokoll neu synchronisieren", type="secondary",
        help="Self-Healing: Die KI prüft ALLE Funkverkehre erneut mit Ihren Angaben "
             "(Einsatzbezeichnung, Datum, Parteien). Aus der Liste entfernte Namen gelten "
             "als Fehlerkennung und werden im Protokoll ersetzt.")

    with col2:
        if st.button("Protokoll validieren & abschließen", type="primary", key="validate_done"):
            st.session_state.session_metadata["date"] = date_val
            st.session_state.session_metadata["operation_name"] = op_val
            st.session_state.session_metadata["parties"] = list(parties_val)
            st.session_state.session_metadata["total_transmissions"] = len(transmissions)
            st.session_state.pipeline_step = "EXPORTED"
            st.rerun()

    if heal_clicked:  # Lauf in voller Breite unter den Buttons rendern
        st.session_state.session_metadata["date"] = date_val
        st.session_state.session_metadata["operation_name"] = op_val
        st.session_state.session_metadata["parties"] = list(parties_val)
        _start_self_healing(op_val, parties_val, date_val)


PARTY_MATCH_THRESHOLD = 0.75


def _transmission_entities(transmissions: list) -> list:
    """Einzelparteien aller Sender/Empfänger (≠ UNBEKANNT; Mehrfach-Empfänger aufgeteilt)."""
    return parties_from_transmissions(transmissions)


def reconcile_parties(parties: list, transmissions: list) -> list:
    """Gleicht die Parteien-Liste an die Schreibweise in den Funksprüchen an.

    Eine Partei, die exakt (ohne Groß-/Kleinschreibung) als Sender/Empfänger vorkommt,
    bleibt. Sonst wird sie durch den ähnlichsten Sender/Empfänger ersetzt, sofern
    dieser ausreichend ähnlich ist (≥ ``PARTY_MATCH_THRESHOLD``) und nicht schon einer
    anderen Partei entspricht. Parteien ohne Treffer bleiben unverändert (der Benutzer
    darf Parteien ergänzen, die im Funk nicht als Sender/Empfänger auftreten).
    """
    parties = unique_parties(parties)  # z. B. „A und B" vom Benutzer → zwei Parteien
    entities = _transmission_entities(transmissions)
    entity_keys = {e.casefold() for e in entities}
    taken = {p.casefold() for p in parties if p.casefold() in entity_keys}
    result, seen = [], set()
    for party in parties:
        name = party
        if party.casefold() not in entity_keys:
            best, best_ratio = None, 0.0
            for ent in entities:
                if ent.casefold() in taken:
                    continue
                ratio = SequenceMatcher(None, party.casefold(), ent.casefold()).ratio()
                if ratio > best_ratio:
                    best, best_ratio = ent, ratio
            if best is not None and best_ratio >= PARTY_MATCH_THRESHOLD:
                name = best
                taken.add(best.casefold())
        if name.casefold() not in seen:
            seen.add(name.casefold())
            result.append(name)
    return result


HEALING_KEY = "healing_pending"      # offener/unterbrochener Self-Healing-Lauf (persistiert)
HEALING_NOTICE_KEY = "_healing_notice"  # Ergebnis-Meldung nach dem Rerun (transient)
REMOVED_HINT_THRESHOLD = 0.6


def removed_party_names(parties: list, transmissions: list) -> dict:
    """Sender/Empfänger im Protokoll, die der Benutzer aus der Parteien-Liste entfernt hat.

    Rückgabe ``{name: vermutlich gemeinte Partei | None}`` — die Namen gelten beim
    Self-Healing als Fehlerkennungen. Sammelrufe („Alle") zählen nicht.
    """
    from backend.llm_client import COLLECTIVE_CALLS

    valid = unique_parties(parties)
    keys = {p.casefold() for p in valid}
    removed = {}
    for ent in _transmission_entities(transmissions):
        if ent.casefold() in keys or ent.casefold() in COLLECTIVE_CALLS:
            continue
        best, best_ratio = None, 0.0
        for p in valid:
            ratio = SequenceMatcher(None, ent.casefold(), p.casefold()).ratio()
            if ratio > best_ratio:
                best, best_ratio = p, ratio
        removed[ent] = best if best_ratio >= REMOVED_HINT_THRESHOLD else None
    return removed


def leftover_names(names: list, transmissions: list, parties: list = ()) -> list:
    """Welche der (falschen) Namen kommen nach dem Self-Healing noch im Protokoll vor?

    Vorkommen innerhalb einer gültigen Partei zählen nicht („Florian" in „Florian Melk").
    """
    import re

    valid = sorted(unique_parties(list(parties)), key=len, reverse=True)
    valid_pat = (re.compile("|".join(re.escape(p) for p in valid), re.IGNORECASE)
                 if valid else None)

    def _strip(text: str) -> str:
        return valid_pat.sub(" ", text or "") if valid_pat else (text or "")

    left = []
    for name in names:
        pat = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        for tx in transmissions:
            ent = tx.get("entities") or {}
            if any(pat.search(_strip(v)) for v in
                   (ent.get("sender"), ent.get("receiver"), tx.get("refined_text"))):
                left.append(name)
                break
    return left


def _start_self_healing(op_val: str, parties_val: list, date_val: str):
    """„Protokoll neu synchronisieren": ALLE Funkverkehre werden mit den Korrekturen des
    Benutzers erneut gesamthaft von der KI geprüft (ein Call je Funkverkehr)."""
    from backend.exporter import conversation_blocks
    from backend.llm_client import build_healing_corrections

    transmissions = st.session_state.get("transmissions_data", [])
    removed = removed_party_names(parties_val, transmissions)
    session_ids = []
    for block in conversation_blocks(transmissions):
        sid = block[0].get("session_id")
        if not sid or sid in session_ids:  # Altbestand ohne/mit doppelter ID adressierbar machen
            sid = str(uuid.uuid4())
            for tx in block:
                tx["session_id"] = sid
        session_ids.append(sid)
    st.session_state[HEALING_KEY] = {
        "corrections": build_healing_corrections(op_val, list(parties_val), date_val, removed),
        "removed": list(removed),
        "parties": list(parties_val),
        "remaining": session_ids,
        "total": len(session_ids),
        "failed": 0,
    }
    _run_self_healing()


def _run_self_healing():
    """Arbeitet die offenen Funkverkehre ab. Der Stand wird nach jedem Verkehr gespeichert;
    wird der Lauf unterbrochen (Klick, Refresh), lässt er sich fortsetzen."""
    from backend.llm_client import review_conversation
    from frontend.progress import HEALING_STAGES, PipelineProgress

    pending = st.session_state[HEALING_KEY]
    total = max(pending["total"], 1)
    user_context = st.session_state.get("user_context", "")
    file_stats = st.session_state.session_metadata.setdefault("file_stats", {})

    st.info("⏳ Self-Healing läuft — die KI prüft alle Funkverkehre mit Ihren Korrekturen. "
            "Bitte bis zum Abschluss nicht klicken (ein Klick unterbricht den Lauf; "
            "er kann danach fortgesetzt werden).")
    progress = PipelineProgress(HEALING_STAGES, start_text="Self-Healing gestartet…")
    status_box = st.status("Self-Healing läuft…", expanded=True)
    if pending["removed"]:
        status_box.write("❌ Als falsch markiert: " + ", ".join(f"„{n}“" for n in pending["removed"]))

    for sid in list(pending["remaining"]):
        done = pending["total"] - len(pending["remaining"])
        txs = st.session_state.transmissions_data
        block = [t for t in txs if t.get("session_id") == sid]
        content = [t for t in block if (t.get("raw_text") or "").strip()]
        squelch = [t for t in block if not (t.get("raw_text") or "").strip()]
        label = f"Funkverkehr {done + 1}/{pending['total']} ({len(content)} Funksprüche)"
        progress.update("heal", done / total, label)
        status_box.update(label=f"Self-Healing: {label}")

        new_block = block
        if content:
            t0 = time.perf_counter()
            rev = review_conversation(content, user_context,
                                      corrections=pending["corrections"], label="Self-Healing")
            _attribute_llm_cost(file_stats, _dominant_source(content),
                                time.perf_counter() - t0, rev.get("cost_usd"))
            if rev.get("transmissions"):
                new_block = _build_reviewed_transmissions(rev["transmissions"], content, sid) + squelch
                status_box.write(f"✅ {label}: geprüft → {len(new_block) - len(squelch)} Funksprüche")
            else:
                pending["failed"] += 1
                status_box.write(f"⚠️ {label}: KI-Prüfung fehlgeschlagen "
                                 f"({rev.get('error') or 'kein gültiges Ergebnis'}) — unverändert")

        rest = [t for t in txs if t.get("session_id") != sid]
        st.session_state.transmissions_data = sorted(
            rest + new_block, key=lambda t: t["timestamp_relative"]["start"])
        pending["remaining"].remove(sid)
        project_state.autosave()  # Zwischenstand sichern (Unterbrechung → fortsetzbar)

    progress.finish("Self-Healing abgeschlossen")
    status_box.update(label="Self-Healing abgeschlossen ✅", state="complete", expanded=False)
    _finish_self_healing(pending)
    st.rerun()


def _finish_self_healing(pending: dict):
    updated = st.session_state.transmissions_data
    # Die KI kann die vom Benutzer eingegebenen Parteinamen beim Self-Healing anders
    # schreiben (z. B. „Lotze" → „Lotse"). Damit Parteien-Liste und Protokoll
    # übereinstimmen, wird die Liste auf die Schreibweise der Funksprüche abgeglichen.
    parties = reconcile_parties(pending["parties"], updated)
    st.session_state.session_metadata["parties"] = parties
    st.session_state.session_metadata["total_transmissions"] = len(updated)
    st.session_state[PARTIES_KEY] = list(parties)
    st.session_state[HEALING_NOTICE_KEY] = {
        "total": pending["total"],
        "failed": pending["failed"],
        "leftover": leftover_names(pending["removed"], updated, parties),
    }
    st.session_state.pop(HEALING_KEY, None)


def _render_healing_notice():
    notice = st.session_state.pop(HEALING_NOTICE_KEY, None)
    if notice:
        ok = notice["total"] - notice["failed"]
        msg = f"Self-Healing abgeschlossen: {ok}/{notice['total']} Funkverkehre von der KI neu geprüft."
        (st.success if not notice["failed"] else st.warning)(msg)
        if notice["leftover"]:
            st.warning("Diese als falsch markierten Namen kommen noch im Protokoll vor: "
                       + ", ".join(f"„{n}“" for n in notice["leftover"])
                       + " — bitte in der Tabelle prüfen oder erneut synchronisieren.")
    pending = st.session_state.get(HEALING_KEY)
    if pending:
        done = pending["total"] - len(pending["remaining"])
        st.warning(f"⏸️ Self-Healing wurde unterbrochen ({done}/{pending['total']} "
                   f"Funkverkehre erledigt).")
        c1, c2 = st.columns(2)
        resume = c1.button("▶️ Self-Healing fortsetzen", key="healing_resume", type="primary")
        if c2.button("Abbrechen (Zwischenstand behalten)", key="healing_discard"):
            _finish_self_healing(pending)
            st.rerun()
        if resume:
            _run_self_healing()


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
        if st.button("output.json herunterladen", type="primary", width="stretch"):
            _export_json(meta, transmissions)
    with col_p:
        if st.button("protokoll.pdf herunterladen", type="primary", width="stretch"):
            _export_pdf(meta, transmissions)

    st.divider()
    _render_evaluation_export(meta, transmissions)

    st.divider()
    c_back, c_end = st.columns(2)
    c_back.button("⬅️ Zurück zur Validierung", key="back_to_validation", width="stretch",
                  help="Nachträglich Metadaten ändern oder neu synchronisieren.",
                  on_click=_back_to_validation)
    with c_end:
        _render_end_project_popover("proj_end_export")


def _back_to_validation():
    st.session_state.pipeline_step = "VALIDATION"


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
            width="stretch",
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


def _end_project():
    """Projekt beenden: gespeicherten Stand, LLM-Protokoll und temporäres Audio löschen."""
    from backend.llm_client import reset_llm_trace

    _cleanup_temp_audio()
    reset_llm_trace()
    project_state.end_project()


def _fmt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
