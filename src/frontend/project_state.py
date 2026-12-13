"""
ARCTA - Projekt-Persistenz im Frontend: verbindet st.session_state mit backend.project_store.

- Die aktive Projekt-ID steht in ``st.session_state.project_id`` UND in der URL
  (``?projekt=<id>``). Nach einem Browser-Refresh ist die Session leer, die URL aber noch
  da → ``restore_from_url()`` lädt den gespeicherten Stand.
- ``autosave()`` schreibt den Stand bei jeder Änderung (Vergleich per Snapshot) auf Platte.
- Gelöscht wird ein Projekt nur über ``end_project()`` (Button „Projekt beenden").
"""
import json
import logging
import uuid
from typing import Any, Dict

import streamlit as st

from backend import project_store

logger = logging.getLogger("arcta.projects")

QUERY_KEY = "projekt"

# Zustand, der zum Weiterarbeiten nötig ist (inkl. noch nicht synchronisierter Formularwerte).
PERSIST_KEYS = (
    "pipeline_step",
    "user_context",
    "transmissions_data",
    "session_metadata",
    "field_date",
    "field_operation_name",
    "field_parties_list",
    "healing_pending",  # unterbrochenes Self-Healing → nach Refresh fortsetzbar
)
_SNAPSHOT_KEY = "_project_snapshot"


def _collect() -> Dict[str, Any]:
    return {k: st.session_state[k] for k in PERSIST_KEYS if k in st.session_state}


def _snapshot(state: Dict[str, Any]) -> str:
    return json.dumps(state, sort_keys=True, ensure_ascii=False, default=str)


def _apply(state: Dict[str, Any]) -> None:
    for key in PERSIST_KEYS:
        if key in state:
            st.session_state[key] = state[key]
        else:
            st.session_state.pop(key, None)
    st.session_state.uploaded_files = []
    st.session_state.processing = False


def _set_url(project_id: str) -> None:
    if st.query_params.get(QUERY_KEY) != project_id:
        st.query_params[QUERY_KEY] = project_id


def _clear_url() -> None:
    if QUERY_KEY in st.query_params:
        del st.query_params[QUERY_KEY]


def active_project_id() -> str:
    return st.session_state.get("project_id") or ""


def open_project(project_id: str) -> bool:
    """Lädt ein gespeichertes Projekt in die laufende Session."""
    data = project_store.load_project(project_id) if project_store.is_valid_id(project_id) else None
    if not data:
        return False
    _apply(data["state"])
    st.session_state.project_id = project_id
    st.session_state[_SNAPSHOT_KEY] = _snapshot(_collect())
    _set_url(project_id)
    return True


def restore_from_url() -> None:
    """Nach Refresh/Neustart: Projekt aus ``?projekt=<id>`` wiederherstellen.

    Läuft zu Beginn jedes Reruns; hält außerdem die URL mit der aktiven ID synchron
    (z. B. nach einem Seitenwechsel, der die Query-Parameter verwirft).
    """
    url_id = st.query_params.get(QUERY_KEY)
    current = active_project_id()
    if url_id and url_id != current:
        if open_project(url_id):
            return
        _clear_url()
        st.toast("Gespeichertes Projekt nicht gefunden.", icon="⚠️")
    if current and not url_id:
        _set_url(current)


def start_project() -> str:
    """Legt für den aktuellen Stand ein neues Projekt an (nach der Verarbeitung)."""
    project_id = uuid.uuid4().hex
    st.session_state.project_id = project_id
    st.session_state.pop(_SNAPSHOT_KEY, None)
    autosave()
    _set_url(project_id)
    return project_id


def autosave() -> None:
    """Speichert den Projektstand, wenn er sich seit dem letzten Speichern geändert hat."""
    project_id = active_project_id()
    if not project_id:
        return
    state = _collect()
    snap = _snapshot(state)
    if snap == st.session_state.get(_SNAPSHOT_KEY):
        return
    try:
        project_store.save_project(project_id, state)
        st.session_state[_SNAPSHOT_KEY] = snap
    except Exception as e:  # Speichern darf die UI nie abbrechen
        logger.error("Autosave für Projekt %s fehlgeschlagen: %s", project_id, e)


def _clear_session(keep_settings: bool = True) -> None:
    settings = {k: v for k, v in st.session_state.items()
                if keep_settings and str(k).startswith("set_")}
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state.update(settings)
    st.session_state.pipeline_step = "UPLOAD"
    st.session_state.user_context = ""
    st.session_state.transmissions_data = []
    st.session_state.session_metadata = {}
    st.session_state.uploaded_files = []
    st.session_state.processing = False
    _clear_url()


def close_project() -> None:
    """Zurück zum Upload; das Projekt bleibt gespeichert und kann fortgesetzt werden."""
    autosave()
    _clear_session()


def end_project() -> None:
    """Projekt beenden: gespeicherten Stand löschen und Session zurücksetzen."""
    project_id = active_project_id()
    if project_id:
        project_store.delete_project(project_id)
    _clear_session()
