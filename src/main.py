"""
ARCTA - Automated Radio Communication Transcription & Analysis
Streamlit-Hauptanwendung: Logging, State-Initialisierung, Phasen-Orchestrierung.
"""
import logging
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

# Anwendungsversion — gepflegt in src/version.py (mit CHANGELOG.md synchron halten).
from version import APP_VERSION  # noqa: E402

WORK_DIR = SRC_DIR.parent / "work"
os.makedirs(str(WORK_DIR), exist_ok=True)

load_dotenv(SRC_DIR.parent / ".env", override=True)

LOG_FILE = str(WORK_DIR / "errors.log")

file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setLevel(logging.WARNING)
file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
stream_handler = logging.StreamHandler()
stream_handler.setLevel(getattr(logging, os.getenv("LOG_LEVEL", "INFO")))

logging.basicConfig(
    level=logging.DEBUG,
    handlers=[file_handler, stream_handler],
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger("arcta")

st.set_page_config(page_title="ARCTA", page_icon="📻", layout="wide")

# --- Session State Initialization ---
if "pipeline_step" not in st.session_state:
    st.session_state.pipeline_step = "UPLOAD"
    st.session_state.user_context = ""
    st.session_state.transmissions_data = []
    st.session_state.session_metadata = {}
    st.session_state.uploaded_files = []
    st.session_state.processing = False

from frontend.views import render_phase, render_project_sidebar, render_settings_sidebar  # noqa: E402
from frontend import project_state  # noqa: E402
from frontend.trace_view import render_llm_trace_page  # noqa: E402


def _apply_runtime_overrides():
    """Wendet die Sitzungs-Einstellungen (Einstellungsseite) als Prozess-Override an.

    Wird bei jedem Rerun NACH ``load_dotenv`` aufgerufen, damit die UI-Auswahl die
    Werte aus ``.env`` / ``config.yaml`` für diese Sitzung übersteuert. Es wird nichts
    auf Platte geschrieben — nach einem Neustart gelten wieder die Datei-Defaults.
    """
    ss = st.session_state
    for state_key, env_key in (
        ("set_stt_mode", "STT_MODE"),
        ("set_stt_model", "STT_ONLINE_MODEL"),
        ("set_llm_mode", "LLM_MODE"),
        ("set_llm_model", "LLM_ONLINE_MODEL"),
    ):
        value = ss.get(state_key)
        if value:
            os.environ[env_key] = str(value)


def _page_pipeline():
    """Hauptseite: Upload → Validierung → Export."""
    st.title("ARCTA – Automated Radio Communication Transcription & Analysis")
    render_phase()


_apply_runtime_overrides()
# Projekt nach Browser-Refresh aus ?projekt=<id> wiederherstellen; Änderungen aus
# Callbacks/vorigem Lauf sichern (st.rerun() bricht vor dem Autosave am Ende ab).
project_state.restore_from_url()
project_state.autosave()
_pipeline_page = st.Page(_page_pipeline, title="Verarbeitung", icon="📻",
                         url_path="verarbeitung", default=True)
_nav = st.navigation([
    _pipeline_page,
    st.Page(render_llm_trace_page, title="LLM-Protokoll", icon="🧾", url_path="llm-protokoll"),
])
# 🏠 Startseite: zurück zum Upload; ein offenes Projekt wird geschlossen (bleibt gespeichert).
if st.sidebar.button("🏠 Startseite", key="nav_home", width="stretch",
                     help="Zurück zum Upload. Ein offenes Projekt bleibt gespeichert und "
                          "kann unter „Gespeicherte Projekte“ fortgesetzt werden.",
                     on_click=project_state.close_project
                     if project_state.active_project_id() else None):
    st.switch_page(_pipeline_page)
_nav.run()
project_state.autosave()

render_project_sidebar()
render_settings_sidebar()
st.sidebar.divider()
st.sidebar.caption(f"ARCTA v{APP_VERSION} | Schritt: {st.session_state.pipeline_step}")

try:
    import yaml as _yaml
    from backend.stt_client import get_effective_model_name as _stt_effective_model
    from backend.llm_client import get_effective_model_name as _llm_effective_model

    with open(SRC_DIR.parent / "config" / "config.yaml", "r", encoding="utf-8") as _f:
        _cfg = _yaml.safe_load(_f)
    # Effektiver Modus respektiert den Sitzungs-Override (STT_MODE / LLM_MODE).
    _stt_mode = os.getenv("STT_MODE", str(_cfg.get("stt_service", {}).get("mode", "local"))).lower()
    _llm_mode = os.getenv("LLM_MODE", str(_cfg.get("llm_service", {}).get("mode", "local"))).lower()
    # Effektive Modellnamen (respektiert .env-Overrides STT_ONLINE_MODEL / LLM_ONLINE_MODEL)
    _stt_model = _stt_effective_model()
    _llm_model = _llm_effective_model()
    st.sidebar.caption(f"STT: {_stt_mode} ({_stt_model}) | LLM: {_llm_mode} ({_llm_model})")
except Exception as _e:
    logger.warning("Could not display mode in sidebar: %s", _e)

if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0:
    with st.sidebar.expander("Fehler-Log"):
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()[-20:]
            st.code("".join(lines), language="log")
