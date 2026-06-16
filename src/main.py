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
st.title("ARCTA – Automated Radio Communication Transcription & Analysis")

# --- Session State Initialization ---
if "pipeline_step" not in st.session_state:
    st.session_state.pipeline_step = "UPLOAD"
    st.session_state.user_context = ""
    st.session_state.transmissions_data = []
    st.session_state.session_metadata = {}
    st.session_state.uploaded_files = []
    st.session_state.processing = False

from frontend.views import render_phase  # noqa: E402

render_phase()

st.sidebar.divider()
st.sidebar.caption(f"ARCTA v0.2.0 | Schritt: {st.session_state.pipeline_step}")

try:
    import yaml as _yaml
    from backend.stt_client import get_effective_model_name as _stt_effective_model
    from backend.llm_client import get_effective_model_name as _llm_effective_model

    with open(SRC_DIR.parent / "config" / "config.yaml", "r", encoding="utf-8") as _f:
        _cfg = _yaml.safe_load(_f)
    _stt_mode = str(_cfg.get("stt_service", {}).get("mode", "local")).lower()
    _llm_mode = str(_cfg.get("llm_service", {}).get("mode", "local")).lower()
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
