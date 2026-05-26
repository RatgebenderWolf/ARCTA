"""
ARCTA - Automated Radio Communication Transcription & Analysis
Zentrale Streamlit-Anwendung mit State-Management und Error-Logging.
"""
import logging
import os
from datetime import datetime
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
WORK_DIR = SRC_DIR.parent / "work"
os.makedirs(str(WORK_DIR), exist_ok=True)

load_dotenv(SRC_DIR.parent / ".env")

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
if "phase" not in st.session_state:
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

from frontend.views import render_phase

render_phase()

st.sidebar.divider()
st.sidebar.caption(f"ARCTA v0.1.0 | Phase: {st.session_state.phase}")
if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0:
    with st.sidebar.expander("Fehler-Log"):
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()[-20:]
            st.code("".join(lines), language="log")
