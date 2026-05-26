"""
ARCTA - Automated Radio Communication Transcription & Analysis
Zentrale Streamlit-Anwendung
"""
import os
import sys
import logging
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Projekt-Root zum Python-Path hinzufügen
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("arcta")

st.set_page_config(page_title="ARCTA", page_icon="📻", layout="wide")

st.title("ARCTA – Automated Radio Communication Transcription & Analysis")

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

from src.frontend.views import render_phase

render_phase()