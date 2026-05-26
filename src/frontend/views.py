"""
ARCTA - UI Views
Rendert die 3 Phasen der Anwendung.
"""
import streamlit as st


def render_phase():
    phase = st.session_state.phase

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
        st.file_uploader(
            "Audio-Dateien hochladen",
            type=["wav", "opus", "mp3"],
            accept_multiple_files=True,
        )

    with col2:
        st.subheader("Live-Aufnahme")
        st.button("Live-Aufnahme starten", disabled=True)

    st.text_area(
        "Vorab-Kontext (optional)",
        placeholder="Bekannte Parteien, Einsatzdetails für die KI...",
    )

    st.button("Verarbeitung starten", disabled=True)


def _render_validation():
    st.header("Phase 2: Metadaten-Validierung")
    st.info("Diese Phase wird im nächsten Schritt implementiert.")


def _render_export():
    st.header("Phase 3: Protokoll-Vorschau & Export")
    st.info("Diese Phase wird im nächsten Schritt implementiert.")