"""
ARCTA - UI Components
Wiederverwendbare Widgets, Fortschrittsanzeigen, Tabellen.
"""
import streamlit as st
import pandas as pd


def render_progress_bar(current: int, total: int, label: str = "Verarbeitung"):
    if total > 0:
        progress = min(current / total, 1.0)
        st.progress(progress, text=f"{label}: {current}/{total}")


def render_transmission_table(transmissions: list, show_raw: bool = True):
    if not transmissions:
        st.info("Keine Funksprüche vorhanden.")
        return

    rows = []
    for i, tx in enumerate(transmissions):
        row = {
            "Nr.": i + 1,
            "Zeitstempel": tx.get("timestamp", "-"),
            "Quelldatei": tx.get("source_file", "-"),
        }
        if show_raw:
            row["STT-Rohdaten"] = tx.get("raw_text", "")
        row["LLM-verfeinert"] = tx.get("refined_text", "")
        row["Sender"] = tx.get("entities", {}).get("sender", "-")
        row["Empfänger"] = tx.get("entities", {}).get("receiver", "-")
        row["Tags"] = ", ".join(tx.get("context_tags", []))
        rows.append(row)

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_metadata_form():
    col1, col2, col3 = st.columns(3)

    with col1:
        date_val = st.text_input("Einsatzdatum", value=st.session_state.get("edit_date", ""), key="field_date")
    with col2:
        op_val = st.text_input("Einsatzbezeichnung", value=st.session_state.get("edit_operation_name", ""), key="field_operation_name")
    with col3:
        parties_val = st.text_input("Beteiligte Parteien (kommagetrennt)", value=st.session_state.get("edit_parties", ""), key="field_parties")

    return date_val, op_val, parties_val


def render_safety_confirmation():
    st.warning("Sind Sie sicher, dass Sie die Aufnahme stoppen möchten?")
    col1, col2 = st.columns(2)
    with col1:
        confirm = st.button("Ja, wirklich stoppen", type="primary")
    with col2:
        cancel = st.button("Abbrechen")
    return confirm, cancel
