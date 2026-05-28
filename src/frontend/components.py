"""
ARCTA - UI Components
Wiederverwendbare Widgets: Übertragungstabelle, Metadaten-Formular.
"""
import streamlit as st
import pandas as pd


def render_transmission_table(transmissions: list):
    if not transmissions:
        st.info("Keine Funksprüche vorhanden.")
        return

    rows = []
    for i, tx in enumerate(transmissions):
        ts_rel = tx.get("timestamp_relative", {})
        start = ts_rel.get("start", 0.0) if isinstance(ts_rel, dict) else 0.0
        rows.append({
            "Nr.": i + 1,
            "Zeitstempel": tx.get("timestamp_formatted", "-"),
            "Quelldatei": tx.get("source_file", "-"),
            "STT-Rohdaten": tx.get("raw_text", ""),
            "LLM-verfeinert": tx.get("refined_text", ""),
            "Sender": tx.get("entities", {}).get("sender", "-"),
            "Empfänger": tx.get("entities", {}).get("receiver", "-"),
            "Typ": tx.get("message_type", "-"),
            "Priorität": tx.get("priority", "NORMAL"),
            "Tags": ", ".join(tx.get("context_tags", [])),
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_metadata_form(meta: dict) -> tuple[str, str, str]:
    col1, col2, col3 = st.columns(3)

    with col1:
        date_val = st.text_input(
            "Einsatzdatum",
            value=meta.get("date", ""),
            key="field_date",
        )
    with col2:
        op_val = st.text_input(
            "Einsatzbezeichnung",
            value=meta.get("operation_name", ""),
            key="field_operation_name",
        )
    with col3:
        parties_val = st.text_input(
            "Beteiligte Parteien (kommagetrennt)",
            value=", ".join(meta.get("parties", [])),
            key="field_parties",
        )

    return date_val, op_val, parties_val
