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
            # priority / context_tags bleiben im Datensatz (Export), werden hier nicht angezeigt
        })

    df = pd.DataFrame(rows)
    # st.table statt st.dataframe: lange Funksprüche werden umgebrochen statt abgeschnitten,
    # damit der gesamte Text ohne Aufklappen geprüft werden kann.
    st.table(df, hide_index=True, border="horizontal")


PARTIES_KEY = "field_parties_list"


def _add_party():
    from backend.parties import split_parties

    parties = st.session_state[PARTIES_KEY]
    # „A und B" / „A, B" ergibt einzelne Parteien
    for name in split_parties(st.session_state.get("field_party_new") or ""):
        if name.casefold() not in {p.casefold() for p in parties}:
            parties.append(name)


def _remove_party(index: int):
    parties = st.session_state[PARTIES_KEY]
    if 0 <= index < len(parties):
        parties.pop(index)


def render_parties_editor(initial: list) -> list:
    """Bearbeitbare Liste der beteiligten Parteien: ➖ entfernt, ➕ fügt hinzu."""
    if PARTIES_KEY not in st.session_state:
        st.session_state[PARTIES_KEY] = list(initial)
    parties = st.session_state[PARTIES_KEY]

    st.markdown("**Beteiligte Parteien**")
    if not parties:
        st.caption("Keine Parteien erfasst.")
    for i, party in enumerate(parties):
        c_name, c_btn = st.columns([8, 1], vertical_alignment="center")
        c_name.markdown(f"- {party}")
        c_btn.button("➖", key=f"party_rm_{i}_{party}", help=f"„{party}“ entfernen",
                     on_click=_remove_party, args=(i,))

    with st.form("party_add_form", clear_on_submit=True, border=False):
        c_new, c_add = st.columns([8, 1], vertical_alignment="bottom")
        c_new.text_input("Neue Partei", key="field_party_new",
                         placeholder="Rufzeichen / Einheit eingeben")
        c_add.form_submit_button("➕", help="Partei hinzufügen", on_click=_add_party)

    return list(parties)


def _use_operation_suggestion(suggestion: str):
    st.session_state["field_operation_name"] = suggestion


def render_metadata_form(meta: dict) -> tuple[str, str, list]:
    col1, col2 = st.columns(2)

    # Bei wiederhergestelltem Projekt liegen die Werte schon in session_state —
    # dann kein ``value=`` übergeben (sonst Streamlit-Warnung „default + Session State").
    def _initial(key: str, value: str) -> dict:
        return {} if key in st.session_state else {"value": value}

    with col1:
        date_val = st.text_input(
            "Einsatzdatum",
            key="field_date",
            **_initial("field_date", meta.get("date", "")),
        )
    suggestion = (meta.get("operation_name_suggestion") or "").strip()
    with col2:
        op_val = st.text_input(
            "Einsatzbezeichnung",
            key="field_operation_name",
            **_initial("field_operation_name", meta.get("operation_name", "")),
            placeholder=suggestion or "Einsatzbezeichnung eingeben",
            help="Von der KI aus dem Funkverkehr vorgeschlagen — kann frei überschrieben werden.",
        )
        if suggestion and op_val.strip() != suggestion:
            c_hint, c_btn = st.columns([5, 2], vertical_alignment="center")
            c_hint.caption(f"🤖 KI-Vorschlag: „{suggestion}“")
            c_btn.button("↩️ Vorschlag übernehmen", key="op_name_use_suggestion",
                         on_click=_use_operation_suggestion, args=(suggestion,))
        elif suggestion:
            st.caption("🤖 KI-Vorschlag — kann überschrieben werden.")
        elif "operation_name_suggestion" in meta:  # ältere Projekte kennen den Key nicht
            st.caption("Kein KI-Vorschlag verfügbar — bitte manuell eintragen.")

    parties_val = render_parties_editor(meta.get("parties", []))

    return date_val, op_val, parties_val
