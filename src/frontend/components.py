"""
ARCTA - UI Components
Wiederverwendbare Widgets: Übertragungstabelle, Metadaten-Formular.
"""
import streamlit as st
import pandas as pd


# Streamlit-Datagrid bricht Text erst ab einer Zeilenhöhe > 4rem (64 px) um.
TABLE_CONTAINER_KEY = "tx_table"
TABLE_HEIGHT_PX = 520          # sichtbarer Ausschnitt, darin wird gescrollt
ROW_HEIGHT_MIN_PX = 70
ROW_HEIGHT_MAX_PX = 150
_LINE_PX = 19
TS_COL_PX = 135                # „00:05:30 - 00:05:34" in einer Zeile
TEXT_COL_PX = 320              # STT-Rohdaten / LLM-verfeinert (Startbreite, ziehbar)
_CHARS_PER_LINE = 44           # Schätzung bei TEXT_COL_PX


def table_row_height(texts) -> int:
    """Zeilenhöhe so, dass der längste Funkspruch (bis zur Obergrenze) umgebrochen
    vollständig sichtbar ist; mindestens 70 px, damit das Grid überhaupt umbricht."""
    longest = max((len(t or "") for t in texts), default=0)
    lines = max(1, -(-longest // _CHARS_PER_LINE))
    return max(ROW_HEIGHT_MIN_PX, min(ROW_HEIGHT_MAX_PX, lines * _LINE_PX + 12))


def source_file_ranges(transmissions: list) -> list:
    """Zusammenhängende Nr.-Bereiche je Audiodatei: [(von, bis, datei), ...] (1-basiert)."""
    ranges = []
    for i, tx in enumerate(transmissions, 1):
        src = tx.get("source_file") or "-"
        if ranges and ranges[-1][2] == src:
            ranges[-1][1] = i
        else:
            ranges.append([i, i, src])
    return [tuple(r) for r in ranges]


def _format_ranges(ranges: list) -> str:
    return " · ".join(f"Nr. {a}–{b}: {src}" if a != b else f"Nr. {a}: {src}"
                      for a, b, src in ranges)


def render_transmission_table(transmissions: list):
    if not transmissions:
        st.info("Keine Funksprüche vorhanden.")
        return

    rows = []
    for i, tx in enumerate(transmissions):
        rows.append({
            "Nr.": i + 1,
            "Zeitstempel": tx.get("timestamp_formatted", "-"),
            "STT-Rohdaten": tx.get("raw_text", ""),
            "LLM-verfeinert": tx.get("refined_text", ""),
            "Sender": tx.get("entities", {}).get("sender", "-"),
            "Empfänger": tx.get("entities", {}).get("receiver", "-"),
            "Typ": tx.get("message_type", "-"),
            # source_file / priority / context_tags bleiben im Datensatz (Export),
            # werden hier nicht angezeigt; die Audiodateien stehen unter der Tabelle.
        })

    df = pd.DataFrame(rows)
    texts = list(df["STT-Rohdaten"]) + list(df["LLM-verfeinert"])
    # Scrollbarer Ausschnitt, Spaltenbreite per Maus ziehbar; Text wird umgebrochen
    # (row_height > 64 px). Sehr lange Sprüche: Zelle anklicken zeigt den ganzen Text.
    # Manuelles Vergrößern (Griff unten rechts) sperren: die Tabelle ließ sich sonst über
    # nachfolgende Elemente ziehen. Streamlit bietet dafür keinen Parameter — der Griff ist
    # ein absolut positioniertes <div> mit Inline-Style „cursor: se-resize".
    st.html(f"<style>.st-key-{TABLE_CONTAINER_KEY} [data-testid='stDataFrameResizable'] "
            "div[style*='se-resize'] {display: none !important;}</style>")
    with st.container(key=TABLE_CONTAINER_KEY):
        _render_grid(df, texts)
    st.caption("🎧 Audiodateien: " + _format_ranges(source_file_ranges(transmissions))
               + " — Spaltenbreite per Maus am Spaltenrand ändern; Zelle anklicken zeigt den vollen Text.")


def _render_grid(df, texts):
    st.dataframe(
        df, hide_index=True, width="stretch",
        height=min(TABLE_HEIGHT_PX, 38 + len(df) * table_row_height(texts)),
        row_height=table_row_height(texts),
        column_config={
            "Nr.": st.column_config.NumberColumn(width=45),
            "Zeitstempel": st.column_config.TextColumn(width=TS_COL_PX),
            "STT-Rohdaten": st.column_config.TextColumn(width=TEXT_COL_PX),
            "LLM-verfeinert": st.column_config.TextColumn(width=TEXT_COL_PX),
            "Sender": st.column_config.TextColumn(width="medium"),
            "Empfänger": st.column_config.TextColumn(width="medium"),
            "Typ": st.column_config.TextColumn(width=80),
        },
    )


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
