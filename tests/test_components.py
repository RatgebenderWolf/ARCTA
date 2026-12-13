"""
ARCTA - UI-Komponenten Tests (Streamlit AppTest)
"""
from streamlit.testing.v1 import AppTest


def _parties_app():
    import streamlit as st
    from frontend.components import render_metadata_form

    _, _, parties = render_metadata_form({"parties": ["Florian Melk", "Tank Leiben"]})
    st.session_state["result"] = parties


def _run():
    at = AppTest.from_function(_parties_app)
    at.run()
    return at


class TestPartiesEditor:
    def test_seeded_from_metadata(self):
        at = _run()
        assert at.session_state["result"] == ["Florian Melk", "Tank Leiben"]

    def test_remove_party(self):
        at = _run()
        at.button(key="party_rm_0_Florian Melk").click().run()
        assert at.session_state["result"] == ["Tank Leiben"]

    def test_add_party(self):
        at = _run()
        at.text_input(key="field_party_new").input("  Rettung   Melk ")
        at.button[-1].click().run()
        assert at.session_state["result"] == ["Florian Melk", "Tank Leiben", "Rettung Melk"]

    def test_add_duplicate_ignored(self):
        at = _run()
        at.text_input(key="field_party_new").input("tank leiben")
        at.button[-1].click().run()
        assert at.session_state["result"] == ["Florian Melk", "Tank Leiben"]


def _tx(sender, receiver, priority="FLASH", tags=("KOMMEN",)):
    return {"timestamp_formatted": "00:00:01 - 00:00:02", "source_file": "a.wav",
            "raw_text": "r", "refined_text": "t",
            "entities": {"sender": sender, "receiver": receiver},
            "message_type": "Meldung", "priority": priority, "context_tags": list(tags)}


def _table_app():
    from frontend.components import render_transmission_table
    render_transmission_table([{
        "timestamp_formatted": "00:00:01 - 00:00:02", "source_file": "a.wav",
        "raw_text": "r", "refined_text": "t",
        "entities": {"sender": "Florian Melk", "receiver": "Tank Leiben"},
        "message_type": "Meldung", "priority": "FLASH", "context_tags": ["KOMMEN"]}])


class TestTransmissionTable:
    def test_priority_and_tags_hidden(self):
        at = AppTest.from_function(_table_app, default_timeout=10)
        at.run()
        assert not at.exception
        cols = list(at.dataframe[0].value.columns)
        assert "Priorität" not in cols and "Tags" not in cols
        assert {"Sender", "Empfänger", "Typ"} <= set(cols)


def _long_text_app():
    from frontend.components import render_transmission_table
    render_transmission_table([{
        "timestamp_formatted": "00:00:01 - 00:00:20", "source_file": "a.wav",
        "raw_text": "r " * 200, "refined_text": "Langer Funkspruch " * 30,
        "entities": {"sender": "A", "receiver": "B"}, "message_type": "Meldung"}])


class TestTransmissionTableWrap:
    def test_scrollable_wrapping_grid_without_source_column(self):
        at = AppTest.from_function(_long_text_app, default_timeout=10)
        at.run()
        assert not at.exception
        df = at.dataframe[0].value
        assert "Quelldatei" not in df.columns
        assert df["LLM-verfeinert"][0] == "Langer Funkspruch " * 30
        assert any("Nr. 1: a.wav" in c.value for c in at.caption)

    def test_row_height_enables_wrapping(self):
        from frontend.components import ROW_HEIGHT_MAX_PX, table_row_height
        assert table_row_height(["kurz"]) > 64          # Grid bricht erst ab > 64 px um
        assert table_row_height(["x" * 200]) > table_row_height(["x" * 60])
        assert table_row_height(["x" * 5000]) == ROW_HEIGHT_MAX_PX

    def test_source_file_ranges(self):
        from frontend.components import _format_ranges, source_file_ranges
        txs = [{"source_file": f} for f in ["a.wav"] * 7 + ["b.wav"] * 8 + ["c.wav"]]
        assert source_file_ranges(txs) == [(1, 7, "a.wav"), (8, 15, "b.wav"), (16, 16, "c.wav")]
        assert _format_ranges(source_file_ranges(txs)) == \
            "Nr. 1–7: a.wav · Nr. 8–15: b.wav · Nr. 16: c.wav"


class TestReconcileParties:
    def test_llm_spelling_replaces_user_spelling(self):
        from frontend.views import reconcile_parties
        txs = [_tx("Florian Lotse", "Tank Leiben"), _tx("Tank Leiben", "Florian Lotse")]
        assert reconcile_parties(["Tank Leiben", "Florian Lotze"], txs) == \
            ["Tank Leiben", "Florian Lotse"]

    def test_short_name(self):
        from frontend.views import reconcile_parties
        assert reconcile_parties(["Lotze"], [_tx("Lotse", "Melk")]) == ["Lotse"]

    def test_exact_match_case_insensitive_kept(self):
        from frontend.views import reconcile_parties
        assert reconcile_parties(["tank leiben"], [_tx("Tank Leiben", "X")]) == ["tank leiben"]

    def test_unmatched_user_party_kept(self):
        from frontend.views import reconcile_parties
        assert reconcile_parties(["Rettung Melk"], [_tx("Florian Lotse", "Tank Leiben")]) == \
            ["Rettung Melk"]

    def test_no_steal_of_entity_already_listed(self):
        from frontend.views import reconcile_parties
        # „Tank Leibn" darf nicht auf „Tank Leiben" gemappt werden, das schon gelistet ist
        assert reconcile_parties(["Tank Leiben", "Tank Leibn"], [_tx("Tank Leiben", "X")]) == \
            ["Tank Leiben", "Tank Leibn"]

    def test_unknown_ignored(self):
        from frontend.views import reconcile_parties
        assert reconcile_parties(["UNBEKANT"], [_tx("UNBEKANNT", "UNBEKANNT")]) == ["UNBEKANT"]
