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
