"""
ARCTA - Mehrfach-Empfänger: Aufteilung in Einzelparteien (backend.parties) und
Verwendung in Parteien-Liste, Self-Healing-Abgleich, UI und PDF.
"""
import pytest
from streamlit.testing.v1 import AppTest

from backend.parties import parties_from_transmissions, split_parties, unique_parties


@pytest.mark.parametrize("name, expected", [
    ("Lastrohr, Pumpe Rohr und Tankrohr", ["Lastrohr", "Pumpe Rohr", "Tankrohr"]),
    ("Pumpe Rohr, Lastrohr und Tankrohr", ["Pumpe Rohr", "Lastrohr", "Tankrohr"]),
    ("Lastrohr, Pumpe Rohr, Tankrohr", ["Lastrohr", "Pumpe Rohr", "Tankrohr"]),
    ("Tank Leiben sowie Rüst Melk", ["Tank Leiben", "Rüst Melk"]),
    ("Florian Melk & Rettung Melk", ["Florian Melk", "Rettung Melk"]),
    ("Einsatzleitung", ["Einsatzleitung"]),
    ("Kommando Rohr", ["Kommando Rohr"]),
    ("Hundertschaft", ["Hundertschaft"]),        # „und" nur als ganzes Wort
    ("Sundern Nord", ["Sundern Nord"]),
    ("UNBEKANNT", []),
    ("", []),
    (None, []),
])
def test_split_parties(name, expected):
    assert split_parties(name) == expected


def test_unique_parties_dedup_case_insensitive():
    assert unique_parties(["Lastrohr und Tankrohr", "tankrohr", "Pumpe Rohr, Lastrohr"]) == \
        ["Lastrohr", "Tankrohr", "Pumpe Rohr"]


def _tx(sender, receiver, start=0.0):
    return {"entities": {"sender": sender, "receiver": receiver},
            "timestamp_relative": {"start": start, "end": start + 1}, "raw_text": "x",
            "refined_text": f"{receiver} von {sender}, kommen.", "priority": "NORMAL"}


def test_parties_from_transmissions():
    txs = [_tx("Einsatzleitung", "Lastrohr, Pumpe Rohr und Tankrohr"),
           _tx("Pumpe Rohr", "Einsatzleitung"), _tx("Tankrohr", "UNBEKANNT")]
    assert parties_from_transmissions(txs) == \
        ["Einsatzleitung", "Lastrohr", "Pumpe Rohr", "Tankrohr"]


def test_reconcile_splits_and_matches_individual_parties():
    from frontend.views import reconcile_parties
    txs = [_tx("Einsatzleitung", "Lastrohr, Pumpe Rohr und Tankrohr")]
    # Benutzer-Tippfehler „Tankroh" wird auf die Einzelpartei abgeglichen, nicht auf die Sammelzeile
    assert reconcile_parties(["Einsatzleitung", "Lastrohr", "Pumpe Rohr", "Tankroh"], txs) == \
        ["Einsatzleitung", "Lastrohr", "Pumpe Rohr", "Tankrohr"]
    # Ein (alter) Sammeleintrag in der Liste wird aufgeteilt
    assert reconcile_parties(["Lastrohr, Pumpe Rohr und Tankrohr"], txs) == \
        ["Lastrohr", "Pumpe Rohr", "Tankrohr"]


def test_pdf_parties_split_and_sorted():
    from backend.exporter import sorted_parties, transmission_table_rows
    assert sorted_parties(["Pumpe Rohr, Lastrohr und Tankrohr", "Einsatzleitung", "Lastrohr"]) == \
        ["Einsatzleitung", "Lastrohr", "Pumpe Rohr", "Tankrohr"]
    # Empfänger-Zelle bleibt unverändert mit allen Angesprochenen
    [row] = transmission_table_rows([_tx("Einsatzleitung", "Lastrohr, Pumpe Rohr und Tankrohr")])
    assert row[1] == "Lastrohr, Pumpe Rohr und Tankrohr"


def _add_app():
    import streamlit as st
    from frontend.components import render_parties_editor
    st.session_state["result"] = render_parties_editor(["Einsatzleitung"])


def test_add_party_splits_input():
    at = AppTest.from_function(_add_app)
    at.run()
    at.text_input(key="field_party_new").input("Lastrohr und Tankrohr")
    at.button[-1].click().run()
    assert at.session_state["result"] == ["Einsatzleitung", "Lastrohr", "Tankrohr"]
