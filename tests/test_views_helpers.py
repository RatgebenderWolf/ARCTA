"""Tests für reine Hilfsfunktionen des Self-Healings (frontend/views.py)."""
from frontend.views import leftover_names, removed_party_names


def _tx(sender, receiver, text):
    return {"entities": {"sender": sender, "receiver": receiver}, "refined_text": text,
            "raw_text": "x", "timestamp_relative": {"start": 0.0, "end": 1.0}}


TXS = [
    _tx("Florian Mank", "Tank Leiben", "Tank Leiben von Florian Mank, kommen."),
    _tx("Florian", "Mück", "Alle von Florian an Mück."),
    _tx("Florian Melk", "Alle", "Alle von Florian Melk."),
    _tx("UNBEKANNT", "UNBEKANNT", "..."),
]


def test_removed_party_names_with_hints():
    removed = removed_party_names(["Florian Melk", "Tank Leiben"], TXS)
    assert removed == {"Florian": "Florian Melk", "Florian Mank": "Florian Melk", "Mück": None}


def test_collective_call_not_removed():
    assert "Alle" not in removed_party_names(["Florian Melk"], TXS)


def test_leftover_names_word_boundary():
    assert leftover_names(["Mück", "Florian Mank", "Melk"], TXS) == ["Mück", "Florian Mank", "Melk"]
    healed = [_tx("Florian Melk", "Tank Leiben", "Tank Leiben von Florian Melk, kommen.")]
    assert leftover_names(["Florian Mank", "Mück"], healed) == []
    assert leftover_names(["Mank"], [_tx("A", "B", "Mankell")]) == []


def test_leftover_ignores_names_inside_valid_party():
    healed = [_tx("Florian Melk", "Alle", "Alle von Florian Melk.")]
    assert leftover_names(["Florian"], healed, ["Florian Melk"]) == []
    assert leftover_names(["Florian"], [_tx("Florian", "Alle", "x")], ["Florian Melk"]) == ["Florian"]
