"""Tests für die Fortschrittsberechnung der Verarbeitung (frontend/progress.py)."""
import pytest

from frontend.progress import STAGES, overall_fraction, stage_line, stt_part


def test_weights_sum_to_one():
    assert sum(w for _, _, w in STAGES) == pytest.approx(1.0)


def test_overall_fraction_monotonic_over_stages():
    points = [overall_fraction(k, p) for k, _, _ in STAGES for p in (0.0, 0.5, 1.0)]
    assert points == sorted(points)
    assert points[0] == 0.0 and points[-1] == pytest.approx(1.0)


def test_overall_fraction_clamps_part():
    assert overall_fraction("stt", -1) == 0.0
    assert overall_fraction("name", 5) == pytest.approx(1.0)


def test_stt_part_per_file():
    assert stt_part(0, 2, 0, 10) == pytest.approx(0.05)   # Datei 1 nach VAD
    assert stt_part(0, 2, 10, 10) == pytest.approx(0.5)   # Datei 1 fertig
    assert stt_part(1, 2, 5, 10) == pytest.approx(0.775)
    assert stt_part(1, 2, 1, 0) == pytest.approx(1.0)     # Datei ohne Segmente


def test_stage_line_marks():
    line = stage_line("segment")
    assert line.startswith("✅ Audio & Transkription")
    assert "⏳ **Funkverkehr-Grenzen**" in line
    assert "⬜ Einsatzbezeichnung" in line
    assert "⏳" not in stage_line(None)
