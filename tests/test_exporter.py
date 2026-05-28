"""
ARCTA - Exporter Tests
Validates JSON schema (new format) and PDF generation (Helvetica, timeline layout).
"""
import json
import os

import pytest
from backend.exporter import _format_timestamp, export_json, export_pdf


@pytest.fixture
def sample_session_data():
    return {
        "session_metadata": {
            "date": "2026-05-27",
            "operation_name": "Brandeinsatz Übung Amstetten",
            "parties": ["Tank Leiben", "Einsatzleitung", "Florian Amstetten"],
            "used_models": {
                "stt_model": "Whisper-Local-REST-Verbose",
                "llm_model": "qwen3.5:9b",
            },
            "total_transmissions": 2,
        },
        "transmissions": [
            {
                "transmission_id": "4a1b2c3d-e4f5-6a7b-8c9d-0e1f2a3b4c5d",
                "source_file": "einsatz_audio_part1.wav",
                "timestamp_relative": {"start": 12.4, "end": 16.2},
                "timestamp_formatted": "00:00:12 - 00:00:16",
                "raw_text": "florian amstetten von tank leiben kommen",
                "refined_text": "Florian Amstetten von Tank Leiben, kommen.",
                "entities": {
                    "sender": "Tank Leiben",
                    "receiver": "Florian Amstetten",
                },
                "message_type": "Meldung",
                "priority": "NORMAL",
                "context_tags": ["KOMMEN"],
            },
            {
                "transmission_id": "5b2c3d4e-f5a6-7b8c-9d0e-1f2a3b4c5d6e",
                "source_file": "einsatz_audio_part1.wav",
                "timestamp_relative": {"start": 95.0, "end": 100.0},
                "timestamp_formatted": "00:01:35 - 00:01:40",
                "raw_text": "einsatzleitung von tank leiben ende",
                "refined_text": "Einsatzleitung von Tank Leiben, ENDE.",
                "entities": {
                    "sender": "Tank Leiben",
                    "receiver": "Einsatzleitung",
                },
                "message_type": "Meldung",
                "priority": "NORMAL",
                "context_tags": ["ENDE"],
            },
        ],
    }


class TestFormatTimestamp:
    def test_zero(self):
        assert _format_timestamp(0) == "00:00:00"

    def test_minutes_seconds(self):
        assert _format_timestamp(95) == "00:01:35"

    def test_hours(self):
        assert _format_timestamp(3661) == "01:01:01"


class TestJsonExport:
    def test_creates_file(self, sample_session_data, tmp_path):
        out = str(tmp_path / "output.json")
        path = export_json(sample_session_data, out)
        assert os.path.exists(path)

    def test_utf8_umlauts(self, sample_session_data, tmp_path):
        out = str(tmp_path / "output.json")
        export_json(sample_session_data, out)
        with open(out, "r", encoding="utf-8") as f:
            content = f.read()
        assert "Übung" in content

    def test_all_required_fields(self, sample_session_data, tmp_path):
        out = str(tmp_path / "output.json")
        export_json(sample_session_data, out)
        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "session_metadata" in data
        assert "transmissions" in data
        meta = data["session_metadata"]
        for key in ["date", "operation_name", "parties", "used_models", "total_transmissions"]:
            assert key in meta, f"Missing metadata key: {key}"
        for tx in data["transmissions"]:
            for key in ["transmission_id", "timestamp_relative", "timestamp_formatted",
                        "raw_text", "refined_text", "entities", "message_type",
                        "priority", "context_tags"]:
                assert key in tx, f"Missing transmission key: {key}"

    def test_transmission_entities_structure(self, sample_session_data, tmp_path):
        out = str(tmp_path / "output.json")
        export_json(sample_session_data, out)
        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        for tx in data["transmissions"]:
            assert "sender" in tx["entities"]
            assert "receiver" in tx["entities"]

    def test_file_is_valid_json(self, sample_session_data, tmp_path):
        out = str(tmp_path / "output.json")
        export_json(sample_session_data, out)
        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, dict)


class TestPdfExport:
    def test_creates_pdf_file(self, sample_session_data, tmp_path):
        out = str(tmp_path / "protokoll.pdf")
        path = export_pdf(sample_session_data, out)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 100

    def test_pdf_has_valid_header(self, sample_session_data, tmp_path):
        out = str(tmp_path / "protokoll.pdf")
        export_pdf(sample_session_data, out)
        with open(out, "rb") as f:
            content = f.read()
        assert content.startswith(b"%PDF")
        assert len(content) > 500

    def test_pdf_no_transmissions_handled(self, tmp_path):
        data = {
            "session_metadata": {
                "date": "2026-05-27",
                "operation_name": "Test",
                "parties": [],
                "used_models": {"stt_model": "x", "llm_model": "y"},
                "total_transmissions": 0,
            },
            "transmissions": [],
        }
        out = str(tmp_path / "empty.pdf")
        path = export_pdf(data, out)
        assert os.path.exists(path)

    def test_pdf_with_special_chars(self, tmp_path):
        data = {
            "session_metadata": {
                "date": "2026-05-27",
                "operation_name": "Brandeinsatz Übung & Ärger",
                "parties": ["Feuerwehr Öblarn"],
                "used_models": {"stt_model": "x", "llm_model": "y"},
                "total_transmissions": 1,
            },
            "transmissions": [
                {
                    "transmission_id": "abc",
                    "source_file": "test.wav",
                    "timestamp_relative": {"start": 0.0, "end": 5.0},
                    "timestamp_formatted": "00:00:00 - 00:00:05",
                    "raw_text": "test",
                    "refined_text": "Übergabe an Feuerwehr Öblarn.",
                    "entities": {"sender": "Einsatzleitung", "receiver": "Feuerwehr Öblarn"},
                    "message_type": "Befehl",
                    "priority": "NORMAL",
                    "context_tags": [],
                }
            ],
        }
        out = str(tmp_path / "umlauts.pdf")
        path = export_pdf(data, out)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 200
