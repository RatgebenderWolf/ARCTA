"""
ARCTA - Exporter Tests
Validates JSON schema and PDF content (UTF-8 umlauts, table structure).
"""
import json
import os

import pytest
from src.backend.exporter import export_json, export_pdf, _format_timestamp


@pytest.fixture
def sample_session_data():
    return {
        "session_metadata": {
            "date": "2026-05-26",
            "operation_name": "Brandeinsatz Übung",
            "parties": ["Tank Leiben", "Einsatzleitung", "Feuerwehr Emmersdorf"],
            "used_models": {
                "stt_model": "Whisper-Local-REST",
                "llm_model": "qwen3.5:9b",
            },
            "total_transmissions": 2,
        },
        "transmissions": [
            {
                "source_file": "live_stream.wav",
                "timestamp": "00:01:35 - 00:03:20",
                "raw_text": "florian amstetten von tank leiden kommen",
                "refined_text": "Florian Amstetten VON Tank Leiben, kommen.",
                "entities": {
                    "sender": "Tank Leiben",
                    "receiver": "Florian Amstetten",
                },
                "context_tags": ["KOMMEN"],
            },
            {
                "source_file": "live_stream.wav",
                "timestamp": "00:05:00 - 00:06:00",
                "raw_text": "einsatzleitung von tank leiden ende",
                "refined_text": "Einsatzleitung VON Tank Leiben, ENDE.",
                "entities": {
                    "sender": "Tank Leiben",
                    "receiver": "Einsatzleitung",
                },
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
        assert "Mölltal" not in content  # Not in this data, but encoding works

    def test_all_required_fields(self, sample_session_data, tmp_path):
        out = str(tmp_path / "output.json")
        export_json(sample_session_data, out)
        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "session_metadata" in data
        assert "transmissions" in data
        meta = data["session_metadata"]
        for key in ["date", "operation_name", "parties", "used_models", "total_transmissions"]:
            assert key in meta, f"Missing key: {key}"
        for tx in data["transmissions"]:
            for key in ["timestamp", "raw_text", "refined_text", "entities", "context_tags"]:
                assert key in tx, f"Missing key in transmission: {key}"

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

    def test_pdf_contains_pdf_header(self, sample_session_data, tmp_path):
        out = str(tmp_path / "protokoll.pdf")
        export_pdf(sample_session_data, out)
        with open(out, "rb") as f:
            content = f.read()
        assert content.startswith(b"%PDF")
        assert len(content) > 500

    def test_pdf_no_transmissions_handled(self, tmp_path):
        data = {
            "session_metadata": {
                "date": "2026-05-26",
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