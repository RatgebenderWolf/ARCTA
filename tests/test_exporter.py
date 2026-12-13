"""
ARCTA - Exporter Tests
Validates JSON schema (new format) and PDF generation (Helvetica, Funkspruch-Tabelle).
"""
import json
import re
import os
from datetime import datetime

import pytest
from backend.exporter import (
    _format_timestamp,
    build_evaluation_data,
    build_evaluation_export,
    evaluation_filename,
    export_json,
    export_pdf,
    strip_correction_markup,
)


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


class TestStripCorrectionMarkup:
    def test_single_correction(self):
        assert strip_correction_markup("Feuerwehr [Leiden→Leiben] Pöchlarn") == "Feuerwehr Leiben Pöchlarn"

    def test_multiple_corrections(self):
        out = strip_correction_markup("[florian→Florian] von [tank→Tank]")
        assert out == "Florian von Tank"

    def test_no_markup_unchanged(self):
        assert strip_correction_markup("Florian Amstetten von Tank Leiben") == "Florian Amstetten von Tank Leiben"

    def test_empty_and_none(self):
        assert strip_correction_markup("") == ""
        assert strip_correction_markup(None) == ""


class TestEvaluationExport:
    def test_text_is_full_corrected_text(self, sample_session_data):
        data = build_evaluation_data(
            sample_session_data["session_metadata"],
            sample_session_data["transmissions"],
            "einsatz_audio_part1.wav",
        )
        assert data["text"] == (
            "Florian Amstetten von Tank Leiben, kommen. "
            "Einsatzleitung von Tank Leiben, ENDE."
        )

    def test_metadata_fields(self, sample_session_data):
        data = build_evaluation_data(
            sample_session_data["session_metadata"],
            sample_session_data["transmissions"],
            "einsatz_audio_part1.wav",
        )
        assert data["audio"] == "einsatz_audio_part1.wav"
        assert data["date"] == "2026-05-27"
        assert data["stt_model"] == "Whisper-Local-REST-Verbose"
        assert data["llm_model"] == "qwen3.5:9b"
        assert "created_at" in data

    def test_correction_markup_stripped(self):
        meta = {"date": "2026-06-06", "used_models": {"stt_model": "s", "llm_model": "l"}}
        txs = [{
            "source_file": "a.wav",
            "raw_text": "feuer werd leiden",
            "refined_text": "[Feuer werd→Feuerwehr] [Leiden→Leiben], kommen.",
        }]
        data = build_evaluation_data(meta, txs, "a.wav")
        assert data["text"] == "Feuerwehr Leiben, kommen."

    def test_includes_context_runtime_and_cost(self):
        meta = {
            "date": "2026-06-06",
            "used_models": {},
            "user_context": "Verkehrsunfall A1, FF Amstetten und Leiben",
            "file_stats": {
                "a.wav": {
                    "stt_runtime_seconds": 3.5,
                    "llm_runtime_seconds": 12.0,
                    "stt_cost_usd": 0.0002,
                    "llm_cost_usd": 0.0011,
                }
            },
        }
        txs = [{"source_file": "a.wav", "raw_text": "hier tank", "refined_text": "Hier Tank, kommen."}]
        data = build_evaluation_data(meta, txs, "a.wav")
        assert data["user_context"] == "Verkehrsunfall A1, FF Amstetten und Leiben"
        assert data["stt_runtime_seconds"] == 3.5
        assert data["llm_runtime_seconds"] == 12.0
        assert data["stt_cost_usd"] == 0.0002
        assert data["llm_cost_usd"] == 0.0011

    def test_missing_stats_default_to_none(self):
        # Ohne file_stats/user_context bleiben die Felder vorhanden (null/leer).
        meta = {"date": "2026-06-06", "used_models": {}}
        txs = [{"source_file": "a.wav", "raw_text": "hier tank", "refined_text": "Hier Tank."}]
        data = build_evaluation_data(meta, txs, "a.wav")
        assert data["user_context"] == ""
        assert data["stt_runtime_seconds"] is None
        assert data["llm_cost_usd"] is None

    def test_text_raw_is_pure_stt_output(self):
        meta = {"date": "2026-06-06", "used_models": {}}
        txs = [
            {
                "source_file": "a.wav",
                "raw_text": "feuer leiden",
                "refined_text": "[Feuer leiden→Feuerwehr Leiben]",
            },
            {
                "source_file": "a.wav",
                "raw_text": "hier tank kommen",
                "refined_text": "Hier Tank, kommen.",
            },
        ]
        data = build_evaluation_data(meta, txs, "a.wav")
        assert data["text_raw"] == "feuer leiden hier tank kommen"
        assert data["text"] == "Feuerwehr Leiben Hier Tank, kommen."

    def test_skips_squelch_placeholder(self):
        meta = {"date": "2026-06-06", "used_models": {}}
        txs = [
            {"source_file": "a.wav", "raw_text": "", "refined_text": "[Kein Text erkannt]"},
            {"source_file": "a.wav", "raw_text": "hier tank", "refined_text": "Hier Tank, kommen."},
        ]
        data = build_evaluation_data(meta, txs, "a.wav")
        assert data["text"] == "Hier Tank, kommen."

    def test_filters_by_source_file(self, sample_session_data):
        data = build_evaluation_data(
            sample_session_data["session_metadata"],
            sample_session_data["transmissions"],
            "andere_datei.wav",
        )
        assert data["text"] == ""

    def test_filename_format(self):
        ts = datetime(2026, 6, 6, 14, 23, 1)
        assert evaluation_filename("Funkbeispiel_03.wav", ts) == "Funkbeispiel_03_20260606_142301.json"

    def test_build_export_shares_timestamp(self, sample_session_data):
        ts = datetime(2026, 6, 6, 9, 5, 0)
        filename, data = build_evaluation_export(
            sample_session_data["session_metadata"],
            sample_session_data["transmissions"],
            "einsatz_audio_part1.wav",
            created_at=ts,
        )
        assert filename == "einsatz_audio_part1_20260606_090500.json"
        assert data["created_at"] == "2026-06-06T09:05:00"

    def test_export_is_valid_json(self, sample_session_data):
        _, data = build_evaluation_export(
            sample_session_data["session_metadata"],
            sample_session_data["transmissions"],
            "einsatz_audio_part1.wav",
        )
        # Muss serialisierbar sein (für st.download_button)
        assert json.loads(json.dumps(data, ensure_ascii=False)) == data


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


def _pdf_text(path) -> str:
    import shutil
    import subprocess
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext nicht installiert")
    return subprocess.run(["pdftotext", "-layout", str(path), "-"],
                          capture_output=True, text=True, check=True).stdout


def _tx(start, end, sender, receiver, text, raw="x", priority="NORMAL"):
    return {"timestamp_relative": {"start": start, "end": end}, "raw_text": raw,
            "refined_text": text, "entities": {"sender": sender, "receiver": receiver},
            "priority": priority}


class TestPdfLayout:
    def test_operation_duration(self):
        from backend.exporter import operation_duration
        txs = [_tx(12.4, 16.2, "A", "B", "t"), _tx(3725.0, 3730.9, "B", "A", "t")]
        assert operation_duration(txs) == "01:01:58"  # 3730.9 - 12.4

    def test_operation_duration_ignores_squelch(self):
        from backend.exporter import operation_duration
        txs = [_tx(0.0, 1.0, "U", "U", "[Kein Text]", raw=""), _tx(10.0, 25.0, "A", "B", "t")]
        assert operation_duration(txs) == "00:00:15"

    def test_operation_duration_empty(self):
        from backend.exporter import operation_duration
        assert operation_duration([]) == "00:00:00"

    def test_sorted_parties(self):
        from backend.exporter import sorted_parties
        assert sorted_parties(["Tank Leiben", "einsatzleitung", "Öblarn", "Lotse Nord", ""]) == \
            ["einsatzleitung", "Lotse Nord", "Öblarn", "Tank Leiben"]

    def test_conversation_blocks(self):
        from backend.exporter import conversation_blocks
        a1, a2 = _tx(0, 1, "A", "B", "a1"), _tx(2, 3, "B", "A", "a2")
        b1 = _tx(10, 11, "C", "D", "b1")
        for tx, sid in ((a1, "s1"), (a2, "s1"), (b1, "s2")):
            tx["session_id"] = sid
        blocks = conversation_blocks([b1, a2, a1])
        assert [[t["refined_text"] for t in b] for b in blocks] == [["a1", "a2"], ["b1"]]

    def test_conversation_blocks_without_session_id(self):
        from backend.exporter import conversation_blocks
        assert len(conversation_blocks([_tx(0, 1, "A", "B", "x"), _tx(2, 3, "B", "A", "y")])) == 1
        assert conversation_blocks([]) == []

    def test_pdf_separates_conversations(self, tmp_path, monkeypatch):
        import backend.exporter as ex
        tables = []
        orig = ex.Table

        def spy(rows, *a, **kw):
            tables.append(rows)
            return orig(rows, *a, **kw)
        monkeypatch.setattr(ex, "Table", spy)
        txs = [_tx(0, 1, "A", "B", "a1"), _tx(2, 3, "B", "A", "a2"), _tx(10, 11, "C", "D", "b1")]
        for tx, sid in zip(txs, ("s1", "s1", "s2")):
            tx["session_id"] = sid
        ex.export_pdf({"session_metadata": {}, "transmissions": txs}, str(tmp_path / "p.pdf"))
        rows = tables[-1]  # Funkspruch-Tabelle
        assert len(rows) == 1 + 3 + 1  # Kopf + 3 Funksprüche + 1 Leerzeile
        assert rows[3] == ["", "", "", ""]

    def test_table_rows_order_and_columns(self):
        from backend.exporter import transmission_table_rows
        rows = transmission_table_rows([
            _tx(14.0, 16.0, "Einsatzleitung", "Lotse Nord", "Verstanden. Ende."),
            _tx(1.5, 9.0, "Lotse Nord", "Einsatzleitung", "Meldung, kommen.", priority="FLASH"),
        ])
        assert rows == [
            ("00:00:01", "Einsatzleitung", "Lotse Nord", "Meldung, kommen.", "FLASH"),
            ("00:00:14", "Lotse Nord", "Einsatzleitung", "Verstanden. Ende.", "NORMAL"),
        ]

    def test_pdf_content(self, tmp_path):
        data = {
            "session_metadata": {
                "date": "2026-12-12", "operation_name": "Bereitstellung & Übung",
                "parties": ["Tank Leiben", "Einsatzleitung", "Lotse Nord"],
                "used_models": {"stt_model": "s", "llm_model": "l"}, "total_transmissions": 2,
            },
            "transmissions": [
                _tx(1.0, 9.0, "Lotse Nord", "Einsatzleitung", "Einsatzleitung von Lotse Nord, kommen."),
                _tx(3600.0, 3605.0, "Einsatzleitung", "Lotse Nord", "Hier Einsatzleitung, <ok> Ende."),
            ],
        }
        out = tmp_path / "p.pdf"
        export_pdf(data, str(out))
        text = _pdf_text(out)
        assert "Einsatzdauer" in text and "01:00:04" in text
        assert "Bereitstellung & Übung" in text
        # Parteien untereinander, alphabetisch
        lines = [l.strip() for l in text.splitlines()]
        idx = [i for i, l in enumerate(lines) if l.endswith(("Einsatzleitung", "Lotse Nord", "Tank Leiben"))
               and "von" not in l and "Hier" not in l][:3]
        assert [lines[i].split()[-1] for i in idx] == ["Einsatzleitung", "Nord", "Leiben"]
        assert idx == sorted(idx) and len(set(idx)) == 3
        # Tabellenkopf in der gewünschten Reihenfolge
        header = next(l for l in lines if l.startswith("Zeit"))
        assert header.split() == ["Zeit", "Empfänger", "Sender", "Funkspruch"]
        assert "00:00:01" in text and "01:00:00" in text
        assert "<ok>" in text


class TestPdfFooter:
    def test_footer_contains_app_version(self, tmp_path):
        from version import APP_VERSION
        data = {"session_metadata": {"date": "2026-12-12", "parties": []}, "transmissions": []}
        out = tmp_path / "f.pdf"
        export_pdf(data, str(out))
        text = _pdf_text(out)
        assert f"mit ARCTA {APP_VERSION}" in text
        footer = next(l for l in text.splitlines() if "Erstellt am" in l)
        assert re.search(r"Erstellt am \d{2}\.\d{2}\.\d{4} \d{2}:\d{2} mit ARCTA \d+\.\d+\.\d+", footer)

    def test_version_matches_changelog(self):
        from pathlib import Path
        from version import APP_VERSION
        changelog = (Path(__file__).resolve().parent.parent / "CHANGELOG.md").read_text(encoding="utf-8")
        top = re.search(r"^## \[(\d+\.\d+\.\d+)\]", changelog, re.MULTILINE).group(1)
        assert APP_VERSION == top
