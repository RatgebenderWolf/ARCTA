"""
ARCTA - Pipeline Tests
Validates STT client (verbose format), LLM client (new schema, correction loop) and
end-to-end pipeline with mocked APIs.
"""
import json

import numpy as np
import pytest
import requests
import requests_mock as req_mock_lib
from backend.stt_client import transcribe_audio, transcribe_segment
from backend.llm_client import (
    _build_prompt,
    _get_keywords,
    _load_ontology,
    _parse_llm_json,
    correct_transmission,
    refine_transcription,
    split_by_keywords,
)

STT_URL = "http://127.0.0.1:8000/transcribe"
LLM_URL = "http://localhost:11434/api/generate"

_VALID_LLM_RESPONSE = {
    "clean_text": "Florian Amstetten von Tank Leiben, kommen.",
    "sender": "Tank Leiben",
    "receiver": "Florian Amstetten",
    "message_type": "Meldung",
    "priority": "NORMAL",
    "start_time": 12.4,
    "end_time": 16.2,
    "confidence": {"stt": 0.81, "llm": 0.95},
    "keywords": ["KOMMEN"],
}

_VERBOSE_STT_RESPONSE = {
    "text": "florian amstetten von tank leiben kommen",
    "segments": [
        {
            "id": 0,
            "start": 0.0,
            "end": 2.5,
            "text": "florian amstetten von tank leiben kommen",
            "words": [
                {"word": "florian", "start": 0.0, "end": 0.4},
                {"word": "amstetten", "start": 0.4, "end": 0.9},
                {"word": "von", "start": 0.9, "end": 1.1},
                {"word": "tank", "start": 1.1, "end": 1.4},
                {"word": "leiben", "start": 1.4, "end": 1.8},
                {"word": "kommen", "start": 1.8, "end": 2.5},
            ],
        }
    ],
}


@pytest.fixture
def mock_audio():
    sr = 16000
    t = np.linspace(0, 1, sr, endpoint=False)
    return (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)


class TestSttClient:
    def test_stt_returns_verbose_dict(self, mock_audio):
        with req_mock_lib.Mocker() as m:
            m.post(STT_URL, json=_VERBOSE_STT_RESPONSE, status_code=200)
            result = transcribe_audio(mock_audio, 16000)
            assert isinstance(result, dict)
            assert result["text"] == "florian amstetten von tank leiben kommen"
            assert "segments" in result
            assert len(result["segments"]) == 1

    def test_stt_wraps_plain_response_in_segment(self, mock_audio):
        plain_response = {"text": "test transmission"}
        with req_mock_lib.Mocker() as m:
            m.post(STT_URL, json=plain_response, status_code=200)
            result = transcribe_audio(mock_audio, 16000)
            assert "segments" in result
            assert result["segments"][0]["text"] == "test transmission"

    def test_stt_retries_on_error(self, mock_audio):
        with req_mock_lib.Mocker() as m:
            m.post(STT_URL, [
                {"status_code": 503},
                {"json": _VERBOSE_STT_RESPONSE, "status_code": 200},
            ])
            result = transcribe_audio(mock_audio, 16000)
            assert result["text"] == "florian amstetten von tank leiben kommen"

    def test_stt_timeout_raises(self, mock_audio):
        with req_mock_lib.Mocker() as m:
            m.post(STT_URL, exc=requests.exceptions.Timeout)
            with pytest.raises(RuntimeError, match="STT failed after"):
                transcribe_audio(mock_audio, 16000)

    def test_transcribe_segment_returns_dict(self, mock_audio):
        with req_mock_lib.Mocker() as m:
            m.post(STT_URL, json=_VERBOSE_STT_RESPONSE, status_code=200)
            result = transcribe_segment(mock_audio, 16000)
            assert isinstance(result, dict)
            assert "raw_text" in result
            assert result["raw_text"] == "florian amstetten von tank leiben kommen"
            assert "segments" in result

    def test_transcribe_segment_applies_offset(self, mock_audio):
        with req_mock_lib.Mocker() as m:
            m.post(STT_URL, json=_VERBOSE_STT_RESPONSE, status_code=200)
            result = transcribe_segment(mock_audio, 16000, offset_seconds=10.0)
            seg = result["segments"][0]
            assert seg["start"] == pytest.approx(10.0, abs=0.01)
            assert seg["end"] == pytest.approx(12.5, abs=0.01)


class TestLlmClient:
    def test_parse_json_clean(self):
        text = json.dumps(_VALID_LLM_RESPONSE)
        result = _parse_llm_json(text)
        assert result["clean_text"] == _VALID_LLM_RESPONSE["clean_text"]
        assert result["sender"] == "Tank Leiben"

    def test_parse_json_with_markdown(self):
        text = f'```json\n{json.dumps(_VALID_LLM_RESPONSE)}\n```'
        result = _parse_llm_json(text)
        assert result["clean_text"] == _VALID_LLM_RESPONSE["clean_text"]

    def test_parse_json_extracts_from_text(self):
        inner = json.dumps(_VALID_LLM_RESPONSE)
        text = f"Hier ist das Ergebnis: {inner} Danke."
        result = _parse_llm_json(text)
        assert result["clean_text"] == _VALID_LLM_RESPONSE["clean_text"]

    def test_parse_json_invalid_returns_none(self):
        result = _parse_llm_json("Das LLM hat keinen JSON zurückgegeben.")
        assert result is None

    def test_build_prompt_contains_ontology(self):
        prompt = _build_prompt("test text")
        assert "ONTOLOGIE" in prompt
        assert "BOS-Sprechfunk" in prompt

    def test_build_prompt_with_user_context(self):
        prompt = _build_prompt("test", user_context="Einsatzleitung")
        assert "Einsatzleitung" in prompt

    def test_refine_transcription_success(self):
        mock_response = {"response": json.dumps(_VALID_LLM_RESPONSE)}
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json=mock_response, status_code=200)
            result = refine_transcription("florian amstetten von tank leiben kommen")
            assert result["sender"] == "Tank Leiben"
            assert result["receiver"] == "Florian Amstetten"
            assert "KOMMEN" in result["keywords"]

    def test_refine_transcription_fallback_on_invalid_json(self):
        bad_response = {"response": "das ist kein JSON"}
        with req_mock_lib.Mocker() as m:
            # All requests return bad JSON (initial + 2 correction attempts)
            m.post(LLM_URL, json=bad_response, status_code=200)
            result = refine_transcription("test raw text")
            assert result["sender"] == "UNBEKANNT"
            assert result["receiver"] == "UNBEKANNT"
            assert result["clean_text"] == "test raw text"

    def test_refine_transcription_retries_on_http_error(self):
        mock_response = {"response": json.dumps(_VALID_LLM_RESPONSE)}
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, [
                {"status_code": 500},
                {"json": mock_response, "status_code": 200},
            ])
            result = refine_transcription("test")
            assert result["clean_text"] == _VALID_LLM_RESPONSE["clean_text"]

    def test_correct_transmission(self):
        correction_response = {
            "response": json.dumps({
                "clean_text": "Florian Amstetten von Feuerwehr Leiben, kommen.",
                "sender": "Feuerwehr Leiben",
                "receiver": "Florian Amstetten",
                "message_type": "Meldung",
                "priority": "NORMAL",
                "start_time": 0.0,
                "end_time": 2.5,
                "confidence": {"stt": 0.8, "llm": 0.9},
                "keywords": ["KOMMEN"],
            })
        }
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json=correction_response, status_code=200)
            result = correct_transmission(
                raw_text="florian amstetten von feuerwehr leden kommen",
                refined_text="Florian Amstetten von Feuerwehr Leden, kommen.",
                corrections="Feuerwehr Leden -> Feuerwehr Leiben",
            )
            assert result["sender"] == "Feuerwehr Leiben"

    def test_llm_timeout_raises(self):
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, exc=requests.exceptions.Timeout)
            with pytest.raises(RuntimeError, match="LLM failed after"):
                refine_transcription("test")

    def test_llm_trace_records_prompt_and_response(self, llm_trace_path):
        mock_response = {"response": json.dumps(_VALID_LLM_RESPONSE)}
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json=mock_response, status_code=200)
            refine_transcription("florian amstetten von tank leiben kommen")
        trace = llm_trace_path.read_text(encoding="utf-8")
        assert "Einzel-Veredelung (local)" in trace
        assert "AKTUELLER ROHTEXT ZUR VERARBEITUNG:\nflorian amstetten von tank leiben kommen" in trace
        assert "RESPONSE: Status 200" in trace
        assert _VALID_LLM_RESPONSE["clean_text"] in trace

    def test_llm_trace_records_failed_attempts(self, llm_trace_path):
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, exc=requests.exceptions.Timeout)
            with pytest.raises(RuntimeError):
                refine_transcription("test")
        trace = llm_trace_path.read_text(encoding="utf-8")
        assert trace.count("kein HTTP-Response — Timeout") == 3

    def test_reset_llm_trace_removes_file(self, llm_trace_path):
        from backend.llm_client import reset_llm_trace
        llm_trace_path.write_text("alt", encoding="utf-8")
        reset_llm_trace()
        assert not llm_trace_path.exists()
        reset_llm_trace()  # fehlende Datei ist kein Fehler

    def test_split_by_keywords_on_kommen(self):
        text = "Florian Amstetten von Tank Leiben kommen Tank Leiben von Einsatzleitung"
        parts = split_by_keywords(text)
        assert len(parts) >= 1

    def test_split_by_keywords_single_segment(self):
        text = "keine schlüsselwörter hier"
        parts = split_by_keywords(text)
        assert parts == [text]


class TestOntologyLoader:
    def test_loads_grouped_sections(self):
        ont = _load_ontology()
        # Verzeichnis-Variante: nach Dateiname (Stem) gruppiert.
        assert {"regeln", "funkbegriffe", "lokal"} <= set(ont.keys())

    def test_get_keywords_from_grouped(self):
        ont = _load_ontology()
        kws = _get_keywords(ont)
        assert "KOMMEN" in kws and "ENDE" in kws

    def test_get_keywords_legacy_flat(self):
        # Rückwärtskompatibilität mit dem alten flachen Format.
        flat = {"keywords": {"KOMMEN": {}, "ENDE": {}}}
        assert set(_get_keywords(flat).keys()) == {"KOMMEN", "ENDE"}

    def test_prompt_contains_all_sections(self):
        prompt = _build_prompt("florian melk von tank leiding kommen")
        assert "regeln" in prompt and "funkbegriffe" in prompt and "lokal" in prompt
        assert "Leiben" in prompt  # lokaler Ortsname aus lokal.yaml


class TestPipelineIntegration:
    def test_stt_to_llm_flow(self, mock_audio):
        llm_mock = {"response": json.dumps(_VALID_LLM_RESPONSE)}
        with req_mock_lib.Mocker() as m:
            m.post(STT_URL, json=_VERBOSE_STT_RESPONSE, status_code=200)
            m.post(LLM_URL, json=llm_mock, status_code=200)

            stt_result = transcribe_audio(mock_audio, 16000)
            assert stt_result["text"] == "florian amstetten von tank leiben kommen"

            refined = refine_transcription(stt_result["text"])
            assert refined["sender"] == "Tank Leiben"
            assert refined["receiver"] == "Florian Amstetten"
