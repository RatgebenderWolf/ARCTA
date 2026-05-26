"""
ARCTA - Pipeline Tests
Validates STT client, LLM client, and end-to-end pipeline with mocked APIs.
"""
import json
import os
import tempfile

import numpy as np
import pytest
import requests
import requests_mock
from src.backend.stt_client import transcribe_audio, transcribe_segment
from src.backend.llm_client import (
    _build_prompt,
    _parse_llm_json,
    correct_transmission,
    refine_transcription,
)

STT_URL = "http://127.0.0.1:8000/transcribe"
LLM_URL = "http://localhost:11434/api/generate"


@pytest.fixture
def mock_audio():
    """1s of 440 Hz sine at 16 kHz."""
    sr = 16000
    t = np.linspace(0, 1, sr, endpoint=False)
    return (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)


class TestSttClient:
    def test_stt_returns_text(self, mock_audio):
        mock_response = {"text": "florian amstetten von tank leiben kommen"}
        with requests_mock.Mocker() as m:
            m.post(STT_URL, json=mock_response, status_code=200)
            result = transcribe_audio(mock_audio, 16000)
            assert result == mock_response["text"]

    def test_stt_retries_on_error(self, mock_audio):
        mock_response = {"text": "test transmission"}
        # Fail first request with 503, succeed on next
        with requests_mock.Mocker() as m:
            m.post(
                STT_URL,
                [
                    {"status_code": 503},
                    {"json": mock_response, "status_code": 200},
                ],
            )
            result = transcribe_audio(mock_audio, 16000)
            assert result == mock_response["text"]

    def test_stt_timeout_raises(self, mock_audio):
        with requests_mock.Mocker() as m:
            m.post(STT_URL, exc=requests.exceptions.Timeout)
            with pytest.raises(RuntimeError, match="STT failed after"):
                transcribe_audio(mock_audio, 16000)

    def test_transcribe_segment_returns_dict(self, mock_audio):
        mock_response = {"text": "test"}
        with requests_mock.Mocker() as m:
            m.post(STT_URL, json=mock_response, status_code=200)
            result = transcribe_segment(mock_audio, 16000)
            assert isinstance(result, dict)
            assert "raw_text" in result
            assert result["raw_text"] == "test"


class TestLlmClient:
    def test_parse_json_clean(self):
        text = '{"refined_text": "Test", "sender": "A", "receiver": "B", "keywords": [], "notes": ""}'
        result = _parse_llm_json(text)
        assert result["refined_text"] == "Test"
        assert result["sender"] == "A"

    def test_parse_json_with_markdown(self):
        text = '```json\n{"refined_text": "Test", "sender": "A", "receiver": "B", "keywords": [], "notes": ""}\n```'
        result = _parse_llm_json(text)
        assert result["refined_text"] == "Test"

    def test_parse_json_extracts_from_text(self):
        text = 'Hier ist das Ergebnis: {"refined_text": "Hallo", "sender": "X", "receiver": "Y", "keywords": ["KOMMEN"], "notes": "ok"} Danke.'
        result = _parse_llm_json(text)
        assert result["refined_text"] == "Hallo"
        assert "KOMMEN" in result["keywords"]

    def test_parse_json_invalid_returns_fallback(self):
        text = "Das LLM hat keinen JSON zurückgegeben, nur Text."
        result = _parse_llm_json(text)
        assert "refined_text" in result
        assert result["refined_text"] == text

    def test_build_prompt_contains_ontology(self):
        prompt = _build_prompt("test text", known_parties="Einsatzleitung")
        assert "Funksyntax-Ontologie" in prompt
        assert "Einsatzleitung" in prompt
        assert "test text" not in prompt  # raw_text is added separately

    def test_build_prompt_with_empty_context(self):
        prompt = _build_prompt("test")
        assert "nicht angegeben" in prompt or "keine" in prompt or "kein" in prompt

    def test_refine_transcription(self):
        mock_response = {
            "response": json.dumps({
                "refined_text": "Florian Amstetten VON Tank Leiben, kommen.",
                "sender": "Tank Leiben",
                "receiver": "Florian Amstetten",
                "keywords": ["KOMMEN"],
                "notes": "",
            })
        }
        with requests_mock.Mocker() as m:
            m.post(LLM_URL, json=mock_response, status_code=200)
            result = refine_transcription(
                "florian amstetten von tank leiben kommen",
                known_parties="Tank Leiben, Florian Amstetten",
            )
            assert result["sender"] == "Tank Leiben"
            assert result["receiver"] == "Florian Amstetten"
            assert "KOMMEN" in result["keywords"]

    def test_refine_transcription_retries(self):
        mock_response = {
            "response": json.dumps({
                "refined_text": "Test.",
                "sender": "A",
                "receiver": "B",
                "keywords": [],
                "notes": "",
            })
        }
        with requests_mock.Mocker() as m:
            m.post(
                LLM_URL,
                [
                    {"status_code": 500},
                    {"json": mock_response, "status_code": 200},
                ],
            )
            result = refine_transcription("test")
            assert result["refined_text"] == "Test."

    def test_correct_transmission(self):
        mock_response = {
            "response": json.dumps({
                "refined_text": "Florian Amstetten VON Feuerwehr Leiben, kommen.",
                "sender": "Feuerwehr Leiben",
                "receiver": "Florian Amstetten",
                "keywords": ["KOMMEN"],
                "notes": "Entität korrigiert: Leden -> Leiben",
            })
        }
        with requests_mock.Mocker() as m:
            m.post(LLM_URL, json=mock_response, status_code=200)
            result = correct_transmission(
                raw_text="florian amstetten von feuerwehr leden kommen",
                refined_text="Florian Amstetten VON Feuerwehr Leden, kommen.",
                corrections="Feuerwehr Leden -> Feuerwehr Leiben",
            )
            assert result["sender"] == "Feuerwehr Leiben"

    def test_llm_timeout_raises(self):
        with requests_mock.Mocker() as m:
            m.post(LLM_URL, exc=requests.exceptions.Timeout)
            with pytest.raises(RuntimeError, match="LLM failed after"):
                refine_transcription("test")


class TestPipelineIntegration:
    def test_stt_to_llm_flow(self, mock_audio):
        stt_mock = {"text": "florian amstetten von tank leiben kommen"}
        llm_mock = {
            "response": json.dumps({
                "refined_text": "Florian Amstetten VON Tank Leiben, kommen.",
                "sender": "Tank Leiben",
                "receiver": "Florian Amstetten",
                "keywords": ["KOMMEN"],
                "notes": "",
            })
        }
        with requests_mock.Mocker() as m:
            m.post(STT_URL, json=stt_mock, status_code=200)
            m.post(LLM_URL, json=llm_mock, status_code=200)

            raw = transcribe_audio(mock_audio, 16000)
            assert raw == "florian amstetten von tank leiben kommen"

            refined = refine_transcription(raw)
            assert refined["sender"] == "Tank Leiben"
            assert refined["receiver"] == "Florian Amstetten"
