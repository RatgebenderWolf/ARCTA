"""
ARCTA - LLM-Protokoll: Parser (llm_client.parse_llm_trace) und Seite (trace_view)
"""
import json

from streamlit.testing.v1 import AppTest

from backend import llm_client


def _write_sample():
    llm_client._write_trace(
        "Grenzprüfung (online)", "https://openrouter.ai/x",
        ["STATISCHER PREFIX", "VARIABLER TEIL"],
        {"model": "m1", "temperature": 0.0}, 200,
        {"usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0012}},
        '{"conversations": [[1, 2]]}', 1.5)
    llm_client._write_trace(
        "Funkverkehr | Review (local)", "http://localhost:11434/api/generate",
        ["PROMPT"], {"model": "qwen"}, "kein HTTP-Response — Timeout: boom",
        None, None, 3.25)


class TestParseLlmTrace:
    def test_roundtrip(self, llm_trace_path):
        _write_sample()
        entries = llm_client.read_llm_trace()
        assert len(entries) == 2
        ok, fail = entries
        assert ok["step"] == "Grenzprüfung" and ok["mode"] == "online"
        assert ok["url"] == "https://openrouter.ai/x"
        assert ok["duration"] == 1.5
        assert ok["ok"] is True and ok["status"] == "200"
        assert ok["prompts"] == ["STATISCHER PREFIX", "VARIABLER TEIL"]
        assert ok["params"] == {"model": "m1", "temperature": 0.0}
        assert json.loads(ok["output"]) == {"conversations": [[1, 2]]}
        assert json.loads(ok["body"])["usage"]["cost"] == 0.0012

        assert fail["step"] == "Funkverkehr | Review" and fail["mode"] == "local"
        assert fail["ok"] is False
        assert "Timeout" in fail["status"]
        assert fail["output"] is None and fail["body"] is None
        assert fail["prompts"] == ["PROMPT"]

    def test_missing_file(self, llm_trace_path):
        assert llm_client.read_llm_trace() == []

    def test_usage_extraction(self, llm_trace_path):
        from frontend.trace_view import extract_usage
        _write_sample()
        ok, fail = llm_client.read_llm_trace()
        assert extract_usage(ok) == {"prompt_tokens": 100, "completion_tokens": 20,
                                     "cached_tokens": None, "cost": 0.0012}
        assert extract_usage(fail) == {}


def _page_app():
    from frontend.trace_view import render_llm_trace_page
    render_llm_trace_page()


class TestTracePage:
    def test_empty(self, llm_trace_path):
        at = AppTest.from_function(_page_app)
        at.run()
        assert not at.exception
        assert any("Noch keine LLM-Calls" in i.value for i in at.info)

    def test_entries_and_metrics(self, llm_trace_path):
        _write_sample()
        at = AppTest.from_function(_page_app)
        at.run()
        assert not at.exception
        metrics = {m.label: m.value for m in at.metric}
        assert metrics["LLM-Calls"] == "2"
        assert metrics["Fehlgeschlagen"] == "1"
        assert metrics["Kosten"] == "$0.0012"
        assert len(at.expander) == 2

    def test_only_errors_filter(self, llm_trace_path):
        _write_sample()
        at = AppTest.from_function(_page_app)
        at.run()
        at.toggle(key="trace_only_errors").set_value(True).run()
        assert len(at.expander) == 1
