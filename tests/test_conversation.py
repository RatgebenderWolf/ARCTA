"""
ARCTA - Funkverkehr-Gruppierung & Gesamt-Review Tests
"""
import json

import requests_mock as req_mock_lib

from backend.conversation import group_into_conversations, ends_conversation
from backend.llm_client import review_conversation, segment_conversations, suggest_operation_name

LLM_URL = "http://localhost:11434/api/generate"


def _tx(start, end, refined, raw="hat text", sender="UNBEKANNT", receiver="UNBEKANNT", tags=None):
    return {
        "source_file": "a.wav",
        "timestamp_relative": {"start": start, "end": end},
        "raw_text": raw,
        "refined_text": refined,
        "entities": {"sender": sender, "receiver": receiver},
        "context_tags": tags or [],
    }


class TestEndsConversation:
    def test_ende_keyword_in_text(self):
        assert ends_conversation(_tx(0, 2, "Hier Florian Melk, Ende.")) is True

    def test_ende_in_tags(self):
        assert ends_conversation(_tx(0, 2, "irgendwas", tags=["ENDE"])) is True

    def test_kommen_does_not_end(self):
        assert ends_conversation(_tx(0, 2, "Florian Melk von Tank Leiben, kommen.")) is False

    def test_squelch_never_ends(self):
        assert ends_conversation(_tx(0, 2, "[Kein Text]", raw="")) is False

    def test_ende_in_raw_text_only(self):
        # Vor der LLM-Veredelung liegt nur raw_text vor — ENDE muss dort greifen.
        assert ends_conversation(
            _tx(0, 2, "kommen verstanden", raw="florian melk verstanden ende")
        ) is True


class TestGrouping:
    def test_splits_on_ende(self):
        txs = [
            _tx(0, 2, "Florian von Tank, kommen."),
            _tx(3, 5, "Hier Florian, verstanden, Ende."),
            _tx(7, 9, "Tank von Pumpe, kommen."),
        ]
        groups = group_into_conversations(txs, timeout_seconds=45.0)
        assert len(groups) == 2
        assert len(groups[0]) == 2 and len(groups[1]) == 1

    def test_splits_on_timeout(self):
        txs = [
            _tx(0, 2, "Florian von Tank, kommen."),
            _tx(100, 102, "Tank von Pumpe, kommen."),  # große Lücke
        ]
        groups = group_into_conversations(txs, timeout_seconds=45.0)
        assert len(groups) == 2

    def test_keeps_together_within_timeout(self):
        txs = [
            _tx(0, 2, "Florian von Tank, kommen."),
            _tx(5, 7, "Hier Florian, kommen."),
            _tx(9, 11, "Verstanden, kommen."),
        ]
        groups = group_into_conversations(txs, timeout_seconds=45.0)
        assert len(groups) == 1 and len(groups[0]) == 3

    def test_empty(self):
        assert group_into_conversations([], 45.0) == []


class TestReviewConversation:
    def test_success_returns_cleaned(self):
        review = {"transmissions": [
            {"clean_text": "Florian Melk von Tank Leiben, kommen.", "sender": "Tank Leiben",
             "receiver": "Florian Melk", "message_type": "Meldung", "priority": "NORMAL",
             "keywords": ["KOMMEN"], "start_time": 0.0, "end_time": 2.0},
            {"clean_text": "Hier Florian Melk, verstanden, Ende.", "sender": "Florian Melk",
             "receiver": "Tank Leiben", "message_type": "Antwort", "priority": "NORMAL",
             "keywords": ["ENDE"], "start_time": 3.0, "end_time": 5.0},
        ]}
        txs = [_tx(0, 2, "florian melk von tank leiding kommen"),
               _tx(3, 5, "hier florian melk verstanden ende")]
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": json.dumps(review)}, status_code=200)
            result = review_conversation(txs)
        assert result["transmissions"] is not None
        assert len(result["transmissions"]) == 2
        assert result["transmissions"][0]["sender"] == "Tank Leiben"

    def test_clamps_times_to_range(self):
        review = {"transmissions": [
            {"clean_text": "Test, kommen.", "sender": "A", "receiver": "B",
             "message_type": "Meldung", "priority": "NORMAL", "keywords": [],
             "start_time": -10.0, "end_time": 999.0},
        ]}
        txs = [_tx(2, 4, "test kommen"), _tx(4, 6, "noch was")]
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": json.dumps(review)}, status_code=200)
            result = review_conversation(txs)
        item = result["transmissions"][0]
        assert 2.0 <= item["start_time"] <= 6.0
        assert 2.0 <= item["end_time"] <= 6.0

    def test_invalid_schema_keeps_originals(self):
        txs = [_tx(0, 2, "florian von tank kommen")]
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": "kein gueltiges json"}, status_code=200)
            result = review_conversation(txs)
        assert result["transmissions"] is None

    def test_all_squelch_returns_none(self):
        txs = [_tx(0, 2, "[Kein Text]", raw="")]
        result = review_conversation(txs)
        assert result["transmissions"] is None


class TestSegmentConversations:
    def test_valid_partition_builds_groups(self):
        txs = [
            _tx(0, 2, "x", raw="florian von tank kommen"),
            _tx(3, 5, "x", raw="hier florian verstanden ende"),
            _tx(20, 22, "x", raw="tank von pumpe kommen"),
        ]
        split = {"conversations": [[1, 2], [3]]}
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": json.dumps(split)}, status_code=200)
            result = segment_conversations(txs)
        groups = result["groups"]
        assert groups is not None and len(groups) == 2
        assert [t["raw_text"] for t in groups[0]] == [
            "florian von tank kommen", "hier florian verstanden ende"]
        assert [t["raw_text"] for t in groups[1]] == ["tank von pumpe kommen"]

    def test_incomplete_partition_falls_back_to_none(self):
        txs = [_tx(0, 2, "x", raw="a kommen"), _tx(3, 5, "x", raw="b kommen"),
               _tx(6, 8, "x", raw="c kommen")]
        split = {"conversations": [[1, 2]]}  # Index 3 fehlt
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": json.dumps(split)}, status_code=200)
            result = segment_conversations(txs)
        assert result["groups"] is None

    def test_invalid_json_returns_none(self):
        txs = [_tx(0, 2, "x", raw="a kommen"), _tx(3, 5, "x", raw="b kommen")]
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": "kein json"}, status_code=200)
            result = segment_conversations(txs)
        assert result["groups"] is None

    def test_single_content_segment_no_llm_call(self):
        # Bei nur einem Funkspruch ist nichts zu trennen — kein LLM-Call nötig.
        txs = [_tx(0, 2, "x", raw="florian von tank kommen")]
        result = segment_conversations(txs)  # ohne Mock: darf kein HTTP machen
        assert result["groups"] is not None and len(result["groups"]) == 1
        assert len(result["groups"][0]) == 1


class TestHealingCorrections:
    def test_build_corrections_lists_removed_names(self):
        from backend.llm_client import build_healing_corrections
        text = build_healing_corrections(
            "LKW-Brand B3", ["Florian Melk", "Tank Leiben"], "2026-12-13",
            {"Florian Mank": "Florian Melk", "Mück": None})
        assert "LKW-Brand B3" in text and "2026-12-13" in text
        assert "Florian Melk; Tank Leiben" in text
        assert '"Florian Mank" → vermutlich "Florian Melk"' in text
        assert '  - "Mück"\n' in text

    def test_corrections_go_into_review_prompt(self):
        txs = [_tx(0, 2, "Florian Mank von Tank Leiben, kommen.", raw="florian mank von tank leiben kommen")]
        item = {"clean_text": "Florian Melk von Tank Leiben, kommen.", "sender": "Tank Leiben",
                "receiver": "Florian Melk", "message_type": "Meldung", "priority": "NORMAL",
                "keywords": [], "start_time": 0.0, "end_time": 2.0}
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": json.dumps({"transmissions": [item]})}, status_code=200)
            plain = review_conversation(txs, "ctx")
            plain_prompt = m.request_history[0].json()["prompt"]
            healed = review_conversation(txs, "ctx", corrections='- "Florian Mank" → vermutlich "Florian Melk"')
            heal_prompt = m.request_history[1].json()["prompt"]
        assert "VERBINDLICHE KORREKTUREN" not in plain_prompt
        assert "VERBINDLICHE KORREKTUREN" in heal_prompt and "Florian Mank" in heal_prompt
        assert healed["transmissions"][0]["receiver"] == "Florian Melk"
        assert plain["transmissions"]


class TestSuggestOperationName:
    def test_returns_normalized_name(self):
        txs = [_tx(0, 2, "Florian Melk von Tank Leiben, Brand Wohnhaus, kommen.")]
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": json.dumps(
                {"operation_name": "  Brandeinsatz   Wohnhaus Leiben "})}, status_code=200)
            result = suggest_operation_name(txs, "Einsatz Leiben")
            sent = m.request_history[0].json()["prompt"]
        assert result["operation_name"] == "Brandeinsatz Wohnhaus Leiben"
        assert "Brand Wohnhaus" in sent
        assert "Einsatz Leiben" in sent

    def test_invalid_json_returns_empty(self):
        txs = [_tx(0, 2, "Test, kommen.")]
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": "kein json"}, status_code=200)
            result = suggest_operation_name(txs)
        assert result["operation_name"] == ""

    def test_uses_full_token_budget(self, monkeypatch):
        # Reasoning-Modelle verbrauchten mit 256 Tokens das ganze Budget fürs „Denken".
        import backend.llm_client as lc
        seen = {}

        def fake_post(prompt, max_tokens=None, cache_prefix=None, label=""):
            seen["max_tokens"] = max_tokens
            return json.dumps({"operation_name": "LKW-Brand B3 Leiben"})
        monkeypatch.setattr(lc, "_http_post", fake_post)
        result = suggest_operation_name([_tx(0, 2, "Brand LKW, kommen.")])
        assert result["operation_name"] == "LKW-Brand B3 Leiben"
        assert seen["max_tokens"] == lc._get_review_max_tokens()
        assert seen["max_tokens"] > 256

    def test_only_squelch_skips_llm(self):
        txs = [_tx(0, 2, "[Kein Text]", raw="")]
        with req_mock_lib.Mocker() as m:
            result = suggest_operation_name(txs)
            assert m.call_count == 0
        assert result["operation_name"] == ""


class TestPauseHints:
    def test_render_conversation_shows_pause_before(self):
        from backend.llm_client import _render_conversation, _render_raw_segments
        txs = [_tx(10.0, 12.0, "a"), _tx(12.8, 14.0, "b"), _tx(17.5, 18.0, "c")]
        conv = _render_conversation(txs).splitlines()
        assert "Pause davor" not in conv[0]
        assert "(Pause davor 0.8s)" in conv[1]
        assert "(Pause davor 3.5s)" in conv[2]
        assert "(Pause davor 0.8s)" in _render_raw_segments(txs).splitlines()[1]


class TestReviewRetry:
    def test_invalid_json_is_retried_once(self):
        txs = [_tx(0, 2, "a", raw="florian melk von tank leiben kommen")]
        item = {"clean_text": "Florian Melk von Tank Leiben, kommen.", "sender": "Tank Leiben",
                "receiver": "Florian Melk", "message_type": "Meldung", "priority": "NORMAL",
                "keywords": [], "start_time": 0.0, "end_time": 2.0}
        broken = '{"transmissions": [{"clean_text": "x", "receiver": "A", // Kommentar\n}]}'
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, [{"json": {"response": broken}, "status_code": 200},
                             {"json": {"response": json.dumps({"transmissions": [item]})},
                              "status_code": 200}])
            result = review_conversation(txs)
            assert m.call_count == 2
            assert "kein gültiges JSON" in m.request_history[1].json()["prompt"]
        assert result["transmissions"][0]["receiver"] == "Florian Melk"

    def test_gives_up_after_two_attempts(self):
        txs = [_tx(0, 2, "a", raw="x kommen")]
        with req_mock_lib.Mocker() as m:
            m.post(LLM_URL, json={"response": "kein json"}, status_code=200)
            result = review_conversation(txs)
            assert m.call_count == 2
        assert result["transmissions"] is None
