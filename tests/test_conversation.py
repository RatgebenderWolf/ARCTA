"""
ARCTA - Funkverkehr-Gruppierung & Gesamt-Review Tests
"""
import json

import requests_mock as req_mock_lib

from backend.conversation import group_into_conversations, ends_conversation
from backend.llm_client import review_conversation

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
