"""
ARCTA - Projekt-Persistenz: project_store (Unit) und End-to-End über die ganze App
(AppTest auf src/main.py): Refresh-Wiederherstellung, Zurück von Phase 3 nach 2,
Schließen/Fortsetzen/Beenden sowie Parteien-Abgleich nach dem Self-Healing.
"""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from backend import project_store

MAIN = str(Path(__file__).resolve().parent.parent / "src" / "main.py")


# ---------------------------------------------------------------------------
# Unit: project_store
# ---------------------------------------------------------------------------

class TestProjectStore:
    def test_save_load_list_delete(self, projects_dir):
        state = {"pipeline_step": "VALIDATION",
                 "session_metadata": {"operation_name": "Brand Melk", "date": "2026-12-12"},
                 "transmissions_data": [{"source_file": "a.wav"}]}
        project_store.save_project("abc123ef", state)
        assert (projects_dir / "abc123ef.json").exists()
        data = project_store.load_project("abc123ef")
        assert data["state"] == state and data["created_at"]
        [p] = project_store.list_projects()
        assert p["title"] == "Brand Melk" and p["transmissions"] == 1
        project_store.delete_project("abc123ef")
        assert project_store.load_project("abc123ef") is None
        assert project_store.list_projects() == []

    def test_created_at_kept_on_update(self, projects_dir):
        project_store.save_project("abc123ef", {"a": 1})
        created = project_store.load_project("abc123ef")["created_at"]
        project_store.save_project("abc123ef", {"a": 2})
        data = project_store.load_project("abc123ef")
        assert data["created_at"] == created and data["state"] == {"a": 2}

    @pytest.mark.parametrize("bad", ["../etc/passwd", "ABC", "", "a/b", None, "x" * 3])
    def test_invalid_ids_rejected(self, bad):
        assert not project_store.is_valid_id(bad)
        assert project_store.load_project(bad) is None if isinstance(bad, str) else True

    def test_title_fallback_to_files(self):
        state = {"transmissions_data": [{"source_file": "b.wav"}, {"source_file": "a.wav"}]}
        assert project_store.project_title(state) == "a.wav (+1)"


# ---------------------------------------------------------------------------
# End-to-End über src/main.py
# ---------------------------------------------------------------------------

class _FakeUpload:
    name = "Funk.wav"

    def getbuffer(self):
        return b"RIFF"


@pytest.fixture
def mocked_backends(monkeypatch):
    """Ersetzt Audio/STT/LLM durch deterministische Stubs (keine Dienste nötig)."""
    import backend.audio_file as af
    import backend.llm_client as lc
    import backend.stt_client as sc

    texts = ["einsatzleitung von loze nord meldung tank hallstatt bereit kommen",
             "hier einsatzleitung verstanden ende"]
    monkeypatch.setattr(af, "preprocess_audio", lambda path: np.zeros(16000 * 20))
    monkeypatch.setattr(af, "segment_audio", lambda audio, sr=16000, **kw: [
        af.AudioChunk(np.zeros(16000), 16000, 1.0, 5.0),
        af.AudioChunk(np.zeros(16000), 16000, 8.0, 10.0)])
    calls = iter(texts)
    monkeypatch.setattr(sc, "transcribe_segment",
                        lambda audio, sr, offset_seconds=0.0: {"raw_text": next(calls)})
    monkeypatch.setattr(lc, "reset_llm_trace", lambda: None)
    monkeypatch.setattr(lc, "segment_conversations",
                        lambda content, ctx: {"groups": [content]})

    healing_calls = []

    def review(group, ctx, corrections="", label="Funkverkehr-Review"):
        # Self-Healing: die KI setzt die Korrektur um, schreibt „Lotze" aber als „Lotse".
        fix = ((lambda s: s.replace("Loze", "Lotse").replace("Lotze", "Lotse"))  # noqa: E731
               if corrections else (lambda s: s))
        if corrections:
            healing_calls.append(corrections)
        return {"transmissions": [
            {"clean_text": fix("Einsatzleitung von Loze Nord. Meldung: Tank Hallstatt bereit, kommen."),
             "sender": fix("Loze Nord"), "receiver": "Einsatzleitung", "message_type": "Meldung",
             "priority": "NORMAL", "keywords": ["KOMMEN"],
             "start_time": group[0]["timestamp_relative"]["start"],
             "end_time": group[0]["timestamp_relative"]["end"]},
            {"clean_text": "Hier Einsatzleitung, verstanden. Ende.",
             "sender": "Einsatzleitung", "receiver": fix("Loze Nord"), "message_type": "Antwort",
             "priority": "NORMAL", "keywords": ["ENDE"],
             "start_time": group[-1]["timestamp_relative"]["start"],
             "end_time": group[-1]["timestamp_relative"]["end"]},
        ]}
    monkeypatch.setattr(lc, "review_conversation", review)
    monkeypatch.setattr(lc, "suggest_operation_name",
                        lambda txs, ctx: {"operation_name": "Bereitstellung Hallstatt"})
    return healing_calls


def _app(project_id=None):
    at = AppTest.from_file(MAIN, default_timeout=30)
    if project_id:
        at.query_params["projekt"] = project_id
    return at


def _process(at):
    """Phase 1 → 2: Upload simulieren und Verarbeitung starten."""
    at.run()
    at.session_state["uploaded_files"] = [_FakeUpload()]
    at.run()
    [start] = [b for b in at.button if b.label == "Verarbeitung starten"]
    start.click().run()
    assert not at.exception, at.exception
    return at


def _pid(at):
    return at.session_state["project_id"]


def _sidebar_texts(at):
    return " ".join(m.value for m in at.sidebar.markdown)


class TestProjectEndToEnd:
    def test_processing_creates_project_and_refresh_restores(self, mocked_backends, projects_dir):
        at = _process(_app())
        assert at.session_state["pipeline_step"] == "VALIDATION"
        pid = _pid(at)
        assert (projects_dir / f"{pid}.json").exists()
        assert at.query_params["projekt"] == [pid] or at.query_params["projekt"] == pid
        assert "Bereitstellung Hallstatt" in _sidebar_texts(at)

        # Browser-Refresh = neue Session, nur die URL bleibt
        at2 = _app(pid)
        at2.run()
        assert not at2.exception
        assert at2.session_state["pipeline_step"] == "VALIDATION"
        assert len(at2.session_state["transmissions_data"]) == 2
        assert at2.text_input(key="field_operation_name").value == "Bereitstellung Hallstatt"
        # keine UI-Warnung außer dem Bestätigungstext im „Projekt beenden"-Popover
        assert [w.value for w in at2.warning if "endgültig gelöscht" not in w.value] == []

    def test_party_fix_selfhealing_and_back_from_export(self, mocked_backends, projects_dir):
        at = _process(_app())
        pid = _pid(at)
        assert at.session_state["field_parties_list"] == ["Einsatzleitung", "Loze Nord"]

        # Benutzer: „Loze Nord" entfernen, „Lotze Nord" hinzufügen
        at.button(key="party_rm_1_Loze Nord").click().run()
        at.text_input(key="field_party_new").input("Lotze Nord")
        [add] = [b for b in at.button if b.label == "➕"]
        add.click().run()
        assert at.session_state["field_parties_list"] == ["Einsatzleitung", "Lotze Nord"]

        # Unsynchronisierte Eingabe überlebt einen Refresh
        at = _app(pid)
        at.run()
        assert at.session_state["field_parties_list"] == ["Einsatzleitung", "Lotze Nord"]

        [sync] = [b for b in at.button if b.label == "Protokoll neu synchronisieren"]
        sync.click().run()
        assert not at.exception, at.exception
        assert at.session_state["session_metadata"]["parties"] == ["Einsatzleitung", "Lotse Nord"]
        assert at.session_state["field_parties_list"] == ["Einsatzleitung", "Lotse Nord"]
        senders = {tx["entities"]["sender"] for tx in at.session_state["transmissions_data"]}
        assert senders == {"Lotse Nord", "Einsatzleitung"}
        # Der Verkehr wurde gesamthaft mit den Korrekturen an die KI geschickt —
        # inkl. des entfernten (falschen) Namens und der vermuteten richtigen Partei.
        [corr] = mocked_backends
        assert '"Loze Nord" → vermutlich "Lotze Nord"' in corr
        assert "Lotze Nord" in corr and "FALSCH" in corr
        assert not any("Loze" in tx["refined_text"] for tx in at.session_state["transmissions_data"])
        assert any("Self-Healing abgeschlossen: 1/1" in s.value for s in at.success)
        assert "healing_pending" not in at.session_state

        at.run()  # AppTest behält nach st.rerun veraltete Elemente — frischer Lauf
        at.button(key="validate_done").click().run()
        assert at.session_state["pipeline_step"] == "EXPORTED"
        assert at.session_state["session_metadata"]["parties"] == ["Einsatzleitung", "Lotse Nord"]

        # PDF-Protokoll: Parteien und Funksprüche einheitlich „Lotse"
        from backend.exporter import export_pdf
        pdf = projects_dir.parent / "p.pdf"
        export_pdf({"session_metadata": at.session_state["session_metadata"],
                    "transmissions": at.session_state["transmissions_data"]}, str(pdf))
        assert pdf.stat().st_size > 0

        # Refresh in Phase 3 → bleibt in Phase 3
        at = _app(pid)
        at.run()
        assert at.session_state["pipeline_step"] == "EXPORTED"

        # Phase 3 → zurück zu Phase 2, nachträglich ändern, erneut abschließen
        at.button(key="back_to_validation").click().run()
        assert at.session_state["pipeline_step"] == "VALIDATION"
        assert at.text_input(key="field_operation_name").value == "Bereitstellung Hallstatt"
        at.text_input(key="field_operation_name").input("Bereitstellung Tank Hallstatt").run()
        # KI-Vorschlag bleibt sichtbar und lässt sich wiederherstellen
        assert at.session_state["session_metadata"]["operation_name_suggestion"] == \
            "Bereitstellung Hallstatt"
        at.button(key="op_name_use_suggestion").click().run()
        assert at.text_input(key="field_operation_name").value == "Bereitstellung Hallstatt"
        at.text_input(key="field_operation_name").input("Bereitstellung Tank Hallstatt").run()
        [done] = [b for b in at.button if b.label == "Protokoll validieren & abschließen"]
        done.click().run()
        assert at.session_state["pipeline_step"] == "EXPORTED"
        assert at.session_state["session_metadata"]["operation_name"] == "Bereitstellung Tank Hallstatt"
        saved = project_store.load_project(pid)["state"]
        assert saved["pipeline_step"] == "EXPORTED"
        assert saved["session_metadata"]["operation_name"] == "Bereitstellung Tank Hallstatt"

    def test_close_resume_and_end(self, mocked_backends, projects_dir):
        at = _process(_app())
        pid = _pid(at)

        at.button(key="proj_close").click().run()
        assert not at.exception, at.exception
        assert at.session_state["pipeline_step"] == "UPLOAD"
        assert "projekt" not in at.query_params
        assert (projects_dir / f"{pid}.json").exists()

        at.button(key=f"proj_open_{pid}").click().run()
        assert at.session_state["pipeline_step"] == "VALIDATION"
        assert _pid(at) == pid

        at.button(key="proj_end_sidebar").click().run()
        assert not at.exception, at.exception
        assert at.session_state["pipeline_step"] == "UPLOAD"
        assert not (projects_dir / f"{pid}.json").exists()
        assert "projekt" not in at.query_params

        # Refresh mit veralteter URL → kein Absturz, leere Session
        at2 = _app(pid)
        at2.run()
        assert not at2.exception
        assert at2.session_state["pipeline_step"] == "UPLOAD"

    def test_settings_survive_project_close(self, mocked_backends):
        at = _process(_app())
        at.session_state["set_llm_mode"] = "local"
        at.run()
        at.button(key="proj_close").click().run()
        assert at.session_state["set_llm_mode"] == "local"


class TestMultiReceiverEndToEnd:
    def test_multi_receiver_not_a_party_entry(self, mocked_backends, monkeypatch):
        import backend.llm_client as lc

        def review(group, ctx, **kw):
            ts = group[0]["timestamp_relative"]
            return {"transmissions": [
                {"clean_text": "Lastrohr, Pumpe Rohr und Tankrohr von Einsatzleitung, kommen.",
                 "sender": "Einsatzleitung", "receiver": "Lastrohr, Pumpe Rohr und Tankrohr",
                 "message_type": "Meldung", "priority": "NORMAL", "keywords": [],
                 "start_time": ts["start"], "end_time": ts["end"]},
                {"clean_text": "Hier Pumpe Rohr, kommen.", "sender": "Pumpe Rohr",
                 "receiver": "Einsatzleitung", "message_type": "Antwort", "priority": "NORMAL",
                 "keywords": [], "start_time": ts["end"] + 1, "end_time": ts["end"] + 2},
            ]}
        monkeypatch.setattr(lc, "review_conversation", review)

        at = _process(_app())
        assert at.session_state["session_metadata"]["parties"] == \
            ["Einsatzleitung", "Lastrohr", "Pumpe Rohr", "Tankrohr"]
        assert at.session_state["field_parties_list"] == \
            ["Einsatzleitung", "Lastrohr", "Pumpe Rohr", "Tankrohr"]
        receivers = [tx["entities"]["receiver"] for tx in at.session_state["transmissions_data"]]
        assert "Lastrohr, Pumpe Rohr und Tankrohr" in receivers
        # Tabelle in der UI zeigt den Mehrfach-Empfänger vollständig
        df = at.dataframe[0].value
        assert "Lastrohr, Pumpe Rohr und Tankrohr" in list(df["Empfänger"])


class TestSelfHealingResumeAndHome:
    def test_interrupted_healing_can_be_resumed(self, mocked_backends, projects_dir):
        at = _process(_app())
        pid = _pid(at)
        sid = at.session_state["transmissions_data"][0]["session_id"]
        # Simuliert einen unterbrochenen Lauf (z. B. Klick während der KI-Prüfung) + Refresh
        at.session_state["healing_pending"] = {
            "corrections": "- Gültige beteiligte Parteien: Einsatzleitung; Lotse Nord",
            "removed": ["Loze Nord"], "parties": ["Einsatzleitung", "Lotse Nord"],
            "remaining": [sid], "total": 1, "failed": 0}
        at.run()
        at = _app(pid)
        at.run()
        assert any("unterbrochen (0/1" in w.value for w in at.warning)
        at.button(key="healing_resume").click().run()
        assert not at.exception, at.exception
        assert "healing_pending" not in at.session_state
        assert {tx["entities"]["sender"] for tx in at.session_state["transmissions_data"]} == \
            {"Lotse Nord", "Einsatzleitung"}

    def test_home_button_closes_project(self, mocked_backends, projects_dir):
        at = _process(_app())
        pid = _pid(at)
        at.button(key="nav_home").click().run()
        assert not at.exception, at.exception
        assert at.session_state["pipeline_step"] == "UPLOAD"
        assert "projekt" not in at.query_params
        assert (projects_dir / f"{pid}.json").exists()  # bleibt gespeichert
