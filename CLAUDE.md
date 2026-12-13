# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.


## Allowed Commands
- pytest
- pip install
- git add / commit / push
- python
- source


## Project

**ARCTA** (Automated Radio Communication Transcription & Analysis) — lokale Streamlit-Anwendung zur automatisierten Transkription und Analyse von BOS-Sprechfunkverkehr (Feuerwehr, Rettung, Bundesheer) via lokaler Whisper-STT und Ollama-LLM.

## Commands

Alle Befehle aus dem `ARCTA/`-Verzeichnis mit aktiviertem Virtualenv ausführen.

**Setup & Starten:**
```bash
./run.sh                          # erstellt venv, installiert deps, startet Streamlit
# Manuell:
source venv/bin/activate
streamlit run src/main.py --server.port 8501
```

**CUDA-Torch für silero-vad (einmalig):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**Tests:**
```bash
source venv/bin/activate
pytest tests/                     # alle Tests
pytest tests/test_audio.py        # einzelne Datei
pytest tests/ -k "test_stt"       # nach Name filtern
pytest tests/ --cov=src           # mit Coverage
```

## Externe Dienst-Abhängigkeiten

Im **lokalen Modus** (Default) müssen vor der Verarbeitung laufen:

| Service | URL | Funktion |
|---------|-----|---------|
| Whisper REST | `http://127.0.0.1:8000/transcribe` | STT via CUDA (RTX 5070 Ti) |
| Ollama | `http://localhost:11434/api/generate` | LLM (`qwen3.5:9b`) via CUDA |

Optional **Online-Modus** je Service über OpenRouter (`stt_service.mode` /
`llm_service.mode` = `"online"` in `config/config.yaml`); benötigt `OPENROUTER_API_KEY`
in `.env`. Mischbetrieb (z. B. STT online + LLM lokal) ist erlaubt.

Konfigurierbar in `config/config.yaml` oder `.env` (Vorlage: `.env.example`).

**Sitzungs-Einstellungen (Sidebar-Panel „⚙️ Einstellungen", `views.render_settings_sidebar()`):**
Modus (local/online) und Online-Modell je Service lassen sich zur Laufzeit umschalten.
Die Modell-Auswahl stammt aus fix definierten Listen (`STT_MODEL_CHOICES` /
`LLM_MODEL_CHOICES` in `views.py`). Die Auswahl gilt **nur für die laufende Sitzung**:
sie liegt in `st.session_state` und wird in `main._apply_runtime_overrides()` bei jedem
Rerun (nach `load_dotenv`) als Prozess-Override gesetzt — `STT_MODE`/`LLM_MODE` (Modus)
und `STT_ONLINE_MODEL`/`LLM_ONLINE_MODEL` (Modell). Es wird **nichts** auf Platte
geschrieben; nach einem Neustart gelten wieder `config.yaml`/`.env`.

**Modell-/Modus-Precedence:** `_get_mode()` liest `STT_MODE`/`LLM_MODE` vor der Config;
`_get_online_model()` liest `STT_ONLINE_MODEL`/`LLM_ONLINE_MODEL` vor der Config. D. h.
gesetzte env-Werte (auch aus `.env`) gewinnen über `config.yaml`, und das Sidebar-Panel
übersteuert beides für die Sitzung.

## Architektur & Pipeline

```
Audio (.wav/.opus/.mp3)
  → preprocess_audio()       # pydub: Mono, 16 kHz, Peak-Norm −20 dBFS
  → segment_audio()          # Silero-VAD (ONNX/CUDA), Fallback: Energy-VAD
  → transcribe_segment()     # NUR STT: POST Whisper → Verbose JSON (pro Chunk, keine LLM-Calls)
  --- STT-Phase fertig; ab hier gesamthafte LLM-Verarbeitung ---
  → group_into_conversations()  # heuristische Vorgruppierung (Timing + ENDE im Rohtext) = Fallback
  → segment_conversations()     # LLM-Grenzprüfung: verifiziert/korrigiert die Verkehrsgrenzen
  → review_conversation()       # EIN LLM-Call pro Funkverkehr: Korrektur, Sender/Empfänger,
                                 # Klassifikation, Splitting/Merging, rückwirkende Konsistenz
  → suggest_operation_name()    # EIN LLM-Call je Session: KI-Vorschlag Einsatzbezeichnung
  → Export (JSON + PDF)
```

**Performance-Designentscheidung:** Früher lief pro VAD-Segment ein eigener LLM-`refine`-Call (+ volle Ontologie im Prompt) plus ein zweiter Review-Call je Verkehr → N+M Calls. Jetzt läuft die LLM-Verarbeitung **gesamthaft pro Funkverkehr**: 1 Grenzprüfungs-Call + M Veredelungs-Calls. Die Ontologie wird je Verkehr statt je Segment übertragen. `refine_transcription()` existiert weiterhin (Unit-Tests), wird im Haupt-Pfad aber nicht mehr aufgerufen.

**Backend-Module** (`src/backend/`):
- `audio_file.py` — Pydub-Pipeline (Mono, 16 kHz), Peak-Normalisierung, `AudioChunk`-Dataclass, Silero-VAD + Energy-Fallback, `segment_audio()` / `segment_file()`; `vad_silence_ms` 1500 / `vad_min_speech_ms` 300 (am Funk-Datensatz kalibriert: Sprechpausen innerhalb eines Funkspruchs ≤ 1,5 s, zwischen Funksprüchen ≥ 2,5 s; 800/1500 zerteilte Funksprüche und verwarf Sprache). LLM-Prompts (Grenzprüfung/Review) zeigen je Segment „Pause davor" (`llm_client._pause_before()`)
- `stt_client.py` — POST an Whisper; erwartet verbose Response (`segments` + `words`); wrapping falls nur `{"text":...}` zurückkommt; exponentieller Backoff (2s, 4s)
- `llm_client.py` — exakter BOS-System-Prompt; Payload mit `"format":"json"`, `temperature:0.0`; JSON-Validierungsschleife (max. 2 Korrekturversuche); `UNBEKANNT`-Fallback; `split_by_keywords()` (Regex-Segmentierung); `segment_conversations()` für die LLM-Grenzprüfung (Rohsegmente → verifizierte Funkverkehr-Partition; Fallback bei ungültigem JSON); `review_conversation()` für die gesamthafte Veredelung je Verkehr (darf teilen/zusammenführen, korrigiert rückwirkend); `_get_review_max_tokens()` (Token-Budget der Verkehrs-Calls, Default = `max_tokens`); bei ungültigem JSON 2. Versuch mit `REVIEW_RETRY_HINT` (`REVIEW_MAX_ATTEMPTS = 2`); `refine_transcription()` / `correct_transmission()` (per-Segment, nur noch Tests — Self-Healing nutzt `review_conversation(..., corrections=...)` mit `build_healing_corrections()`); `suggest_operation_name()` (KI-Vorschlag Einsatzbezeichnung → `session_metadata["operation_name"]` (vom Nutzer überschreibbar) und unverändert `session_metadata["operation_name_suggestion"]` (Anzeige + „↩️ Vorschlag übernehmen" in `components.render_metadata_form()`), leer bei Fehler; volles Token-Budget `_get_review_max_tokens()`, da Reasoning-Modelle bei 256 Tokens ohne Inhalt abbrechen). **Prompt-Caching:** `review_conversation()` trennt den statischen Prefix (`REVIEW_SYSTEM_PREFIX` = System+Ontologie+User-Kontext, über alle Verkehre einer Session identisch) vom variablen Teil (`REVIEW_TASK_TEMPLATE` = Zeitbereich+Verkehr) und übergibt ihn via `_http_post(..., cache_prefix=...)`. Online (OpenRouter) wird der Prefix als eigener Content-Part mit `cache_control` markiert; lokal (Ollama) nur vorangestellt. Der Prefix darf KEINE pro-Call wechselnden Werte enthalten, sonst greift der Cache nicht
- `conversation.py` — `group_into_conversations()` (heuristische Vorgruppierung per ENDE-Keyword / Zeit-Timeout) + `ends_conversation()` (prüft context_tags, refined_text **und raw_text**, da die Gruppierung vor der LLM-Veredelung läuft)
- `parties.py` — `split_parties()` (Mehrfach-Empfänger „A, B und C" → Einzelparteien; Trenner Komma/Semikolon/„und"/„sowie"/„&", UNBEKANNT entfällt), `unique_parties()`, `parties_from_transmissions()`. Sender/Empfänger in den Funksprüchen bleiben unverändert; nur die Parteien-Liste (Init, `reconcile_parties()`, `_add_party()`, PDF `sorted_parties()`) wird aufgeteilt
- `project_store.py` — Projekt-Persistenz auf Platte: `work/projects/<id>.json` (atomar), `load_project()`/`list_projects()`/`delete_project()`/`project_title()`; nur hex-IDs (`is_valid_id()`, ID kommt aus der URL). Tests leiten `PROJECTS_DIR` per autouse-Fixture (`projects_dir`) in `tmp_path` um
- `exporter.py` — `export_json()` (neues Schema mit `transmission_id`, `timestamp_relative`, etc.); `export_pdf()` (Helvetica, DIN A4, 15mm Rand; Einsatzdaten mit Einsatzdauer `operation_duration()` und alphabetisch untereinander gelisteten Parteien `sorted_parties()`; Funkspruch-Tabelle Zeit | Empfänger | Sender | Funkspruch via `transmission_table_rows()`, Kopfzeile wiederholt, Leerzeile zwischen Funkverkehren via `conversation_blocks()` (Wechsel der `session_id`)); `build_evaluation_export()` (ein JSON pro Audiodatei mit `text_raw` = roher STT-Output und `text` = LLM-korrigierter Text, für externe Evaluierung)

**Frontend** (`src/frontend/`):
- `views.py` — Phasen-Routing, Pipeline-Orchestrierung, Self-Healing gesamthaft je Funkverkehr (`_start_self_healing()` → `_run_self_healing()` ruft `review_conversation(..., corrections=build_healing_corrections(...), label="Self-Healing")`; aus der Parteien-Liste entfernte Sender/Empfänger = Fehlerkennungen via `removed_party_names()`; Zwischenstand nach jedem Verkehr in `healing_pending` + `autosave()`, Fortsetzen/Abbrechen in `_render_healing_notice()`; Restprüfung `leftover_names()`), Liste gespeicherter Projekte (Upload), `render_project_sidebar()`, „⬅️ Zurück zur Validierung" (Phase 3 → 2), `_end_project()` (ersetzt das frühere `_reset_session()`); `reconcile_parties()` gleicht danach `session_metadata["parties"]` und `field_parties_list` an die KI-Schreibweise der Sender/Empfänger an (difflib, Schwelle `PARTY_MATCH_THRESHOLD` = 0.75)
- `components.py` — `render_transmission_table()` (`st.dataframe`, scrollbarer Ausschnitt `TABLE_HEIGHT_PX`, Spaltenbreiten per Maus; Zeilenumbruch über `row_height` = `table_row_height()` — das Grid bricht nur bei `row_height` > 64 px um; ohne Spalten Quelldatei/Priorität/Tags — Daten bleiben im Record; Audiodatei-Zuordnung als Caption darunter via `source_file_ranges()`; Vergrößern-Griff des Grids per CSS gesperrt — Container-Key `tx_table`, Selektor `[data-testid='stDataFrameResizable'] div[style*='se-resize']`, bei Streamlit-Updates prüfen), `render_metadata_form()` (liefert `parties` als Liste), `render_parties_editor()` (➖/➕-Liste)
- `project_state.py` — Session ↔ Projekt: `PERSIST_KEYS` (pipeline_step, user_context, transmissions_data, session_metadata, field_date, field_operation_name, field_parties_list, healing_pending); `restore_from_url()` + `autosave()` laufen in `main.py` vor `_nav.run()`, `autosave()` zusätzlich danach (st.rerun() bricht vor dem Ende ab); `start_project()` am Ende von `_process_uploaded_files()`; `open_project()`/`close_project()`/`end_project()` nur als `on_click`-Callbacks verwenden (sie setzen Widget-Keys zurück). Projekt wird erst bei „Projekt beenden" gelöscht; `set_*`-Einstellungen bleiben dabei erhalten. Neuer persistenter Zustand → in `PERSIST_KEYS` aufnehmen
- `progress.py` — `PipelineProgress` (Schrittleiste + Ladebalken in `_process_uploaded_files()`; `_refine_conversations(..., progress)` meldet Grenzprüfung/Verkehre); Schritte & Gewichte in `STAGES`, reine Berechnung `overall_fraction()`/`stt_part()` (getestet in `tests/test_progress.py`)
- `trace_view.py` — `render_llm_trace_page()`: eigene, nur-lesende Seite für `work/llm_trace.log` (parst via `llm_client.read_llm_trace()`; `extract_usage()` holt Tokens/Kosten aus dem Response-Body)

**Version:** `src/version.py` (`APP_VERSION`) — von `main.py` (Sidebar) und `exporter.py` (PDF-Fußzeile „Erstellt am … mit ARCTA x.y.z") importiert.

**Einstiegspunkt:** `src/main.py` — Logging, State-Initialisierung, `st.navigation` mit den Seiten „Verarbeitung" (`render_phase()`, Default) und „LLM-Protokoll" (`/llm-protokoll`); Sidebar-Button „🏠 Startseite" (`nav_home`: `close_project` falls Projekt offen, dann `st.switch_page` auf „Verarbeitung"). Sidebar-Einstellungen und Fehler-Log werden nach `_nav.run()` gerendert und erscheinen auf beiden Seiten.

## Streamlit State Management (Kritisch)

Streamlit führt das Skript bei jeder Interaktion neu aus. **Alle Zustände müssen in `st.session_state`** liegen.

State-Keys (aktuelle Version):
- `pipeline_step`: `"UPLOAD"` | `"VALIDATION"` | `"EXPORTED"`
- `user_context`: Freitext-Kontext des Disponenten
- `transmissions_data`: Liste der verarbeiteten Transmission-Dicts (neues Schema; jeder Eintrag trägt eine `session_id` = Funkverkehr-Zuordnung)
- `session_metadata`: Globale Einsatz-Metadaten
- `uploaded_files`, `processing`
- `project_id`: aktives Projekt (hex, auch in der URL `?projekt=`), `_project_snapshot`: zuletzt gespeicherter Stand (Autosave-Vergleich) — beide nicht in `main.py` initialisiert, sondern von `project_state` gesetzt
- `healing_pending` (persistiert, nicht in `main.py` initialisiert): offener/unterbrochener Self-Healing-Lauf `{corrections, removed, parties, remaining: [session_id…], total, failed}`; `_healing_notice` (transient): Ergebnis-Meldung nach dem Rerun
- Widget-Keys `nav_home`, `validate_done`, `healing_resume`, `healing_discard`, `op_name_use_suggestion`
- Widget-Keys der LLM-Protokoll-Seite (nicht in `main.py` initialisiert): `trace_filter_steps`, `trace_only_errors`, `trace_refresh`, `trace_download`
- Formular-State Validierung (Ausnahme: nicht in `main.py`, sondern beim ersten Rendern aus `session_metadata` vorbelegt; in `_process_uploaded_files()` verworfen): `field_date`, `field_operation_name`, `field_parties_list` (editierbare Parteien-Liste), `field_party_new` (Eingabe neue Partei)

Neue Keys in `main.py` immer im Initialisierungsblock (`if "pipeline_step" not in st.session_state:`) ergänzen.

## LLM-Output-Schema

Das LLM gibt zurück (validated in `llm_client._validate_schema()`):
```json
{
  "clean_text": "...",
  "sender": "...",
  "receiver": "...",
  "message_type": "Meldung|Befehl|Frage|Antwort|Notruf",
  "priority": "NORMAL|SEHR_DRINGEND|FLASH|MAYDAY",
  "keywords": ["KOMMEN"],
  "confidence": {"stt": 0.8, "llm": 0.9}
}
```
`clean_text` wird in `views.py` auf `refined_text` im finalen Transmission-Record gemappt.

## Konfiguration

- `config/config.yaml` — `session_timeout_seconds`, `stt_service.*`, `llm_service.*`, `audio_processing.*`
- `config/ontology/` — auf drei Dateien aufgeteilt:
  - `regeln.yaml` — Funkregeln/Funktionswörter: `keywords` (`meaning`/`action`/`set_priority`), `message_types`, `priorities`, `patterns`, `phonetic_alphabet`, `spelling_rules`
  - `funkbegriffe.yaml` — überregionale FW-Terminologie: `vehicle_callsigns`, `functions`, `cross_org_callsigns`, `synonyms`, `naming_scheme`
  - `lokal.yaml` — Einsatzraum-spezifisch: `feuerwehren` (Ortsnamen), `organizations`, `bezirk`

`_load_ontology()` merged alle `*.yaml` aus `config/ontology/` zu einem nach Dateiname gruppierten Dict (`{"regeln":…, "funkbegriffe":…, "lokal":…}`); Fallback auf alte Einzeldatei `config/ontology.yaml`. `split_by_keywords()` nutzt `_get_keywords()` (sucht in `regeln`, dann flach). Alle Dateien werden zur Laufzeit geladen — kein Neustart nötig.

## Export-Datenmodell

`work/output.json` pro Transmission:
```json
{
  "transmission_id": "uuid4",
  "source_file": "...",
  "timestamp_relative": {"start": 12.4, "end": 16.2},
  "timestamp_formatted": "00:00:12 - 00:00:16",
  "raw_text": "...",
  "refined_text": "...",
  "entities": {"sender": "...", "receiver": "..."},
  "message_type": "...",
  "priority": "...",
  "context_tags": [...]
}
```

**Evaluierungs-Export** (Phase 3, ein Download pro Audiodatei, `<stem>_<YYYYMMDD>_<HHMMSS>.json`):
```json
{
  "audio": "Ausrückemeldung.wav",
  "text": "Florian Melk von Tank Leiben, kommen. ...",   // LLM-korrigiert, markierungsfrei
  "text_raw": "florian melk von tank leiben kommen ...",   // roher STT-Output
  "user_context": "Verkehrsunfall A1, FF Amstetten und Leiben",  // Browser-Eingabe
  "date": "2026-06-13",
  "created_at": "2026-06-13T11:00:23",
  "stt_model": "...",
  "llm_model": "...",
  "stt_runtime_seconds": 3.5,    // Laufzeit STT für diese Datei
  "llm_runtime_seconds": 12.0,   // Laufzeit LLM für diese Datei
  "stt_cost_usd": 0.0002,        // nur Online-Modus; lokal 0.0
  "llm_cost_usd": 0.0011         // nur Online-Modus; lokal 0.0; null falls n/a
}
```
Der LLM-Prompt erzeugt `clean_text`/`refined_text` ohne Korrektur-Markierungen; `exporter.strip_correction_markup()` bleibt nur als defensives Netz. Laufzeit/Kosten werden pro Datei in `session_metadata["file_stats"]` während der Verarbeitung gesammelt (`views._process_uploaded_files`); Kosten liefert nur OpenRouter (`usage.cost`).

## Git-Workflow

- Commit nach jedem Feature-Teilabschnitt, nachdem die zugehörigen `pytest`-Tests `PASSED` sind
- `git push` nur auf ausdrückliche Anweisung des Nutzers — committen ja, pushen nicht automatisch
- Bei Testfehler: max. 2 Korrekturversuche → danach `git checkout -- .` und alternativen Ansatz wählen
- **Doku-Pflicht vor jedem `git push` mit einer Änderung:** alle Doku-Dateien prüfen
  und aktualisieren, wo nötig:
  - `CHANGELOG.md` — Eintrag unter `[Unreleased]`, kategorisiert in
    Hinzugefügt/Geändert/Behoben — nicht nur in der Commit-Message. Bei einem
    Versions-Bump `[Unreleased]` zu einer datierten Version machen und `APP_VERSION`
    in `src/version.py` synchron ziehen (einzige Quelle; Sidebar und PDF-Fußzeile lesen
    daraus, `tests/test_exporter.py` prüft den Abgleich mit der obersten CHANGELOG-Version).
  - `README.md` — Features, Nutzung, Konfiguration, Projektstruktur
  - `docs/requirements.md` — Spezifikation, wenn sich Verhalten/Anforderungen ändern
  - `docs/architecture.md` — Module, Datenfluss, Schnittstellen
  - `CLAUDE.md` selbst — Module, State-Keys, Config, Schemas
  - `.env.example` und Kommentare in `config/config.yaml` bei neuen Optionen

  | Art der Änderung | Betroffene Doku |
  |---|---|
  | Neues Feature | README, CHANGELOG, architecture, ggf. requirements |
  | Verhaltensänderung / Bugfix | CHANGELOG, ggf. requirements, README |
  | Neue Config-Option | `config.yaml`-Kommentar, `.env.example`, CLAUDE.md, README, CHANGELOG |
  | Neuer State-Key | CLAUDE.md |
  | Schema-Änderung | CLAUDE.md, requirements, architecture, CHANGELOG |
  | Neues/umbenanntes Modul | architecture, CLAUDE.md, README (Projektstruktur) |

  - Doku-Updates gehören in denselben Commit wie die Code-Änderung oder direkt davor.
  - Reine Doku-Commits brauchen keinen eigenen CHANGELOG-Eintrag.
  - Widerspricht eine Doku-Datei der Code-Realität, gewinnt der Code: Doku anpassen
    und die Abweichung in der Commit-Message erwähnen.

## Bereinigung & Logging

- Runtime-Fehler → `work/errors.log` (letzte 20 Zeilen in der Sidebar sichtbar)
- Exports → `work/output.json`, `work/protokoll.pdf`
- Projekte → `work/projects/<id>.json` (gitignored), bleiben bis „Projekt beenden"
- LLM-Protokoll → `work/llm_trace.log` (jeder Request: Prompt, Parameter, Antwort; `llm_client._traced_post()`; Format-Parser `parse_llm_trace()`, Anzeige auf der Seite „LLM-Protokoll"); gelöscht via `reset_llm_trace()` bei Verarbeitungsstart und beim Beenden eines Projekts, nicht beim Export. Tests leiten `LLM_TRACE_PATH` per Fixture in `tmp_path` um
- Alle temporären Audio-Dateien in `work/` werden nach erfolgreichem Export automatisch gelöscht
