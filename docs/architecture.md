# ARCTA - Architecture Documentation

## Übersicht
ARCTA (Automated Radio Communication Transcription & Analysis) ist ein lokales System
zur Transkription und Analyse von BOS-Sprechfunkverkehr. Standardmäßig laufen alle
KI-Komponenten lokal (Whisper REST + Ollama via CUDA); optional kann pro Service ein
Online-Modus über OpenRouter aktiviert werden.

## Systemkomponenten

### Backend (`src/backend/`)
- **audio_file.py:** Audio-Konvertierung (Mono, 16 kHz), Peak-Normalisierung (−20 dBFS),
  Silero-VAD-Segmentierung (ONNX/CUDA) mit Energy-VAD-Fallback (`vad_silence_ms` 1500,
  `vad_min_speech_ms` 300 — kalibriert am Funk-Datensatz, siehe CHANGELOG 0.3.4); die
  LLM-Prompts erhalten je Segment die „Pause davor" (`llm_client._pause_before()`), damit
  die KI VAD-Bruchstücke eines Funkspruchs zusammenführt
- **stt_client.py:** REST-Client für STT — lokal (Whisper) oder online (OpenRouter);
  normalisiert beide Antworten auf das Verbose-Schema (segments/words), exponentieller
  Backoff-Retry
- **llm_client.py:** REST-Client für LLM-Veredelung — lokal (Ollama) oder online
  (OpenRouter); gemeinsamer Prompt-Aufbau, JSON-Validierungs-/Korrektur-Loop,
  `UNBEKANNT`-Fallback, Regex-Segmentierung (`split_by_keywords()`),
  LLM-Grenzprüfung der Funkverkehre (`segment_conversations()`) und gesamthafte
  Veredelung je Verkehr (`review_conversation()`); `refine_transcription()` (per-Segment)
  bleibt für Unit-Tests erhalten, ist aber nicht mehr im Haupt-Pfad. Das Self-Healing
  nutzt ebenfalls `review_conversation(..., corrections=...)` mit dem Korrekturblock aus
  `build_healing_corrections()` (Teil des cachebaren Prefix).
  Jeder HTTP-Call läuft über `_traced_post()` und wird mit Prompt, Parametern und
  Antwort in `work/llm_trace.log` (`LLM_TRACE_PATH`) protokolliert; `_http_post(label=…)`
  benennt den Pipeline-Schritt. `reset_llm_trace()` löscht die Datei (aufgerufen von
  `views._process_uploaded_files()` und `views._end_project()`).
  `parse_llm_trace()` / `read_llm_trace()` zerlegen die Datei wieder in strukturierte
  Einträge (Zeit, Schritt, Modus, Dauer, Parameter, Prompt-Teile, Status, Output, Body)
  für die Protokoll-Seite.
  `suggest_operation_name()` schlägt aus dem veredelten Protokoll die
  Einsatzbezeichnung vor (`{"operation_name": "..."}`, leer bei Fehler)
- **conversation.py:** heuristische Vorgruppierung der Funksprüche in Funkverkehre
  (`group_into_conversations()` per ENDE-Keyword / Zeit-Timeout; dient als Fallback der
  LLM-Grenzprüfung). `ends_conversation()` prüft auch den Rohtext, da die Gruppierung
  vor der LLM-Veredelung läuft
- **parties.py:** Ableitung der beteiligten Parteien aus Sender/Empfänger;
  Mehrfach-Empfänger („A, B und C") werden für die Parteien-Liste in Einzelparteien
  zerlegt (`split_parties()`, `unique_parties()`, `parties_from_transmissions()`),
  im Funkspruch bleiben sie unverändert
- **project_store.py:** Projekt-Speicher `work/projects/<id>.json` (`save_project()`
  atomar, `load_project()`, `list_projects()`, `delete_project()`, `project_title()`);
  nur hex-IDs zulässig (`is_valid_id()`, IDs kommen aus der URL)
- **exporter.py:** JSON-Export (`output.json`), PDF-Protokoll (ReportLab; Einsatzdaten
  inkl. `operation_duration()` und `sorted_parties()`, Funkspruch-Tabelle über
  `transmission_table_rows()`: Zeit | Empfänger | Sender | Funkspruch; Leerzeile zwischen
  Funkverkehren via `conversation_blocks()`, Blockwechsel bei neuer `session_id`) und
  Evaluierungs-Export (ein JSON pro Audiodatei mit Roh- und korrigiertem Text)

### Frontend (Streamlit, `src/frontend/`)
- **version.py** (`src/`): `APP_VERSION`, gelesen von Sidebar und PDF-Fußzeile
- **main.py:** Zentrale Orchestrierung und State-Management (`st.session_state`);
  Seitennavigation via `st.navigation`: „Verarbeitung" (`render_phase()`) und
  „LLM-Protokoll" (`trace_view.render_llm_trace_page()`, URL `/llm-protokoll`)
- **project_state.py:** Projekt-Persistenz der Session: `restore_from_url()` (lädt
  `?projekt=<id>` nach Refresh, hält die URL synchron), `autosave()` (Snapshot-Vergleich,
  in `main.py` vor und nach `_nav.run()`), `start_project()` (nach der Verarbeitung),
  `open_project()`, `close_project()` (bleibt gespeichert), `end_project()` (löscht)
- **trace_view.py:** Nur-lesende Seite für `work/llm_trace.log` (Kennzahlen, Übersicht je
  Pipeline-Schritt, Einträge mit Tabs Output/Prompt/Parameter/Body, Filter, Download;
  Token/Kosten aus dem Response-Body via `extract_usage()`)
- **views.py:** UI-Phasen (Ingestion inkl. Liste gespeicherter Projekte, Validation inkl.
  Self-Healing, Export inkl. „Zurück zur Validierung"/„Projekt beenden");
  `render_project_sidebar()` (Projekt schließen/beenden);
  Self-Healing je Funkverkehr (`_start_self_healing()` → `_run_self_healing()`,
  Zwischenstand in `healing_pending`, fortsetzbar; `removed_party_names()`,
  `leftover_names()`); Sidebar-Button „🏠 Startseite" in `main.py`
  `reconcile_parties()` gleicht nach dem Self-Healing die Parteien-Liste an die
  Sender/Empfänger-Schreibweise der korrigierten Funksprüche an
- **components.py:** Wiederverwendbare UI-Widgets (Transmission-Tabelle: scrollbares
  `st.dataframe` mit Zeilenumbruch über `row_height` (`table_row_height()`), ziehbaren
  Spaltenbreiten, ohne Quelldatei-Spalte; Nr.-Bereiche je Audiodatei darunter
  (`source_file_ranges()`), Metadaten-Form
  mit Parteien-Liste `render_parties_editor()`: ➖ entfernen / ➕ hinzufügen; KI-Vorschlag
  der Einsatzbezeichnung aus `session_metadata["operation_name_suggestion"]` mit
  „↩️ Vorschlag übernehmen")
- **progress.py:** Fortschrittsanzeige der Verarbeitung (`PipelineProgress`: Schrittleiste
  + `st.progress`); Schritte/Gewichte in `STAGES`, reine Berechnung `overall_fraction()` /
  `stt_part()`

## Datenfluss
```
Audio (Datei) → Vorverarbeitung/VAD → STT (Whisper/OpenRouter) je Segment   [STT-Phase]
  --- danach gesamthafte LLM-Verarbeitung ---
  → heuristische Vorgruppierung (Timing + ENDE im Rohtext)
  → LLM-Grenzprüfung der Funkverkehre (segment_conversations)
  → LLM-Veredelung je Verkehr (review_conversation: Korrektur, Entitäten,
    Klassifikation, Splitting/Merging, rückwirkende Konsistenz)
  → KI-Vorschlag Einsatzbezeichnung (suggest_operation_name, 1 Call je Session)
  → Human-in-the-Loop (Streamlit) → Export (JSON/PDF + Evaluierungs-JSON)
```

**Performance:** STT läuft zuerst über alle Segmente, das LLM erst danach gebündelt
pro Funkverkehr (1 Grenzprüfungs-Call + M Veredelungs-Calls statt früher N+M Calls;
Ontologie je Verkehr statt je Segment). Zusätzlich nutzt `review_conversation()`
**Prompt-Caching**: Der über alle Verkehre einer Session identische Prefix
(System + Ontologie + User-Kontext) wird vom variablen Teil getrennt und online als
eigener Content-Part mit `cache_control` an OpenRouter gesendet — die Anbieter cachen
ihn (Anthropic/Gemini explizit, OpenAI/DeepSeek automatisch), wodurch die Folge-Calls
günstiger und schneller werden.

## Externe Dienste
| Modus | STT | LLM |
|-------|-----|-----|
| local (Default) | Whisper REST `http://127.0.0.1:8000/transcribe` | Ollama `http://localhost:11434/api/generate` |
| online (optional) | OpenRouter `…/audio/transcriptions` | OpenRouter `…/chat/completions` |

Der aktive Modus wird je Service in `config/config.yaml` (`stt_service.mode` /
`llm_service.mode`) gesetzt. Online-Modus benötigt `OPENROUTER_API_KEY` in `.env`.

**Sitzungs-Override:** Das Sidebar-Panel „⚙️ Einstellungen"
(`views.render_settings_sidebar()`) erlaubt das Umschalten von Modus und Online-Modell
je Service zur Laufzeit. Die Auswahl liegt in `st.session_state` und wird in
`main._apply_runtime_overrides()` bei jedem Rerun als Prozess-Override gesetzt
(`STT_MODE`/`LLM_MODE`, `STT_ONLINE_MODEL`/`LLM_ONLINE_MODEL`). Sie gilt nur für die
laufende Sitzung und wird nicht persistiert. Precedence der Resolver
(`_get_mode()`/`_get_online_model()`): env (Sidebar/`.env`) → `config.yaml`.

## Konfiguration & Ontologie
- `config/config.yaml` — Modelle, Endpoints, Modus, Timeouts, Audio-Parameter
- `config/ontology/` — Single Source of Truth, aufgeteilt in drei Dateien:
  - `regeln.yaml` — Funkregeln/Funktionswörter (`keywords`, `patterns`, `message_types`,
    `priorities`, `phonetic_alphabet`, `spelling_rules`)
  - `funkbegriffe.yaml` — überregionale FW-Terminologie (`vehicle_callsigns`, `functions`,
    `cross_org_callsigns`, `synonyms`)
  - `lokal.yaml` — einsatzraumspezifisch (`feuerwehren`, `organizations`, `bezirk`)

`llm_client._load_ontology()` merged alle `*.yaml` aus `config/ontology/` zu einem nach
Dateiname gruppierten Dict; Fallback auf die alte Einzeldatei `config/ontology.yaml`.
Die gelabelten Sektionen werden in den LLM-Prompt injiziert.
