
<p align="center">
  <img src="assets/logo.png" width="500"/>
</p>


**Automated Radio Communication Transcription & Analysis** — eine lokale
Streamlit-Anwendung zur automatisierten Transkription, Strukturierung und Analyse
von BOS-Sprechfunkverkehr (Feuerwehr, Rettung, Bundesheer) im österreichischen Raum.

ARCTA verarbeitet asynchrone Audio-Batches, rekonstruiert den Gesprächsverlauf mittels
einer dreistufigen Hybrid-Segmentierung und überführt dialektbehaftete Rohdaten in ein
normiertes, hochdeutsches Einsatzprotokoll (JSON + PDF).

> ⚠️ **Hinweis: KI-generierter Code**
>
> Dieses Projekt wurde mit KI (Claude Code von Anthropic) entwickelt. Der Quellcode
> wurde keinem manuellen Code-Review unterzogen, sondern ausschließlich durch
> automatisierte Tests (pytest) und praktische Erprobung geprüft. Nutzung auf eigene
> Verantwortung.

> **Datenschutz:** Standardmäßig läuft die gesamte Verarbeitung **lokal** auf der
> eigenen Hardware (Whisper + Ollama via CUDA) — es verlassen keine Daten die Maschine.
> Optional kann pro Dienst ein Online-Modus über OpenRouter aktiviert werden; dieser ist
> ausschließlich für Übungs-, Test- oder synthetische Daten gedacht.

> ⚠️ **Haftungsausschluss / keine Rechtsverbindlichkeit**
>
> ARCTA erzeugt Transkripte und Einsatzprotokolle **automatisiert mittels
> KI-Spracherkennung und Sprachmodellen**. Diese Ausgaben können **Fehler, Auslassungen
> oder Falschzuordnungen** enthalten (z. B. falsche Sender/Empfänger, verfälschte
> Meldungstexte, falsche Priorität) und sind **nicht rechtsverbindlich**. Sie dürfen
> **nicht** als alleinige Grundlage für einsatztaktische, medizinische, rechtliche oder
> behördliche Entscheidungen dienen. Jede Ausgabe ist vor einer Verwendung **durch
> fachkundige Personen manuell zu prüfen und freizugeben**. Die Software wird „wie
> besehen" (AS IS) ohne jegliche Gewährleistung bereitgestellt; die Nutzung erfolgt auf
> **eigenes Risiko und eigene Verantwortung**. Eine Haftung für Schäden aus der Nutzung
> ist — soweit gesetzlich zulässig — ausgeschlossen.
>
> **Datenschutz/DSGVO:** Verarbeitete Funkaufnahmen können personenbezogene und
> einsatztaktische Daten enthalten. Für die Rechtmäßigkeit der Verarbeitung (Rechtsgrund,
> Einwilligung, Löschfristen) ist allein der Betreiber verantwortlich.

---

## Features

- 🎙️ **Audio-Ingestion** für `.wav`, `.opus`, `.mp3` (Batch-Upload)
- 🔊 **Vorverarbeitung:** Mono, 16 kHz, Peak-Normalisierung (−20 dBFS), Silero-VAD
  (ONNX/CUDA) mit Energy-VAD-Fallback — am Funk-Datensatz kalibriert (neuer Funkspruch
  erst ab 1,5 s Pause, damit Sprechpausen einen Funkspruch nicht zerteilen)
- 📝 **Speech-to-Text** via lokaler Whisper-REST-Instanz oder OpenRouter (online)
- 🧩 **Funkverkehr-Abgrenzung:** heuristische Vorgruppierung (Timing + ENDE im Rohtext)
  und anschließende **LLM-Grenzprüfung** (verifiziert die Trennung der Gespräche)
- 🔁 **Gesamthafte Veredelung je Funkverkehr:** ein einziger LLM-Call pro Gespräch
  (Dialektkorrektur, Sender/Empfänger, Klassifikation, Splitting/Merging, rückwirkende
  Konsistenz) — STT läuft zuerst über alle Segmente, das LLM erst am Ende gebündelt
- 🤖 **LLM-Veredelung** via Ollama (lokal) oder OpenRouter: Dialektkorrektur,
  Sender/Empfänger-Erkennung, Klassifikation (Nachrichtentyp & Priorität)
- ⚙️ **Sitzungs-Einstellungen:** Sidebar-Panel zum Umschalten von Modus (local/online)
  und Online-Modell je Service (STT/LLM) aus fixer Auswahlliste — gilt nur für die
  laufende Sitzung, wird nicht gespeichert
- 👤 **Human-in-the-Loop:** editierbare Timeline mit Self-Healing-Reprocessing (die KI
  prüft alle Funkverkehre erneut mit den Korrekturen; aus der Parteien-Liste entfernte
  Namen gelten als Fehlerkennung; mit Fortschrittsanzeige, unterbrochen → fortsetzbar);
  Einsatzbezeichnung mit KI-Vorschlag vorbelegt (überschreibbar, „↩️ Vorschlag übernehmen"
  stellt ihn wieder her), beteiligte Parteien als Liste (➕/➖)
- 📋 **Funkspruch-Tabelle:** scrollbarer Ausschnitt, lange Funksprüche umgebrochen,
  Spaltenbreiten per Maus änderbar; darunter die Zuordnung Nr. → Audiodatei
- 🏠 **Startseite-Button** in der Sidebar (zurück zum Upload, Projekt bleibt gespeichert)
- 📶 **Fortschrittsanzeige:** Schrittleiste und Ladebalken über die gesamte Verarbeitung
  (Transkription → Funkverkehr-Grenzen → Veredelung → Einsatzbezeichnung) mit Laufzeit
- 💾 **Gespeicherte Projekte:** Bearbeitungsstand wird automatisch gespeichert und übersteht
  Browser-Refresh und App-Neustart; Projekte fortsetzen, schließen oder beenden;
  aus dem Export zurück zur Validierung
- 📄 **Export:** strukturiertes `output.json` + druckfähiges PDF-Protokoll (ReportLab) mit
  Einsatzdaten inkl. Einsatzdauer und Funkspruch-Tabelle (Zeit, Empfänger, Sender, Funkspruch;
  Funkverkehre durch eine Leerzeile getrennt)
- 🔍 **LLM-Protokoll:** temporäres `work/llm_trace.log` mit allen an das LLM gesendeten
  Prompts und den vollständigen Antworten (zur Nachvollziehbarkeit der Pipeline) —
  übersichtlich einsehbar auf der eigenen Seite **🧾 LLM-Protokoll** (Sidebar-Navigation)
- 📊 **Evaluierungs-Export:** pro Audiodatei ein JSON mit rohem STT-Text (`text_raw`)
  und LLM-korrigiertem Text (`text`) für den Qualitätsvergleich gegen Ground-Truth

---

## Pipeline

```
Audio (.wav/.opus/.mp3)
  → preprocess_audio()        # Mono, 16 kHz, Peak-Norm −20 dBFS (pydub/ffmpeg)
  → segment_audio()           # Silero-VAD (ONNX/CUDA), Fallback Energy-VAD
  → transcribe_segment()      # NUR STT (Whisper REST / OpenRouter) → Verbose-JSON, pro Segment
  --- STT-Phase fertig; gesamthafte LLM-Verarbeitung ---
  → group_into_conversations()# heuristische Vorgruppierung (Timing + ENDE im Rohtext) = Fallback
  → segment_conversations()   # LLM-Grenzprüfung: verifiziert die Funkverkehr-Trennung
  → review_conversation()     # EIN LLM-Call je Verkehr: Korrektur, Entitäten, Klassifikation,
                              # Splitting/Merging, rückwirkende Konsistenz
  → Human-in-the-Loop         # Validierung & Self-Healing in der Streamlit-UI
  → Export                    # output.json + protokoll.pdf (+ Evaluierungs-JSON)
```

> **Performance:** Die LLM-Veredelung läuft nicht mehr pro Audiosegment, sondern
> gesamthaft pro Funkverkehr. Statt N+M LLM-Calls (Segmente + Reviews) fallen nur
> noch 1 Grenzprüfungs-Call + M Veredelungs-Calls an; die Ontologie wird je Verkehr
> statt je Segment übertragen.

---

## Voraussetzungen

- **OS:** Linux Mint 21.x / 22.x (Ubuntu-Basis)
- **Python:** 3.10+
- **GPU:** NVIDIA mit CUDA (für den lokalen Modus zwingend; Referenz: RTX 5070 Ti)
- **RAM:** 32 GB empfohlen
- **ffmpeg** systemweit installiert (für pydub)

### Externe Dienste

| Modus | STT | LLM |
|-------|-----|-----|
| **local** (Default) | Whisper REST `http://127.0.0.1:8000/transcribe` | Ollama `http://localhost:11434/api/generate` (`qwen3.5:9b`) |
| **online** (optional) | OpenRouter `…/audio/transcriptions` | OpenRouter `…/chat/completions` |

Im lokalen Modus müssen Whisper-REST und Ollama vor der Verarbeitung laufen.
Mischbetrieb (z. B. STT online + LLM lokal) ist erlaubt.

---

## Installation & Start

```bash
git clone git@github.com:RatgebenderWolf/ARCTA.git
cd ARCTA

# .env aus Vorlage anlegen und anpassen
cp .env.example .env

# Start (legt venv an, installiert Abhängigkeiten, startet Streamlit auf Port 8501)
./run.sh
```

Manueller Start:

```bash
source venv/bin/activate
streamlit run src/main.py --server.port 8501 --server.maxUploadSize 1024
```

**CUDA-Torch für Silero-VAD** (einmalig, falls nicht vorhanden):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Für den Online-Modus zusätzlich `OPENROUTER_API_KEY` in `.env` setzen und in
`config/config.yaml` `stt_service.mode` bzw. `llm_service.mode` auf `"online"` stellen.

---

## Konfiguration

- **`config/config.yaml`** — Modellnamen, Timeouts, REST-Endpoints, Modus (local/online),
  Audio-Parameter (u. a. `vad_silence_ms` 1500 = Pause, ab der ein neuer Funkspruch
  beginnt; `vad_min_speech_ms` 300 = kürzere Sprachinseln werden verworfen),
  `session_timeout_seconds`
- **`config/ontology/`** — Single Source of Truth, aufgeteilt in `regeln.yaml`
  (Funkregeln, Schlüsselwörter, Buchstabieralphabet), `funkbegriffe.yaml`
  (Fahrzeug-/Funktions-Rufzeichen, Dialekt-Synonyme) und `lokal.yaml`
  (Ortsnamen, Feuerwehren, Organisationen des Einsatzraums)
- **`.env`** — Endpoints, Modell-Overrides, `OPENROUTER_API_KEY`, Pfade

Beide YAML-Dateien werden zur Laufzeit geladen — kein Neustart nötig bei Änderungen.

**Sitzungs-Einstellungen:** Über das Sidebar-Panel „⚙️ Einstellungen" lassen sich Modus
(local/online) und Online-Modell je Service zur Laufzeit aus einer fixen Liste wählen.
Diese Auswahl übersteuert `config.yaml`/`.env` **nur für die laufende Sitzung** und wird
nicht persistiert; nach einem Neustart gelten wieder die Datei-Defaults. Precedence:
Sidebar-Auswahl → `.env` → `config.yaml`.

---

## Nutzung

1. **Upload:** Audiodateien hochladen und optionalen Einsatzkontext eingeben.
2. **Verarbeitung:** Pipeline starten (Konvertierung → STT → Segmentierung → LLM).
3. **Validierung:** Timeline prüfen (Tabelle „Erkannte Funksprüche": scrollen,
   Spaltenbreite am Spaltenrand ziehen, Zelle anklicken zeigt den vollen Text),
   `refined_text`/Sender/Empfänger korrigieren;
   in „Metadaten bearbeiten“ den KI-Vorschlag der Einsatzbezeichnung prüfen und die
   beteiligten Parteien per ➖ entfernen bzw. per ➕ ergänzen; bei kritischen
   Änderungen „Protokoll neu synchronisieren" (Self-Healing-Loop). Falsch erkannte
   Parteien (z. B. „Florian Mank") einfach per ➖ entfernen — die KI ersetzt sie dann in
   allen Funksprüchen durch die passende Partei. Während des Laufs nicht klicken; wird
   er doch unterbrochen, lässt er sich mit „▶️ Self-Healing fortsetzen" weiterführen.
4. **Export:** `output.json` und `protokoll.pdf` herunterladen; optional pro Audiodatei
   ein Evaluierungs-JSON. Nach erfolgreichem Export werden temporäre Audiodateien in
   `work/` automatisch und unwiderruflich gelöscht. Mit „⬅️ Zurück zur Validierung"
   lässt sich nachträglich noch etwas ändern.
5. **Beenden:** „🗑️ Projekt beenden" (Export-Seite oder Sidebar) löscht das Projekt endgültig.

### Projekte (Refresh-sicher)

Nach der Verarbeitung wird der Stand automatisch als **Projekt** unter
`work/projects/<id>.json` gespeichert und bei jeder Änderung aktualisiert. Die
Projekt-ID steht in der URL (`?projekt=<id>`) — ein versehentlicher Browser-Refresh
oder ein Neustart der App verliert also nichts. „🏠 Startseite" bzw. „Projekt schließen" in der Sidebar
führt zurück zum Upload, das Projekt bleibt in der Liste **📁 Gespeicherte Projekte**
und kann dort fortgesetzt oder gelöscht werden. Gelöscht wird erst beim Beenden.
Hinweis: Während die Verarbeitung (STT/LLM) noch läuft, existiert noch kein Projekt —
ein Refresh in diesem Moment bricht die Verarbeitung ab. Das LLM-Protokoll gehört
immer zur zuletzt gestarteten Verarbeitung, nicht zum jeweils geöffneten Projekt.

Was genau an das LLM gesendet wurde und was zurückkam, steht in `work/llm_trace.log`
(ein Block pro Request). Bequemer geht es über die Seite **🧾 LLM-Protokoll** in der
Sidebar-Navigation (`http://localhost:8501/llm-protokoll`): Kennzahlen, Übersicht je
Pipeline-Schritt, aufklappbare Einträge mit Output/Prompt/Parametern/Body, Filter nach
Schritt bzw. Fehlern und Download der Rohdatei. Die Datei wird beim Start der nächsten Verarbeitung bzw. beim
Beenden des Projekts gelöscht und enthält dieselben sensiblen Inhalte wie die Transkripte.

---

## Tests

```bash
source venv/bin/activate
pytest tests/                 # alle Tests
pytest tests/ --cov=src       # mit Coverage (Ziel: ≥ 80 % Backend)
```

Externe Dienste werden in den Tests vollständig gemockt (`requests-mock` / `unittest.mock`);
die Suite ist gegen den **lokalen Modus** geschrieben.

---

## Projektstruktur

```text
ARCTA/
├── config/
│   ├── config.yaml          # Globale Systemparameter (Modus, Modelle, Endpoints, Timeouts)
│   └── ontology/            # regeln.yaml, funkbegriffe.yaml, lokal.yaml
├── src/
│   ├── main.py              # Streamlit-Zentrale & State-Management
│   ├── version.py           # APP_VERSION (Sidebar, PDF-Fußzeile)
│   ├── frontend/            # views.py (UI-Phasen), components.py (Widgets), trace_view.py (LLM-Protokoll-Seite), project_state.py (Projekt-Persistenz), progress.py (Fortschrittsanzeige)
│   └── backend/             # audio_file, stt_client, llm_client, exporter, project_store, parties
├── tests/                   # pytest-Suite (Audio, Pipeline, Exporter)
├── docs/                    # architecture.md, requirements.md
├── work/                    # Arbeitsverzeichnis (Audio, Logs, LLM-Protokoll, Exporte, projects/)
├── requirements.txt
├── run.sh / run.bat
└── .env.example
```

Weitere technische Details: [`docs/architecture.md`](docs/architecture.md) und die
vollständige Spezifikation in [`docs/requirements.md`](docs/requirements.md).

---

## Verwendete Drittsoftware (Danksagung)

ARCTA baut auf freier Software Dritter auf. Diese Komponenten werden **nicht
mitgeliefert**, sondern beim Setup über `pip` bzw. systemweit installiert; eine
rechtliche Nennungspflicht entsteht erst bei einer Weitergabe der jeweiligen Binaries.
Die folgende Auflistung erfolgt als Danksagung und zur Transparenz. Alle Rechte und
Marken liegen bei den jeweiligen Projekten.

**Python-Bibliotheken (Laufzeit):**

| Komponente | Lizenz | Zweck |
|---|---|---|
| [Streamlit](https://streamlit.io) | Apache-2.0 | Web-UI |
| [Requests](https://requests.readthedocs.io) | Apache-2.0 | HTTP-Client (STT/LLM/OpenRouter) |
| [pydub](https://github.com/jiaaro/pydub) | MIT | Audio-Konvertierung |
| [PyYAML](https://pyyaml.org) | MIT | Config-/Ontologie-Parsing |
| [silero-vad](https://github.com/snakers4/silero-vad) | MIT | Sprachaktivitätserkennung (VAD) |
| [NumPy](https://numpy.org) | BSD-3-Clause | numerische Audio-Verarbeitung |
| [SciPy](https://scipy.org) | BSD-3-Clause | Signalverarbeitung |
| [ReportLab](https://www.reportlab.com) | BSD-3-Clause | PDF-Export |
| [python-dotenv](https://github.com/theskumar/python-dotenv) | BSD-3-Clause | `.env`-Verwaltung |
| [PySoundFile](https://github.com/bastibe/python-soundfile) | BSD-3-Clause | Audio-I/O (nutzt libsndfile) |
| [PyTorch](https://pytorch.org) | BSD-3-Clause | ML-Backend für silero-vad (optional/CUDA) |

**Nur für Tests:** [pytest](https://pytest.org) (MIT), [pytest-cov](https://github.com/pytest-dev/pytest-cov) (MIT),
[requests-mock](https://requests-mock.readthedocs.io) (Apache-2.0).

**Externe Tools & Dienste (nicht gebündelt, separat zu installieren bzw. per Netzwerk angebunden):**

| Komponente | Lizenz / Status | Anbindung |
|---|---|---|
| [FFmpeg](https://ffmpeg.org) | LGPL-2.1+ (je nach Build ggf. GPL) | Subprozess über pydub |
| [libsndfile](http://libsndfile.github.io/libsndfile/) | LGPL-2.1+ | dynamisch via PySoundFile |
| [OpenAI Whisper](https://github.com/openai/whisper) | MIT | lokaler REST-Dienst (STT) |
| [Ollama](https://ollama.com) | MIT | lokaler Dienst (LLM) |
| [OpenRouter](https://openrouter.ai) | kommerzieller Cloud-Dienst (AGB) | optionaler Online-Modus |

> Die LGPL-Komponenten (FFmpeg, libsndfile) werden ausschließlich als eigenständiger
> Prozess bzw. als dynamisch geladene Bibliothek verwendet und nicht statisch
> eingebunden oder verändert — es entsteht daraus keine Copyleft-Wirkung auf ARCTA.

---

## Lizenz & Nutzungsrechte

**© 2026 Ralf Hörhager. Alle Rechte vorbehalten.**

Dieses Repository ist **einsehbar (source-available), aber kein Open-Source-Projekt.**
Der Quellcode wird ausschließlich zur **Ansicht** öffentlich bereitgestellt. Es wird
**keine** Lizenz erteilt — insbesondere **nicht** das Recht, die Software oder Teile
davon zu **nutzen, zu vervielfältigen, zu verändern, zu verbreiten oder abgeleitete
Werke** zu erstellen. Jegliche über das Betrachten hinausgehende Nutzung bedarf der
**vorherigen schriftlichen Zustimmung** des Rechteinhabers.
