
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

---

## Features

- 🎙️ **Audio-Ingestion** für `.wav`, `.opus`, `.mp3` (Batch-Upload)
- 🔊 **Vorverarbeitung:** Mono, 16 kHz, Peak-Normalisierung (−20 dBFS), Silero-VAD
  (ONNX/CUDA) mit Energy-VAD-Fallback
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
- 👤 **Human-in-the-Loop:** editierbare Timeline mit Self-Healing-Reprocessing;
  Einsatzbezeichnung mit KI-Vorschlag vorbelegt, beteiligte Parteien als Liste (➕/➖)
- 📄 **Export:** strukturiertes `output.json` + druckfähiges PDF-Protokoll (ReportLab)
- 🔍 **LLM-Protokoll:** temporäres `work/llm_trace.log` mit allen an das LLM gesendeten
  Prompts und den vollständigen Antworten (zur Nachvollziehbarkeit der Pipeline)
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
  Audio-Parameter, `session_timeout_seconds`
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
3. **Validierung:** Timeline prüfen, `refined_text`/Sender/Empfänger korrigieren;
   in „Metadaten bearbeiten“ den KI-Vorschlag der Einsatzbezeichnung prüfen und die
   beteiligten Parteien per ➖ entfernen bzw. per ➕ ergänzen; bei kritischen
   Änderungen „Protokoll neu synchronisieren" (Self-Healing-Loop).
4. **Export:** `output.json` und `protokoll.pdf` herunterladen; optional pro Audiodatei
   ein Evaluierungs-JSON. Nach erfolgreichem Export werden temporäre `work/`-Dateien
   automatisch und unwiderruflich gelöscht.

Was genau an das LLM gesendet wurde und was zurückkam, steht in `work/llm_trace.log`
(ein Block pro Request). Die Datei wird beim Start der nächsten Verarbeitung bzw. beim
Session-Reset gelöscht und enthält dieselben sensiblen Inhalte wie die Transkripte.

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
│   ├── frontend/            # views.py (UI-Phasen), components.py (Widgets)
│   └── backend/             # audio_file, stt_client, llm_client, exporter
├── tests/                   # pytest-Suite (Audio, Pipeline, Exporter)
├── docs/                    # architecture.md, requirements.md
├── work/                    # flüchtiges Arbeitsverzeichnis (Audio, Logs, LLM-Protokoll, Exporte)
├── requirements.txt
├── run.sh / run.bat
└── .env.example
```

Weitere technische Details: [`docs/architecture.md`](docs/architecture.md) und die
vollständige Spezifikation in [`docs/requirements.md`](docs/requirements.md).
