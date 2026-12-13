# Requirements: Automated Radio Communication Transcription & Analysis (ARCTA)

---

## 1. Systemumgebung & Hardware

Standardbetrieb ist eine **lokale, isolierte** Desktop- und Backend-Anwendung ohne externe API-Aufrufe (lokaler Whisper REST + Ollama via CUDA). **Optional** kann pro Service in `config/config.yaml` ein Online-Modus via OpenRouter aktiviert werden — in diesem Fall verlassen Audio- bzw. Textdaten die Maschine (siehe Sektion 5.2, 8.2 und 14).

- **Betriebssystem:** Linux Mint 21.x / 22.x (Ubuntu-Basis)
- **CPU:** AMD Ryzen 5 (Minimum 16 logische Cores / Threads)
- **Arbeitsspeicher:** 32 GB DDR4 RAM
- **Grafikkarte:** NVIDIA RTX 5070 Ti (CUDA-Support zwingend erforderlich für lokalen Modus)
- **Laufzeitumgebung:** Python 3.10+ innerhalb einer virtuellen Umgebung (`.venv`)
- **Online-Modus:** zusätzlich `OPENROUTER_API_KEY` in `.env` und Internetzugang erforderlich.

### Kritische CUDA-Bedingung (nur lokaler Modus)
Im **lokalen Modus** müssen alle rechenintensiven KI-Komponenten (Whisper-STT sowie Ollama-LLM) explizit so konfiguriert sein, dass sie die NVIDIA-GPU via CUDA nutzen. Ein Fallback auf CPU-Execution während des regulären Betriebs ist für die Transkription und Inferenz untersagt (Ausnahme: Unkritische administrative Skripte). Im **Online-Modus** übernimmt der Cloud-Provider die Inferenz; CUDA ist dort nicht erforderlich.

---

## 2. Projektbeschreibung & Systemarchitektur

### Zielsetzung
ARCTA (Automated Radio Communication Transcription & Analysis) dient der automatisierten, lokalen Erfassung, Transkription, Strukturierung und Analyse von Sprechfunkverkehr aus dem BOS-Bereich (Behörden und Organisationen mit Sicherheitsaufgaben wie Feuerwehr, Rettung, Bundesheer). Das System verarbeitet asynchrone Audio-Batches, rekonstruiert den Gesprächsverlauf mittels einer dreistufigen Hybrid-Segmentierung und überführt dialektbehaftete Rohdaten in ein normiertes, hochdeutsches Einsatzprotokoll.

### Systemarchitektur & Pipeline-Ablauf
Die Anwendung folgt einer sequentiellen Pipeline, gesteuert über eine zentrale Orchestrierungsschicht im Backend:

1. **Audio Ingestion & Vorverarbeitung:** Validierung, Konvertierung, Normalisierung und Voice Activity Detection (VAD).
2. **STT (Speech-to-Text):** Übergabe der Segmente an eine lokale Whisper-Instanz via REST-Schnittstelle unter Beibehaltung exakter Zeitstempel.
3. **Hybrid-Segmentierung:** Kombination aus zeitbasierten Whisper-Blöcken, syntaktischen Regex-Regeln des BOS-Funks und semantischer LLM-Nachbesserung.
4. **LLM-Veredelung:** Kontextsensitive Korrektur von Dialekten, semantische Filterung anhand einer statischen Ontologie und automatische Sprecheridentifikation (Sender/Empfänger).
5. **Human-in-the-Loop Validation:** Visuelle Aufbereitung in einer Streamlit-Web-UI zur manuellen Korrektur durch den Benutzer inklusive eines Self-Healing-Reprocessing-Loops.
6. **Strukturierter Export:** Persistierung des finalen Zustands in eine valide JSON-Struktur sowie Generierung eines druckfähigen PDF-Einsatzprotokolls.

---

## 3. Projekt- & Verzeichnisstruktur

Das Projekt muss exakt nach der folgenden Struktur aufgebaut werden. Alle temporären Verarbeitungsdaten, Logfiles und finalen Exporte werden in einem dedizierten, flüchtigen Arbeitsverzeichnis (`work/`) verwaltet.

```text
ARCTA/
├── config/
│   ├── config.yaml          # Globale Systemparameter (Modellnamen, Timeouts, REST-Ports)
│   └── ontology/            # regeln.yaml, funkbegriffe.yaml, lokal.yaml (Begriffe, Schlüsselwörter, BOS-Muster)
├── src/
│   ├── __init__.py
│   ├── main.py              # Hauptanwendung (Streamlit-Zentrale & Pipeline-Orchestrator)
│   ├── frontend/
│   │   ├── __init__.py
│   │   ├── components.py    # UI-Widgets, Statusanzeigen, interaktive Tabellen
│   │   ├── views.py         # Ansichten für Upload-, Validierungs- und Exportphase
│   │   └── trace_view.py    # Eigene Seite zur Anzeige des LLM-Protokolls
│   └── backend/
│       ├── __init__.py
│       ├── audio_file.py    # Audio-Konvertierung, Normalisierung und VAD-Schnitt
│       ├── stt_client.py    # REST-Client für die lokale Whisper-API
│       ├── llm_client.py    # REST-Client für Ollama (Inferenz, Prompting, JSON-Validierung)
│       └── exporter.py      # Generierung von output.json und ReportLab PDF
├── tests/
│   ├── test_audio.py        # Unittests für pydub-Konvertierung & VAD
│   ├── test_pipeline.py     # Integrationstests der Segmentierungs- und LLM-Logik
│   └── test_exporter.py     # Validierung der JSON-Struktur und PDF-Layoutintegrität
├── docs/
│   └── architecture.md      # Technische Dokumentation der Softwarekomponenten
├── work/                    # Lokales Arbeitsverzeichnis (Temporäres Audio, Logs, Exporte)
│   ├── errors.log           # Zentrales Fehler-Logfile
│   ├── llm_trace.log        # Temporäres Protokoll aller LLM-Requests/-Responses
│   └── .gitkeep             # Verzeichnisplatzhalter für Git
├── .env.example             # Vorlage für Umgebungsvariablen (API-Pfade, Ports, Pfade)
├── .gitignore               # Ignoriert .venv/, work/* (außer .gitkeep), und sensitive Daten
├── requirements.txt         # Explizite, versionierte Python-Abhängigkeiten
└── run.sh                   # Start-Skript für Linux Mint (Aktiviert venv, prüft CUDA & startet Streamlit)

```

---

## 4. Audio-Ingestion & Vorverarbeitung

### Technische Anforderungen (Input)

Das Backend muss die Formate `.wav`, `.opus` und `.mp3` nativ akzeptieren. Mehrfach-Uploads (Batching) innerhalb einer Session sind zulässig.

### Vorverarbeitungs-Pipeline (`src/backend/audio_file.py`)

Jede hochgeladene Datei muss vor der Weiterleitung an das STT-System mithilfe der Bibliothek `pydub` (unter Verwendung des systemweiten `ffmpeg`-Backends) standardisiert werden:

1. **Kanalkonvertierung:** Transformation von Stereo/Multi-Kanal in ein striktes **Mono-Signal**.
2. **Resampling:** Konvertierung der Abtastrate auf exakt **16.000 Hz (16 kHz)**.
3. **Lautstärke-Normalisierung:** Durchführung einer Peak-Normalisierung auf einen Zielwert von `-20 dBFS`, um Übersteuerungen oder zu leise Passagen im Sprechfunk auszugleichen.
4. **Voice Activity Detection (VAD):** Integration von `silero-vad` (lokales ONNX-Modell via CUDA), um reine Rausch- oder Stille-Phasen vorab zu isolieren. Das System übergibt nur Audioabschnitte mit tatsächlicher Sprachaktivität an den STT-Dienst, um Inferenzzeit zu sparen. Die relativen Zeitstempel zum Sessionstart müssen dabei mathematisch exakt beibehalten werden.

---

## 5. Speech-to-Text (STT) Schnittstelle

Die Transkription erfolgt entweder über einen lokalen REST-Service (Default) oder via OpenRouter (optional). Der aktive Modus wird in `config/config.yaml` unter `stt_service.mode` gesetzt (`"local"` | `"online"`).

### 5.1 Lokaler Modus (Default)

Lokaler REST-Service hostet das Whisper-Modell, beschleunigt über CUDA.

* **Endpoint:** `POST http://127.0.0.1:8000/transcribe`
* **Payload:** `multipart/form-data` mit dem Parameter `file` (Binärdaten des normalisierten Mono-Audios).
* **Zwingendes Antwortformat (JSON):** Der Service darf keinen flachen Text zurückgeben, sondern muss eine detaillierte Struktur inklusive Zeitstempeln auf Segment- und Wortebene liefern.

```json
{
  "text": "florian amstetten von tank leiben kommen",
  "segments": [
    {
      "id": 0,
      "start": 12.4,
      "end": 16.2,
      "text": "florian amstetten von tank leiben kommen",
      "words": [
        {"word": "florian", "start": 12.4, "end": 12.9},
        {"word": "amstetten", "start": 12.9, "end": 13.5},
        {"word": "von", "start": 13.5, "end": 13.8},
        {"word": "tank", "start": 13.8, "end": 14.3},
        {"word": "leiben", "start": 14.3, "end": 15.0},
        {"word": "kommen", "start": 15.0, "end": 16.2}
      ]
    }
  ]
}

```

### Zeitbasis-Regel

Alle Zeitstempel (`start`, `end`) beziehen sich auf Sekunden als Gleitkommazahl (`float`), relativ zum Beginn der jeweiligen Audiodatei. Bei Multi-File-Uploads berechnet das Backend eine globale, fortlaufende Zeitachse (kumulierte Addition der Einzellängen in chronologischer Reihenfolge der Dateinamen oder Metadaten).

### 5.2 Online-Modus (optional, OpenRouter)

Wird `stt_service.mode: "online"` gesetzt, dispatcht `src/backend/stt_client.py` auf den OpenRouter-Endpoint.

* **Endpoint:** `POST https://openrouter.ai/api/v1/audio/transcriptions`
* **Auth:** `Authorization: Bearer <OPENROUTER_API_KEY>` (aus `.env`)
* **Payload (JSON, kein multipart):**

```json
{
  "model": "nvidia/parakeet-tdt-0.6b-v3",
  "input_audio": {"data": "<base64-encoded-wav>", "format": "wav"},
  "language": "de"
}
```

* **Standardmodell:** `nvidia/parakeet-tdt-0.6b-v3`. Konfigurierbar via `stt_service.online.model` oder ENV-Variable `STT_ONLINE_MODEL`.
* **Antwort-Normalisierung:** Die OpenRouter-Antwort wird in `_normalize_response()` auf das in 5.1 beschriebene Verbose-Schema gemappt (Fallback: ein synthetisches Segment über die volle Audiodauer, falls keine `segments` geliefert werden). Die nachgelagerte Pipeline arbeitet modus-agnostisch weiter.
* **Fehlerverhalten:** 4xx-Antworten (außer 429) werfen sofort einen `RuntimeError` mit HTTP-Status und Server-Body — kein sinnloser Retry-Loop bei Auth- oder Bad-Request-Fehlern.

---

## 6. Dreistufige Hybrid-Segmentierungsstrategie

Sprechfunk im BOS-Bereich besitzt keine studiofokussierten Pausen, leidet unter Überlappungen ("Zwischenfunken") und weist eine hochgradig dynamische Struktur auf. Zur zuverlässigen Extraktion einzelner Funksprüche implementiert der Agent eine dreistufige Pipeline:

### Phase 1: Primitive Segmente (STT-Basis)

Das System übernimmt die von Whisper gelieferten nativen `segments` als initiale, rein zeitbasierte Rohblöcke. Ein primitiver Funkspruch beginnt mit dem `start`-Wert des ersten Worts und endet mit dem `end`-Wert des letzten Worts eines Segments.

### Phase 2: Regelbasierte Syntax-Detektion (Regex)

Das Backend analysiert die Textinhalte der primitiven Segmente kontinuierlich anhand der in `config/ontology/regeln.yaml` hinterlegten BOS-Muster (`keywords`, `patterns`) mittels regulärer Ausdrücke (Case-Insensitive):

* **Start-Indikatoren:** Erkennung von Phrasen wie `^.*\\bVON\\b.*$` oder `^\\bHIER\\b.*$`. Wird ein bekanntes Funkrufzeichen aus der Ontologie extrahiert, markiert dies den potenziellen Beginn eines neuen Sprecherwechsels.
* **Ende-Indikatoren:** Explizite Erkennung der normierten Abschlusswörter wie `\\bKOMMEN\\b`, `\\bENDE\\b` oder `\\bWARTEN ENDE\\b`. Diese Worte erzwingen einen harten Schnitt des Segments, selbst wenn Whisper nachfolgende Sätze in denselben Block gruppiert hat.

### Phase 3: Semantische LLM-Verarbeitung (gesamthaft pro Funkverkehr)

Da Phase 1 und Phase 2 fehleranfällig gegenüber akustischen Fehlinterpretationen sind, übernimmt das LLM die semantische Konsolidierung. **Wichtig (Performance-Designentscheidung):** Das LLM wird **nicht** pro Audiosegment aufgerufen. Stattdessen läuft zuerst die reine STT-Phase über alle Segmente; erst danach erfolgt die LLM-Verarbeitung gebündelt pro Funkverkehr (siehe §7). Das LLM besitzt dabei das exklusive Recht, Funksprüche semantisch zu spalten (z. B. wenn ein „Zwischenfunker" mitten im Satz einbricht) oder zusammenzuführen (z. B. wenn eine Sprechpause fälschlich als Gesprächsende gewertet wurde).

Dadurch sinkt die Zahl der LLM-Aufrufe von N+M (N Segmente + M Reviews) auf **1 Grenzprüfungs-Call + M Veredelungs-Calls**, und die Ontologie wird je Verkehr statt je Segment übertragen. Die frühere per-Segment-Funktion `refine_transcription()` bleibt für Unit-Tests und den manuellen Self-Healing-Loop erhalten, ist aber nicht mehr Teil des Haupt-Pfads.

---

## 7. Funkverkehr-Erkennung (Session-Grouping)

Ein **Funkverkehr** beschreibt eine in sich geschlossene Konversation (z. B. eine vollständige Abfrage von Lagemeldungen).

* **Beginn:** Erster erkannter Funkspruch der Session oder nach einer expliziten `ENDE`-Meldung des vorherigen Funkverkehrs.
* **Ende-Kriterien:**
1. Das explizite Auftreten des Keywords `ENDE` im (rohen oder veredelten) Text.
2. Ein konfigurierbarer Timeout (Parameter `system.session_timeout_seconds` in `config.yaml`, Default: `10.0 Sekunden`) ohne jegliche relevante Sprachaktivität.
3. Die explizite semantische Klassifizierung des LLMs, dass ein Thema formal abgeschlossen wurde.

### 7.1 Heuristische Vorgruppierung (`backend/conversation.py`)

`group_into_conversations(transmissions, timeout_seconds)` fasst die chronologische Funkspruch-Liste in Funkverkehre zusammen: Ein neuer Verkehr beginnt, wenn der vorherige Funkspruch `ENDE` enthält (`ends_conversation()`) **oder** die zeitliche Lücke zum nächsten Funkspruch (aus `timestamp_relative`) größer als `session_timeout_seconds` ist. Da diese Gruppierung **vor** der LLM-Veredelung läuft, prüft `ends_conversation()` das `ENDE`-Keyword auch im rohen STT-Text. Diese Stufe ist schnell und dient als **Fallback** für die nachfolgende LLM-Grenzprüfung.

### 7.2 LLM-Grenzprüfung (`llm_client.segment_conversations()`)

Die Trennung der Funkverkehre darf nicht allein an STT-`ENDE`/Timeout hängen. Daher übergibt die Orchestrierung die chronologische Liste der Rohsegmente (Nummer, Zeit, Rohtext) **gesamthaft** an das LLM, das sie in zusammenhängende Funkverkehre partitioniert (Berücksichtigung von Sender/Empfänger, Thema, Rufaufbau, Zeitabstand). Das Ergebnis muss eine vollständige Partition aller Segmente sein; bei ungültigem/leerem JSON fällt das System auf die heuristische Vorgruppierung (§7.1) zurück.

### 7.3 Gesamthafte Veredelung je Funkverkehr (`llm_client.review_conversation()`)

Jeder abgegrenzte Funkverkehr wird **gesamthaft in EINEM LLM-Call** veredelt. Das LLM sieht alle Funksprüche im Zusammenhang, transformiert Dialekt → Hochdeutsch, erkennt Sender/Empfänger und Klassifikation, korrigiert frühere Funksprüche **rückwirkend** (z. B. ein anfangs `UNBEKANNT`-er Sender wird später namentlich genannt) und **darf Funksprüche teilen oder zusammenführen** (echte semantische Re-Segmentierung) mit `start_time`/`end_time` innerhalb des Verkehrs-Zeitbereichs.

* Läuft **automatisch** nach der STT-Phase (Teil von „Verarbeitung starten") für **jeden** Verkehr (auch mit nur einem Funkspruch).
* Defensiv: Liefert das LLM ungültiges/leeres JSON, bleibt der Rohtext des Verkehrs unverändert erhalten.
* Der STT-Rohtext (`raw_text`) wird bei Teilung/Zusammenführung per Zeit-Überlappung den neuen Funksprüchen zugeordnet, sodass `text_raw` im Evaluierungs-Export vollständig bleibt.
* Token-Budget der Verkehrs-Calls: `llm_service.review_max_tokens` (Default = `max_tokens`).
* Laufzeit/Kosten von Grenzprüfung und Veredelung werden der jeweiligen Audiodatei in `session_metadata['file_stats']` zugerechnet.

Abzugrenzen vom **manuellen** Self-Healing-Loop (Phase 2, §11): Dieser wird vom Benutzer nach manuellen Korrekturen ausgelöst; die hier beschriebene Verarbeitung läuft automatisch nach der STT-Phase.

---

## 8. LLM-Verarbeitung & Veredelung (`src/backend/llm_client.py`)

Die LLM-Veredelung erfolgt entweder lokal über Ollama (Default) oder via OpenRouter (optional). Der aktive Modus wird in `config/config.yaml` unter `llm_service.mode` gesetzt (`"local"` | `"online"`). Beide Modi nutzen dieselbe `_build_prompt()`-Logik und denselben Validierungs-/Korrektur-Loop — nur der HTTP-Versand unterscheidet sich.

### 8.1 Lokaler Modus (Default) — Ollama

Lokale Instanz von **Ollama**, welche standardmäßig das Modell `qwen3.5:9b` über CUDA ausführt.

* **Endpoint:** `POST http://localhost:11434/api/generate`
* **Payload-Konstruktion:** Das Argument `"format": "json"` **muss** zwingend im Request-Body übergeben werden, um das Modell deterministisch auf JSON-Ausgaben zu zwingen.

### LLM Inferenz-Payload (Beispiel)

```json
{
  "model": "qwen3.5:9b",
  "prompt": "[Zusammengeführter Prompt aus System-Regeln, Ontologie, Historie und Rohtext]",
  "options": {
    "temperature": 0.0,
    "num_predict": 1024
  },
  "stream": false,
  "format": "json"
}

```

### Prompt-Injektion-Architektur (Strikte Struktur)

Der Prompt setzt sich dynamisch aus vier Komponenten zusammen:

1. **System-Prompt:** Definition der Rolle (BOS-Experte Österreich), Transformationsregeln (Dialektkompensation, z. B. "tank" -> "Tanklöschfahrzeug" gem. Ontologie, Syntaxkorrektur).
2. **Ontologie-Kontext:** Injektion der serialisierten, gelabelten Ontologie-Sektionen aus `config/ontology/` (`regeln`, `funkbegriffe`, `lokal`) zur korrekten Zuordnung von Rufzeichen, Ortsnamen und Prioritäten.
3. **Historischer Verlauf:** Die letzten `N` (konfigurierbar) bereits verarbeiteten und veredelten Funksprüche, um Kontinuität bei unvollständigen Sätzen zu gewährleisten.
4. **User-Kontext:** Freitext-Eingaben des Disponenten aus der UI-Phase 1.

### Exakter System-Prompt (Mandatory)

```text
SYSTEM:
Du bist eine hochpräzise Analyse-Einheit für den österreichischen BOS-Sprechfunk (Feuerwehr, Rettung, Bundesheer). Deine Aufgabe ist es, einen fehlerhaften, dialektgeprägten STT-Rohtext in ein standardisiertes, strukturiertes JSON-Format zu transformieren.

STRIKTE REGELN:
1. KORREKTUR: Transformiere Dialektausdrücke und akustische Fehler in fehlerfreies Hochdeutsch unter strikter Einhaltung der BOS-Funksyntax (z.B. "florian amstetten von tank leiben" -> "Florian Amstetten von Tank Leiben").
2. IDENTIFIKATION: Ermittle anhand des Textes und Mustern ("SENDER von EMPFÄNGER") exakt das sendende Funkrufzeichen (sender) und das empfangende Funkrufzeichen (receiver). Nutze dafür die bereitgestellte ONTOLOGY.
3. KLASSIFIKATION: Bestimme den Nachrichtentyp (message_type) und die Priorität (priority) anhand der Schlüsselwörter in der ONTOLOGY.
4. SEGMENTIERUNG: Falls der Rohtext Funksprüche von verschiedenen Sendern enthält (Zwischenfunken), trenne diese strikt.
5. OUTPUT: Antworte AUSSCHLIESSLICH mit einem validen JSON-Objekt, das exakt dem vorgegebenen SCHEMA entspricht. Füge keinerlei Erklärungen, Einleitungen oder Markdown-Formatierungen außerhalb des JSON-Blocks hinzu.

KONTEXT DER VORHERIGEN FUNKSPRÜCHE:
{previous_transmissions}

ONTOLOGIE (YAML):
{ontology_yaml}

MANUELLER USER-KONTEXT (EINSATZDETAILS):
{user_context}

AKTUELLER ROHTEXT ZUR VERARBEITUNG:
{raw_text}

```

### Strikte LLM-Ausgabestruktur (Target Schema)

Das LLM **muss** für jedes verarbeitete Segment eine Antwort liefern, die exakt folgendem JSON-Schema entspricht:

```json
{
  "transmission_id": "Format: UUIDv4",
  "clean_text": "Florian Amstetten von Tank Leiben, kommen.",
  "sender": "Tank Leiben",
  "receiver": "Florian Amstetten",
  "message_type": "Meldung",
  "priority": "NORMAL",
  "start_time": 12.4,
  "end_time": 16.2,
  "confidence": {
    "stt": 0.81,
    "llm": 0.95
  },
  "keywords": ["KOMMEN"]
}

```

### 8.2 Online-Modus (optional, OpenRouter)

Wird `llm_service.mode: "online"` gesetzt, dispatcht `_http_post()` auf `_post_openrouter()`.

* **Endpoint:** `POST https://openrouter.ai/api/v1/chat/completions` (OpenAI-kompatibel)
* **Auth:** `Authorization: Bearer <OPENROUTER_API_KEY>` (aus `.env`)
* **Payload (Beispiel):**

```json
{
  "model": "deepseek/deepseek-v4-flash",
  "messages": [{"role": "user", "content": "<vollstaendiger BOS-Prompt aus _build_prompt()>"}],
  "temperature": 0.0,
  "max_tokens": 1024,
  "response_format": {"type": "json_object"}
}
```

* **Standardmodell:** `deepseek/deepseek-v4-flash`. Konfigurierbar via `llm_service.online.model` oder ENV-Variable `LLM_ONLINE_MODEL`.
* **Geteilte Parameter:** `temperature`, `max_tokens` und `context_window_history_size` werden aus den top-level-Feldern von `llm_service` übernommen (gelten für beide Modi).
* **Antwort-Extraktion:** `response["choices"][0]["message"]["content"]` (statt Ollamas `response`-Feld).
* **Fehlerverhalten:** 4xx-Antworten (außer 429) werfen sofort `RuntimeError` mit HTTP-Status und Server-Body.

### Defensiver Parser & JSON-Validierungs-Schleife

Der `llm_client.py` muss die Antwort des Modells validieren — **modus-agnostisch**, also identisch für Ollama- und OpenRouter-Responses. Falls das JSON unvollständig ist oder Syntaxfehler aufweist, muss das System einen automatischen Fehler-Korrektur-Prompt (Maximal 2 Versuche) an den aktiven Backend-Endpoint senden. Schlägt dies fehl, greift ein Fallback-Mechanismus: Das System baut manuell ein valides JSON-Objekt, befüllt `clean_text` mit dem unveränderten `raw_text`, setzt `sender` und `receiver` auf `"UNBEKANNT"` und loggt den Vorfall in `work/errors.log`.

---

## 9. Statische System-Ontologie (`config/ontology/`)

Die Ontologie ist die Single Source of Truth für Rollen, Funkrufzeichen-Muster, Prioritäten-Mapping und textuelle Trigger. Sie ist auf **drei Dateien im Verzeichnis `config/ontology/`** aufgeteilt — getrennt nach Änderungs-Frequenz und Zuständigkeit:

| Datei | Inhalt | Ändert sich |
|-------|--------|-------------|
| `regeln.yaml` | Funkregeln & Funktionswörter: `keywords` (Textbausteine wie KOMMEN/ENDE/HIER/VON …), `message_types`, `priorities`, `patterns`, `phonetic_alphabet`, `spelling_rules` | praktisch nie (BOS-/NÖ-weit) |
| `funkbegriffe.yaml` | Überregionale FW-Terminologie: `vehicle_callsigns` (Tank/Pumpe/Leiter …), `functions` (Lotse, Kommandant …), `cross_org_callsigns` (Äskulap, Christophorus …), `synonyms` (Dialekt→Hochdeutsch), `naming_scheme` | selten |
| `lokal.yaml` | Einsatzraum-spezifisch: `feuerwehren` (Ortsnamen je Abschnitt), `organizations`, `bezirk` | pro Standort/Übung |

**Laden & Mergen:** `llm_client._load_ontology()` liest alle `*.yaml` aus `config/ontology/` und liefert ein nach Dateiname gruppiertes Dict (`{"regeln": …, "funkbegriffe": …, "lokal": …}`). Fehlt das Verzeichnis, greift ein Fallback auf eine alte Einzeldatei `config/ontology.yaml` (flaches Format). Die Sektionen werden gelabelt in den LLM-Prompt injiziert; `split_by_keywords()` zieht die `keywords` aus `regeln`.

Beispiel `regeln.yaml` (Auszug):
```yaml
keywords:
  KOMMEN: { meaning: "Antwort erwartet, Gespräch offen", action: "STAY_OPEN" }
  ENDE:   { meaning: "Gespräch formal beendet", action: "FORCE_CLOSE" }
  HIER:   { meaning: "Kennzeichnet die sendende Funkstelle", action: "MARK_SENDER" }
  VON:    { meaning: "Trennt Empfänger VON Sender", action: "SPLIT_PARTIES" }
message_types: ["Meldung", "Befehl", "Frage", "Antwort", "Notruf", "Durchsage", "Funkspruch"]
priorities:    ["NORMAL", "SEHR_DRINGEND", "FLASH", "MAYDAY"]
patterns:
  - "(?P<receiver>.+) VON (?P<sender>.+)"
  - "HIER (?P<sender>[^,.]+)"
phonetic_alphabet: { A: "Anton", B: "Berta", ... }   # österr. Buchstabiertabelle
```

---

## 10. Konfigurations-Spezifikation (`config/config.yaml`)

```yaml
system:
  device: "cuda"
  log_level: "INFO"
  session_timeout_seconds: 10.0

stt_service:
  mode: "local"                              # "local" | "online"
  # Lokal (Whisper REST):
  endpoint: "http://127.0.0.1:8000/transcribe"
  timeout_seconds: 120
  retry_attempts: 3
  # Online (OpenRouter):
  online:
    provider: "openrouter"
    endpoint: "https://openrouter.ai/api/v1/audio/transcriptions"
    model: "nvidia/parakeet-tdt-0.6b-v3"
    language: "de"
    response_format: "verbose_json"

llm_service:
  mode: "local"                              # "local" | "online"
  # Lokal (Ollama):
  endpoint: "http://localhost:11434/api/generate"
  model_name: "qwen3.5:9b"
  temperature: 0.0
  max_tokens: 1024
  context_window_history_size: 5
  # Online (OpenRouter):
  online:
    provider: "openrouter"
    endpoint: "https://openrouter.ai/api/v1/chat/completions"
    model: "deepseek/deepseek-v4-flash"

audio_processing:
  target_sample_rate: 16000
  target_channels: 1
  normalization_dbfs: -20.0
  vad_aggressiveness: 3
  vad_silence_ms: 1500     # Pause ab der ein neuer Funkspruch beginnt (Datensatz: innen ≤ 1,5 s, zwischen ≥ 2,5 s)
  vad_min_speech_ms: 300   # kürzere Sprachinseln verwerfen (1500 ms verwarf echte Sprache)
```

**Hinweise:**
- Für `mode: "online"` muss `OPENROUTER_API_KEY` in `.env` gesetzt sein. Vorlage: `.env.example`.
- **Mischbetrieb** ist erlaubt (z.B. STT online + LLM lokal oder umgekehrt) — die Modi werden pro Service einzeln dispatcht.
- Optionale ENV-Overrides für Modellnamen ohne config.yaml zu ändern: `STT_ONLINE_MODEL`, `LLM_ONLINE_MODEL`.

---

## 11. Web-UI & State-Management (`src/main.py`)

Die Benutzeroberfläche wird mittels **Streamlit** realisiert. Da Streamlit bei Benutzerinteraktionen das Skript von oben nach unten neu ausführt, ist ein robustes State-Management über `st.session_state` zwingend erforderlich. Ein Datenverlust während des Workflows muss architektonisch ausgeschlossen sein.

### Zustandskomponenten im `st.session_state`

* `st.session_state.pipeline_step`: Steuert die aktive Ansicht (`"UPLOAD"`, `"VALIDATION"`, `"EXPORTED"`).
* `st.session_state.user_context`: Speicher für das optionale Freitextfeld der Einsatzdetails.
* `st.session_state.transmissions_data`: Eine Liste von Dictionaries, welche die veredelten Segmente im exakten Format des LLM-Target-Schemas hält.
* `st.session_state.session_metadata`: Globale Metadaten der aktuellen Verarbeitung (Datum, Einsatzname, Beteiligte).
* `st.session_state.project_id`: ID des aktiven Projekts (hex), gespiegelt in der URL als `?projekt=<id>`.

### Projekt-Persistenz (Refresh-Sicherheit)

`st.session_state` geht bei einem Browser-Refresh verloren. Deshalb wird der Bearbeitungsstand nach erfolgreicher Verarbeitung als **Projekt** gespeichert (`src/backend/project_store.py`, `work/projects/<id>.json`, atomares Schreiben):

* **Inhalt:** `pipeline_step`, `user_context`, `transmissions_data`, `session_metadata` sowie die noch nicht synchronisierten Formularwerte (`field_date`, `field_operation_name`, `field_parties_list`).
* **Autosave:** Zu Beginn und am Ende jedes Reruns wird der Stand gespeichert, sofern er sich geändert hat (Snapshot-Vergleich).
* **Wiederherstellung:** Ist `?projekt=<id>` gesetzt und die Session leer (Refresh, App-Neustart), wird das Projekt geladen. Ungültige/unbekannte IDs werden ignoriert (nur hex-IDs zulässig, kein Path-Traversal).
* **Projektliste:** Die Upload-Seite listet alle gespeicherten Projekte (Fortsetzen / Löschen mit Bestätigung).
* **Lebensdauer:** Ein Projekt wird erst gelöscht, wenn der Benutzer es **beendet** („🗑️ Projekt beenden", mit Bestätigung) oder in der Liste löscht. „Projekt schließen" kehrt zum Upload zurück, ohne zu löschen. Beim Beenden werden zusätzlich LLM-Protokoll und temporäres Audio gelöscht; die Sitzungs-Einstellungen (Modus/Modell) bleiben erhalten.
* **Grenzen:** Während der laufenden Verarbeitung existiert noch kein Projekt; ein Refresh bricht sie ab. `work/llm_trace.log` bleibt global (zuletzt gestartete Verarbeitung).

---

### UI-Phasen & Benutzerführung

#### Phase 1: Ingestion & Initialisierung (`src/frontend/views.py` -> Upload)

* **Komponenten:** File-Uploader für mehrere Dateien (`.wav`, `.opus`, `.mp3`). Textarea für optionalen Kontext (z. B. *"Verkehrsunfall auf A1, Beteiligte Feuerwehren: Amstetten und Leiben"*). Ein Button **"Verarbeitung starten"**.
* **Aktion:** Beim Klick wird die Backend-Pipeline asynchron getriggert. Eine Fortschrittsanzeige (`frontend/progress.py`) zeigt eine Schrittleiste (✅ erledigt / ⏳ aktiv / ⬜ offen: Audio & Transkription → Funkverkehr-Grenzen → Veredelung (LLM) → Einsatzbezeichnung) und einen `st.progress`-Balken über die gesamte Pipeline (geschätzte Zeitanteile 45 / 10 / 40 / 5 %) mit Prozent, Detail (Datei/Segment bzw. Funkverkehr x/y) und verstrichener Zeit. Während eines einzelnen LLM-Calls steht der Balken (blockierender Aufruf). Nach Abschluss werden die Daten in `st.session_state.transmissions_data` geschrieben und `pipeline_step` auf `"VALIDATION"` gesetzt.

#### Phase 2: Human-in-the-Loop Korrektur & Semantische Veredelung

* **Komponenten:** Darstellung des rekonstruierten Funkverkehrs als chronologische Timeline. Jedes Segment wird in einer editierbaren Karte oder Tabellenzeile dargestellt. Die Tabelle „Erkannte Funksprüche" zeigt Nr., Zeitstempel, STT-Rohdaten, LLM-verfeinerten Text, Sender, Empfänger und Typ als scrollbaren Ausschnitt (max. 520 px Höhe) mit per Maus änderbaren Spaltenbreiten; lange Funksprüche werden umgebrochen (Zeilenhöhe nach dem längsten Spruch, max. 150 px; Zelle anklicken zeigt den vollen Text). `source_file`, `priority` und `context_tags` bleiben im Datensatz/Export, werden aber nicht als Spalte angezeigt; unter der Tabelle steht, welche Nummern zu welcher Audiodatei gehören (z. B. „Nr. 1–7: a.wav · Nr. 8–15: b.wav").
* **Editierbare Felder:** Der Benutzer kann den `refined_text`, den erkannten `sender` sowie den `receiver` über Dropdowns (gespeist aus `config/ontology/`) oder Freitext korrigieren.
* **Metadaten:** Die Einsatzbezeichnung ist mit einem KI-Vorschlag vorbelegt (`llm_client.suggest_operation_name()`, ein LLM-Call nach der Veredelung auf Basis des veredelten Protokolls und des User-Kontexts; leer, wenn keine Einsatzart erkennbar ist; volles Token-Budget, da Reasoning-Modelle sonst ohne Inhalt abbrechen) und bleibt frei editierbar. Der unveränderte Vorschlag liegt zusätzlich in `session_metadata["operation_name_suggestion"]`; weicht das Feld davon ab, wird der Vorschlag darunter angezeigt und lässt sich per „↩️ Vorschlag übernehmen" wiederherstellen. Die beteiligten Parteien (initial alle erkannten Sender/Empfänger ≠ `UNBEKANNT`) werden als Liste dargestellt: ➖ entfernt einen Eintrag, ➕ fügt einen neuen hinzu; Duplikate (case-insensitive) werden ignoriert. Werden in einem Funkspruch mehrere Parteien gleichzeitig angerufen (z. B. Empfänger „Lastrohr, Pumpe Rohr und Tankrohr"), bleibt der Empfänger im Funkspruch vollständig erhalten; in der Parteien-Liste erscheint jede Partei einzeln (`backend/parties.py`, Trenner Komma, Semikolon, „und", „sowie", „&"). Auch eine manuelle Eingabe „A und B" ergibt zwei Einträge.
* **Der Self-Healing Loop (Kritisch):** Der Button **"Protokoll neu synchronisieren"** ist immer aktiv. Bei Aktivierung prüft die KI **alle Funkverkehre** erneut, gesamthaft je Verkehr (`llm_client.review_conversation(..., corrections=...)`, ein Call je Funkverkehr). Die Korrekturen des Benutzers gehen als verbindlicher Block in den Prompt (`build_healing_corrections()`): Einsatzbezeichnung, Datum, gültige Parteien sowie alle Sender/Empfänger, die der Benutzer aus der Parteien-Liste entfernt hat, als **Fehlerkennungen** mit der vermutlich gemeinten Partei (`views.removed_party_names()`, difflib ≥ 0,6; Sammelrufe wie „Alle" ausgenommen). Die KI ersetzt sie in `clean_text`, Sender und Empfänger. **Fortschritt:** Ladebalken (Funkverkehr x/y, Prozent, Laufzeit) und Status-Log je Verkehr, Hinweis „nicht klicken". **Unterbrechung:** Der Zwischenstand wird nach jedem Verkehr gespeichert (`healing_pending`, persistiert); Phase 2 bietet dann „▶️ Self-Healing fortsetzen" oder „Abbrechen (Zwischenstand behalten)". Nach Abschluss meldet die App die Zahl geprüfter Verkehre und warnt, falls als falsch markierte Namen noch vorkommen (`views.leftover_names()`). Nach dem Self-Healing wird die Parteien-Liste an die Schreibweise der korrigierten Sender/Empfänger angeglichen (`views.reconcile_parties()`: exakter Treffer bleibt, sonst Ersatz durch den ähnlichsten Sender/Empfänger mit Ähnlichkeit ≥ 0,75, der noch keiner anderen Partei entspricht; ohne Treffer bleibt die Partei unverändert), damit Metadaten und Protokoll übereinstimmen.
* **Abschluss:** Ein Button **"Protokoll validieren & abschließen"** friert den Zustand ein, berechnet die finalen Metadaten und schaltet um auf Phase 3.

#### Phase 3: Export

* Vorschau (Datum, Einsatz, Anzahl, Timeline) und Downloads (`output.json`, `protokoll.pdf`, Evaluierungs-JSON je Audiodatei).
* **Zurück zur Validierung:** Ein Button **"⬅️ Zurück zur Validierung"** setzt `pipeline_step` auf `"VALIDATION"`, damit nachträglich Metadaten geändert oder neu synchronisiert werden können; danach wird erneut abgeschlossen.
* **Projekt beenden:** **"🗑️ Projekt beenden"** (mit Bestätigung) löscht das gespeicherte Projekt und setzt die Sitzung zurück.

---

## 12. Exporter-Spezifikation (`src/backend/exporter.py`)

### 12.1 Datenmodell (`work/output.json`)

Nach der Validierung generiert das System eine standardisierte JSON-Datei. Das Datenmodell verknüpft globale Metadaten mit der sequentiellen Liste der korrigierten Funksprüche.

```json
{
  "session_metadata": {
    "date": "2026-05-27",
    "operation_name": "Brandeinsatz Übung Amstetten",
    "parties": [
      "Tank Leiben",
      "Florian Amstetten",
      "Einsatzleitung"
    ],
    "used_models": {
      "stt_model": "Whisper-Local-REST-Verbose",
      "llm_model": "qwen3.5:9b"
    },
    "total_transmissions": 1
  },
  "transmissions": [
    {
      "transmission_id": "4a1b2c3d-e4f5-6a7b-8c9d-0e1f2a3b4c5d",
      "source_file": "einsatz_audio_part1.wav",
      "timestamp_relative": {
        "start": 12.4,
        "end": 16.2
      },
      "timestamp_formatted": "00:02:04 - 00:02:08",
      "raw_text": "florian amstetten von tank leiben kommen",
      "refined_text": "Florian Amstetten von Tank Leiben, kommen.",
      "entities": {
        "sender": "Tank Leiben",
        "receiver": "Florian Amstetten"
      },
      "message_type": "Meldung",
      "priority": "NORMAL",
      "context_tags": ["Sprechwunsch"]
    }
  ]
}

```

### 12.2 PDF-Protokoll-Generierung (`ReportLab`)

Die Generierung des Dokuments `protokoll.pdf` erfolgt über die Bibliothek `reportlab`. Da es sich um ein offizielles Protokoll handelt, gelten strikte Formatierungsvorgaben:

* **Seitenlayout:** DIN A4 Hochformat, einheitlicher Seitenrand von `15mm` an allen Kanten.
* **Typografie:** Verwendung von Standard-Systemschriftarten (Helvetica / Helvetica-Bold). Schriftgrößen: Titel `22pt`, Sektions-Überschriften `14pt`, Fließtext `10pt` (`leading` `14pt`), Tabellenzellen der Funksprüche `9pt` (`leading` `12pt`).
* **Einsatzdaten (Header-Block):** Tabelle mit Datum, Einsatzbezeichnung, **Einsatzdauer** (`HH:MM:SS`, Beginn des ersten bis Ende des letzten Funkspruchs; Squelch-/Rauschsegmente ohne Rohtext zählen nicht — `exporter.operation_duration()`), **Beteiligte Einheiten** (untereinander, alphabetisch ohne Groß-/Kleinschreibung, Umlaute wie Grundlaut — `exporter.sorted_parties()`), STT-/LLM-Modell und Anzahl Funksprüche.
* **Funkspruch-Tabelle:** Chronologische Tabelle mit den Spalten **Zeit** (`HH:MM:SS`, Beginn), **Empfänger**, **Sender** und **Funkspruch** (korrigierter `refined_text`); Zeilen über `exporter.transmission_table_rows()`. Kopfzeile grau hinterlegt und auf Folgeseiten wiederholt (`repeatRows=1`), Zeilen abwechselnd hinterlegt, Text in den Zellen umbrochen. Funkverkehre sind durch eine Leerzeile getrennt (`exporter.conversation_blocks()`: neuer Block bei Wechsel der `session_id` in chronologischer Reihenfolge). Zeitstempel von Funksprüchen mit Priorität `MAYDAY`/`FLASH`/`SEHR_DRINGEND` werden farbig und fett hervorgehoben. Nachrichtentyp, Priorität und Tags werden nicht als Spalten ausgegeben (bleiben im JSON).
* **Fußzeile:** Unter der Tabelle „Erstellt am `TT.MM.JJJJ HH:MM` mit ARCTA `<Version>`" (Version aus `src/version.py`).

### 12.3 Evaluierungs-Export (`build_evaluation_export()`)

Zusätzlich zum Protokoll erzeugt das System in Phase 3 **pro Audiodatei** ein schlankes Evaluierungs-JSON zum Download. Es dient dem externen Qualitätsvergleich gegen gelabelte Ground-Truth-Daten (z. B. Word Error Rate).

* **Dateiname:** `<audio-stem>_<YYYYMMDD>_<HHMMSS>.json`.
* **Feld `text`:** Vollständiger, LLM-korrigierter Text aller Funksprüche der Datei.
* **Feld `text_raw`:** Reiner, unveränderter STT-Rohtext derselben Funksprüche.
* **Feld `user_context`:** Der vom Disponenten in Phase 1 im Browser eingegebene Vorab-Kontext.
* **Laufzeit/Kosten je Datei:** `stt_runtime_seconds` und `llm_runtime_seconds` (Wall-Clock-Summe der jeweiligen Aufrufe für diese Datei); `stt_cost_usd` und `llm_cost_usd`. Kosten sind nur im **Online-Modus** verfügbar (OpenRouter `usage.cost`); im lokalen Modus `0.0`, bei fehlender Angabe `null`. Diese Werte werden während der Verarbeitung in `session_metadata["file_stats"]` gesammelt.
* Leere Segmente und Squelch-/Rausch-Platzhalter (`raw_text` leer) werden in beiden Textfeldern übersprungen.

```json
{
  "audio": "Ausrückemeldung.wav",
  "text": "Florian Melk von Tank Leiben, kommen. Hier Florian Melk, kommen. ...",
  "text_raw": "florian melk von tank leiben kommen hier florian melk kommen ...",
  "user_context": "Verkehrsunfall A1, FF Amstetten und Leiben",
  "date": "2026-06-13",
  "created_at": "2026-06-13T11:00:23",
  "stt_model": "nvidia/parakeet-tdt-0.6b-v3",
  "llm_model": "deepseek/deepseek-v4-flash",
  "stt_runtime_seconds": 3.5,
  "llm_runtime_seconds": 12.0,
  "stt_cost_usd": 0.0002,
  "llm_cost_usd": 0.0011
}
```

**Markierungsfreiheit:** Der LLM-Prompt (Sektion 8) gibt `clean_text` ausschließlich als fertig korrigierten Text aus — **ohne** Inline-Korrektur-Markierungen. `exporter.strip_correction_markup()` existiert nur noch als defensives Netz, falls ein Modell dennoch Klammern liefert.

---

## 13. Robustheit, Fehlerbehandlung & Logging

Das System muss defensiv programmiert werden und darf bei Fehlern in Subsystemen niemals unkontrolliert abstürzen.

* **Zentrales Logging:** Alle Log-Ausgaben (Sicherheitsstufen INFO, WARNING, ERROR) müssen zeitgleich in die Standardausgabe (`stdout`) und in die Datei `work/errors.log` geschrieben werden. Jeder Eintrag benötigt einen ISO-8601-Zeitstempel.
* **LLM-Protokoll:** Jeder LLM-Request (alle Pipeline-Schritte und Versuche, auch fehlgeschlagene) wird mit vollständigem Prompt, Request-Parametern (ohne API-Key), LLM-Output und komplettem Response-Body in `work/llm_trace.log` geschrieben. Die Datei ist temporär: Sie wird beim Start jeder neuen Verarbeitung und beim Beenden eines Projekts gelöscht. Die Weboberfläche bietet dafür eine eigene Seite **„LLM-Protokoll"** (Seitennavigation), die das Protokoll nur lesend und strukturiert darstellt: Kennzahlen (Calls, Fehlschläge, Dauer, Kosten), Übersicht je Pipeline-Schritt, je Request Output/Prompt/Parameter/Response-Body, Filter nach Schritt und Fehlern sowie Download der Rohdatei.
* **STT-Ausfallsicherheit:** Schlägt der Aufruf des Whisper-REST-Endpoints fehl (z. B. Verbindungsabbruch oder temporäre Überlastung der GPU), muss der `stt_client.py` einen exponentiellen Backoff-Retry-Mechanismus ausführen (3 Versuche, Startverzögerung 2 Sekunden). Ist der Dienst dauerhaft offline, bricht die Pipeline ab und meldet dem Benutzer über ein Streamlit-Error-Widget das Infrastrukturproblem.
* **LLM-Ausfallsicherheit:** Bei Fehlern des Ollama-Dienstes greift das in Sektion 8 definierte Fallback-Verfahren (Rückfall auf Rohtext, Kennzeichnung als `"UNBEKANNT"`, Protokollierung im Logfile). Die UI muss den Benutzer mittels eines Warning-Banners darüber informieren, dass Segmente ohne semantische Veredelung dargestellt werden.
* **Dateivalidierung:** Ungültige, beschädigte oder nicht unterstützte Audiodateien müssen beim Upload abgefangen werden. Das System verweigert die Verarbeitung der fehlerhaften Datei, isoliert diese und zeigt eine verständliche Fehlermeldung an, führt die restlichen Dateien des Batches jedoch fort.

---

## 14. Datenschutz, Security & Bereinigung

Da BOS-Sprechfunk hochsensible Daten enthält, gelten kompromisslose Zero-Knowledge- und Datensparsamkeits-Prinzipien — im **lokalen Modus** unverletzlich, im **Online-Modus** unter Vorbehalt:

* **Lokaler Modus (Default, `mode: "local"`):** Es verlassen keine Daten die Maschine. Alle Modelle laufen lokal auf der Hardware des Host-Systems. Dies ist der vorgeschriebene Modus für sensitive Echtdaten.
* **Online-Modus (`mode: "online"`):** Wird der Online-Modus für STT bzw. LLM aktiviert, werden die jeweiligen Inhalte an OpenRouter übertragen:
  - **STT online:** Vorverarbeitete Audio-Segmente (Mono 16 kHz WAV, base64) → `openrouter.ai/api/v1/audio/transcriptions`.
  - **LLM online:** Roh-Transkripte + Ontologie + User-Kontext + Verlaufsfenster → `openrouter.ai/api/v1/chat/completions`.
  - Vor Aktivierung ist die Vereinbarkeit mit dem Schutzbedarf der jeweiligen BOS-Daten zu prüfen. **Empfehlung:** Für sensitive Echtdaten ausschließlich lokalen Modus verwenden; Online-Modus nur für Übungs-, Test- oder synthetische Daten.
* **Strikte Datenbereinigung:** Sobald der Benutzer in Phase 3 die Option **"Protokoll abschließen & Exportieren"** wählt und der Schreibvorgang von `output.json` und `protokoll.pdf` erfolgreich abgeschlossen wurde, muss das Backend eine automatische Bereinigungsroutine ausführen.
* **Aktion:** Alle temporär erzeugten Audio-Fragmente, Zwischenstufen der Konvertierung sowie VAD-Schnitte im Ordner `work/` müssen mittels sicherer OS-Befehle physisch und unwiderruflich vom Speichermedium gelöscht werden. Lediglich das finale JSON, das PDF, das `errors.log` und das `llm_trace.log` verbleiben im Dateisystem; letzteres wird bei der nächsten Verarbeitung bzw. beim Beenden des Projekts gelöscht. Gespeicherte Projekte unter `work/projects/` bleiben bis zum Beenden erhalten.

---

## 15. Test-Spezifikation (Qualitätssicherung via Pytest)

Für das Projekt ist eine automatisierte Testsuite auf Basis von `pytest` vorgeschrieben. Eine Testabdeckung von mindestens 80% des Backend-Codes ist Voraussetzung für eine erfolgreiche Verifikation.

### Testbereiche & Mocking-Vorgaben

1. **Audio-Testing (`tests/test_audio.py`):** Überprüfung der Konvertierungsfunktionen. Test-Audio-Files (Sinustöne als Minisamples) generieren und prüfen, ob Mono, 16 kHz und das korrekte dBFS-Level nach der Verarbeitung vorliegen.
2. **Schnittstellen-Mocking (`tests/test_pipeline.py`):** Da Whisper und Ollama externe, schwere lokale Dienste sind, müssen die Netzwerkanfragen an `http://127.0.0.1:8000/transcribe` und `http://localhost:11434/api/generate` innerhalb der Unittests mithilfe von `requests-mock` oder `unittest.mock` vollständig gemockt werden. Es sind deterministische Test-JSON-Antworten zu definieren, um die Hybrid-Segmentierungslogik und Regex-Muster isoliert zu prüfen. Die existierende Test-Suite ist gegen den **lokalen Modus** geschrieben (Default-Verifikation für `mode: "local"`). Bei einer config.yaml mit `mode: "online"` schlagen diese Tests fehl, da sie die lokalen URLs mocken — vor `pytest` muss der Modus dann temporär zurückgesetzt oder das Test-Setup um config-Override-Fixtures erweitert werden. Tests für den Online-Pfad gegen gemockte `openrouter.ai/api/v1/*`-Endpoints sind optional und können bei Bedarf ergänzt werden.
3. **Exporter-Validierung (`tests/test_exporter.py`):** Unit-Tests, die prüfen, ob der Exporter bei fehlerhaften Eingabedaten korrekte JSON-Strukturen aufbaut und ob die PDF-Generierung ohne Layout-Überschneidungen durchläuft.

---

## 16. Agenten-Entwicklungsregeln (Strikte Arbeitsanweisungen)

Der ausführende Coding-Agent/Klon muss sich ohne Ausnahme an folgende Verhaltensregeln halten:

1. **Inkrementelles Feature-Driven Development:** Es ist verboten, das gesamte Projekt in einem einzigen Durchlauf zu schreiben. Der Agent muss kompartimentiert vorgehen. Jedes Teilfeature (z. B. 1. Audio-Ingestion-Modul, 2. STT-Client, 3. Regex-Parser, etc.) wird isoliert implementiert.
2. **Strikter Test-Driven Git-Workflow:** - Vor der Implementierung eines Features wird die Struktur angelegt.
* Nach dem Schreiben des Codes des Teilfeatures **müssen** sofort die dazugehörigen `pytest`-Tests geschrieben und ausgeführt werden.
* Erst wenn alle Tests für dieses spezifische Feature fehlerfrei (`PASSED`) durchlaufen, schreibt der Agent einen Git-Commit mit einer standardisierten Nachricht (z. B. `feat: implement pydub audio normalization and silero-vad cutting`).


3. **Automatischer Rollback-Mechanismus:** Schlagen Tests nach einer Codemodifikation oder Refactoring fehl, hat der Agent maximal **zwei (2) aufeinanderfolgende Versuche**, den Bug eigenständig zu korrigieren. Misslingt die Korrektur beim zweiten Versuch, ist der Agent verpflichtet, mittels `git checkout -- .` bzw. `git reset --hard` auf den letzten stabilen Git-Commit zurückzuspringen, den eingeschlagenen Lösungsweg zu verwerfen und einen alternativen, architektonisch sichereren Ansatz zu wählen.