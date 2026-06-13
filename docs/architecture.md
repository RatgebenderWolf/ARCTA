# ARCTA - Architecture Documentation

## Übersicht
ARCTA (Automated Radio Communication Transcription & Analysis) ist ein lokales System
zur Transkription und Analyse von BOS-Sprechfunkverkehr. Standardmäßig laufen alle
KI-Komponenten lokal (Whisper REST + Ollama via CUDA); optional kann pro Service ein
Online-Modus über OpenRouter aktiviert werden.

## Systemkomponenten

### Backend (`src/backend/`)
- **audio_file.py:** Audio-Konvertierung (Mono, 16 kHz), Peak-Normalisierung (−20 dBFS),
  Silero-VAD-Segmentierung (ONNX/CUDA) mit Energy-VAD-Fallback
- **stt_client.py:** REST-Client für STT — lokal (Whisper) oder online (OpenRouter);
  normalisiert beide Antworten auf das Verbose-Schema (segments/words), exponentieller
  Backoff-Retry
- **llm_client.py:** REST-Client für LLM-Veredelung — lokal (Ollama) oder online
  (OpenRouter); gemeinsamer Prompt-Aufbau, JSON-Validierungs-/Korrektur-Loop,
  `UNBEKANNT`-Fallback, Regex-Segmentierung (`split_by_keywords()`)
- **exporter.py:** JSON-Export (`output.json`), PDF-Protokoll (ReportLab) und
  Evaluierungs-Export (ein JSON pro Audiodatei mit Roh- und korrigiertem Text)

### Frontend (Streamlit, `src/frontend/`)
- **main.py:** Zentrale Orchestrierung und State-Management (`st.session_state`)
- **views.py:** UI-Phasen (Ingestion, Validation inkl. Self-Healing, Export)
- **components.py:** Wiederverwendbare UI-Widgets (Transmission-Tabelle, Metadaten-Form)

## Datenfluss
```
Audio (Datei) → Vorverarbeitung/VAD → STT (Whisper/OpenRouter)
  → Regex-Segmentierung → LLM-Veredelung (Ollama/OpenRouter)
  → Human-in-the-Loop (Streamlit) → Export (JSON/PDF + Evaluierungs-JSON)
```

## Externe Dienste
| Modus | STT | LLM |
|-------|-----|-----|
| local (Default) | Whisper REST `http://127.0.0.1:8000/transcribe` | Ollama `http://localhost:11434/api/generate` |
| online (optional) | OpenRouter `…/audio/transcriptions` | OpenRouter `…/chat/completions` |

Der aktive Modus wird je Service in `config/config.yaml` (`stt_service.mode` /
`llm_service.mode`) gesetzt. Online-Modus benötigt `OPENROUTER_API_KEY` in `.env`.
