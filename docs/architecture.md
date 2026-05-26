# ARCTA - Architecture Documentation

## Übersicht
ARCTA (Automated Radio Communication Transcription & Analysis) ist ein lokales System zur Analyse von Sprechfunkverkehr.

## Systemkomponenten

### Backend
- **audio_file.py:** Audio-Dateikonvertierung, Normalisierung, Resampling
- **audio_live.py:** Mikrofon-Streaming mit VAD-basierter Segmentierung
- **stt_client.py:** REST-Client zur lokalen Whisper-Instanz
- **llm_client.py:** REST-Client zu Ollama mit Prompt-Injektion
- **exporter.py:** JSON- und PDF-Export (ReportLab)

### Frontend (Streamlit)
- **main.py:** Zentrale Orchestrierung und State-Management
- **views.py:** UI-Phasen (Ingestion, Validation, Export)
- **components.py:** Wiederverwendbare UI-Widgets

## Datenfluss
```
Audio (Datei/Live) → VAD/Segmentierung → STT (Whisper) → LLM (Ollama) → Export (JSON/PDF)
```

## Externe Dienste
- Whisper REST-Dienst: http://127.0.0.1:8000
- Ollama REST-Dienst: http://localhost:11434