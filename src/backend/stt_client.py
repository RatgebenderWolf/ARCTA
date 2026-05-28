"""
ARCTA - STT Client
REST-Schnittstelle zur lokalen Whisper-Instanz (Verbose-Format mit Segment- und Word-Timestamps).
Exponentieller Backoff bei Fehlern.
"""
import io
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import soundfile as sf
import yaml

logger = logging.getLogger("arcta.stt")

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_stt_url() -> str:
    cfg = _load_config()
    return os.getenv(
        "STT_URL",
        cfg.get("stt_service", {}).get("endpoint", "http://127.0.0.1:8000/transcribe"),
    )


def _get_retry_attempts() -> int:
    return int(_load_config().get("stt_service", {}).get("retry_attempts", 3))


def _get_timeout() -> int:
    return int(_load_config().get("stt_service", {}).get("timeout_seconds", 120))


def transcribe_audio(
    audio: np.ndarray,
    sample_rate: int = 16000,
    audio_duration: Optional[float] = None,
) -> dict:
    """POST audio to Whisper REST; returns verbose dict with 'text' and 'segments'."""
    url = _get_stt_url()
    max_retries = _get_retry_attempts()
    timeout = _get_timeout()
    duration = audio_duration if audio_duration is not None else len(audio) / sample_rate

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        sf.write(tmp_path, audio.astype(np.float32), sample_rate, subtype="PCM_16")
        for attempt in range(1, max_retries + 1):
            try:
                with open(tmp_path, "rb") as f:
                    files = {"file": (os.path.basename(tmp_path), f, "audio/wav")}
                    logger.info("STT attempt %d/%d", attempt, max_retries)
                    resp = requests.post(url, files=files, timeout=timeout)
                    if resp.status_code == 200:
                        data = resp.json()
                        # Ensure verbose format with segments
                        if "segments" not in data:
                            data["segments"] = [{
                                "id": 0,
                                "start": 0.0,
                                "end": duration,
                                "text": data.get("text", ""),
                                "words": [],
                            }]
                        logger.info("STT ok: %s", data.get("text", "")[:80])
                        return data
                    logger.warning("STT status %d: %s", resp.status_code, resp.text[:200])
            except requests.exceptions.RequestException as e:
                logger.warning("STT attempt %d failed: %s", attempt, e)
                if attempt == max_retries:
                    raise RuntimeError(f"STT failed after {max_retries} attempts") from e
            # Exponential backoff: 2s, 4s, ...
            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))
        raise RuntimeError(f"STT failed after {max_retries} attempts")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def transcribe_segment(
    audio: np.ndarray,
    sample_rate: int = 16000,
    offset_seconds: float = 0.0,
) -> dict:
    """Transcribe a single audio chunk; returns dict with 'raw_text' and 'segments'."""
    duration = len(audio) / sample_rate
    data = transcribe_audio(audio, sample_rate, audio_duration=duration)

    # Adjust segment timestamps by global offset
    for seg in data.get("segments", []):
        seg["start"] = round(seg["start"] + offset_seconds, 3)
        seg["end"] = round(seg["end"] + offset_seconds, 3)
        for word in seg.get("words", []):
            word["start"] = round(word["start"] + offset_seconds, 3)
            word["end"] = round(word["end"] + offset_seconds, 3)

    return {
        "raw_text": data.get("text", ""),
        "segments": data.get("segments", []),
    }
