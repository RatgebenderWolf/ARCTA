"""
ARCTA - STT Client
REST-Schnittstelle zur lokalen Whisper-Instanz.
"""
import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import soundfile as sf
import yaml

logger = logging.getLogger("arcta.stt")

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"


def _load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_stt_url() -> str:
    cfg = _load_config()
    url = os.getenv("STT_URL", cfg.get("services", {}).get("stt_url", "http://127.0.0.1:8000/transcribe"))
    return url


def _get_max_retries() -> int:
    cfg = _load_config()
    return int(cfg.get("audio", {}).get("max_retries", 3))


def _get_timeout() -> int:
    cfg = _load_config()
    return int(cfg.get("audio", {}).get("request_timeout", 300))


def transcribe_audio(audio: np.ndarray, sample_rate: int = 16000) -> str:
    url = _get_stt_url()
    max_retries = _get_max_retries()
    timeout = _get_timeout()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        sf.write(tmp_path, audio.astype(np.float32), sample_rate, subtype="PCM_16")
        for attempt in range(1, max_retries + 1):
            try:
                with open(tmp_path, "rb") as f:
                    files = {"file": (os.path.basename(tmp_path), f, "audio/wav")}
                    logger.info("STT request attempt %d/%d", attempt, max_retries)
                    response = requests.post(url, files=files, timeout=timeout)
                    if response.status_code == 200:
                        data = response.json()
                        text = data.get("text", "")
                        logger.info("STT response: %s", text[:80])
                        return text
                    else:
                        logger.warning("STT returned status %d: %s", response.status_code, response.text)
            except requests.exceptions.RequestException as e:
                logger.warning("STT attempt %d failed: %s", attempt, e)
                if attempt == max_retries:
                    raise RuntimeError(f"STT failed after {max_retries} attempts") from e
        raise RuntimeError(f"STT failed after {max_retries} attempts")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def transcribe_segment(audio: np.ndarray, sample_rate: int = 16000) -> dict:
    raw_text = transcribe_audio(audio, sample_rate)
    return {"raw_text": raw_text}