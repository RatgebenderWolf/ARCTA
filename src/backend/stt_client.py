"""
ARCTA - STT Client
REST-Schnittstelle zur Transkription. Unterstuetzt zwei Modi (config.yaml -> stt_service.mode):
  - "local":  lokale Whisper-Instanz (Verbose-Format mit Segment- und Word-Timestamps)
  - "online": OpenRouter Audio-Transcriptions-API (z.B. nvidia/parakeet-tdt-0.6b-v3)
Exponentieller Backoff bei Fehlern.
"""
import base64
import io
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import requests
import soundfile as sf
import yaml

logger = logging.getLogger("arcta.stt")

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _stt_cfg() -> dict:
    return _load_config().get("stt_service", {})


def _get_mode() -> str:
    # STT_MODE erlaubt einen Laufzeit-/Sitzungs-Override (Einstellungsseite) vor der Config.
    return str(os.getenv("STT_MODE", _stt_cfg().get("mode", "local"))).lower()


def _get_stt_url() -> str:
    return os.getenv(
        "STT_URL",
        _stt_cfg().get("endpoint", "http://127.0.0.1:8000/transcribe"),
    )


def _get_retry_attempts() -> int:
    return int(_stt_cfg().get("retry_attempts", 3))


def _get_timeout() -> int:
    return int(_stt_cfg().get("timeout_seconds", 120))


def _online_cfg() -> dict:
    return _stt_cfg().get("online", {}) or {}


def _get_online_endpoint() -> str:
    return _online_cfg().get("endpoint", "https://openrouter.ai/api/v1/audio/transcriptions")


def _get_online_model() -> str:
    return os.getenv(
        "STT_ONLINE_MODEL",
        _online_cfg().get("model", "nvidia/parakeet-tdt-0.6b-v3"),
    )


def _write_tempwav(audio: np.ndarray, sample_rate: int) -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    sf.write(tmp_path, audio.astype(np.float32), sample_rate, subtype="PCM_16")
    return tmp_path


def _normalize_response(data: dict, duration: float) -> dict:
    """Stellt sicher, dass die Response das verbose-Format mit 'segments' hat."""
    if "segments" not in data or not data["segments"]:
        data["segments"] = [{
            "id": 0,
            "start": 0.0,
            "end": duration,
            "text": data.get("text", ""),
            "words": [],
        }]
    return data


def _retry_call(fn: Callable[[int], Optional[dict]], max_retries: int, label: str) -> dict:
    """Generischer Retry-Loop mit exponentiellem Backoff (2s, 4s, ...)."""
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("%s attempt %d/%d", label, attempt, max_retries)
            result = fn(attempt)
            if result is not None:
                return result
        except requests.exceptions.RequestException as e:
            logger.warning("%s attempt %d failed: %s", label, attempt, e)
            if attempt == max_retries:
                raise RuntimeError(f"STT failed after {max_retries} attempts ({label})") from e
        if attempt < max_retries:
            time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"STT failed after {max_retries} attempts ({label})")


def _transcribe_local(tmp_path: str, duration: float) -> dict:
    url = _get_stt_url()
    timeout = _get_timeout()
    max_retries = _get_retry_attempts()

    def _attempt(_n: int) -> Optional[dict]:
        with open(tmp_path, "rb") as f:
            files = {"file": (os.path.basename(tmp_path), f, "audio/wav")}
            resp = requests.post(url, files=files, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                logger.info("STT (local) ok: %s", data.get("text", "")[:80])
                return _normalize_response(data, duration)
            logger.warning("STT (local) status %d: %s", resp.status_code, resp.text[:200])
            return None

    return _retry_call(_attempt, max_retries, "STT (local)")


def _transcribe_openrouter(tmp_path: str, duration: float) -> dict:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "STT (online) error: OPENROUTER_API_KEY ist nicht in der .env gesetzt. "
            "Setze den Key oder schalte stt_service.mode auf 'local'."
        )

    url = _get_online_endpoint()
    model = _get_online_model()
    cfg = _online_cfg()
    language = cfg.get("language", "de")
    timeout = _get_timeout()
    max_retries = _get_retry_attempts()

    with open(tmp_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("ascii")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://arcta.local",
        "X-Title": "ARCTA",
    }
    # OpenRouter erwartet input_audio={data,format}, NICHT das OpenAI-Style 'file'-Feld.
    payload = {
        "model": model,
        "input_audio": {"data": audio_b64, "format": "wav"},
    }
    if language:
        payload["language"] = language

    last_error: dict = {"status": None, "body": ""}

    def _attempt(_n: int) -> Optional[dict]:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            logger.info("STT (online %s) ok: %s", model, str(data.get("text", ""))[:80])
            return _normalize_response(data, duration)
        last_error["status"] = resp.status_code
        last_error["body"] = resp.text[:500]
        logger.warning("STT (online) status %d: %s", resp.status_code, resp.text[:500])
        # 4xx (außer 429) sind nicht durch Retry zu beheben — sofort abbrechen.
        if 400 <= resp.status_code < 500 and resp.status_code != 429:
            raise RuntimeError(
                f"STT (online) HTTP {resp.status_code}: {resp.text[:300]}"
            )
        return None

    try:
        return _retry_call(_attempt, max_retries, "STT (online)")
    except RuntimeError as e:
        # Letzten Server-Fehler in die Exception einbetten, damit views.py ihn loggt.
        if last_error["status"] is not None and "HTTP" not in str(e):
            raise RuntimeError(
                f"STT (online) failed: HTTP {last_error['status']} — {last_error['body']}"
            ) from e
        raise


def transcribe_audio(
    audio: np.ndarray,
    sample_rate: int = 16000,
    audio_duration: Optional[float] = None,
) -> dict:
    """POST audio to configured STT backend; returns verbose dict with 'text' and 'segments'."""
    mode = _get_mode()
    duration = audio_duration if audio_duration is not None else len(audio) / sample_rate
    tmp_path = _write_tempwav(audio, sample_rate)
    try:
        if mode == "online":
            return _transcribe_openrouter(tmp_path, duration)
        return _transcribe_local(tmp_path, duration)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def get_effective_model_name() -> str:
    if _get_mode() == "online":
        return _get_online_model()
    return "Whisper-Local-REST"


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

    # Kosten: nur im Online-Modus verfügbar (falls OpenRouter sie liefert);
    # lokaler Modus ist kostenfrei.
    if _get_mode() == "online":
        cost = (data.get("usage") or {}).get("cost")
    else:
        cost = 0.0

    return {
        "raw_text": data.get("text", ""),
        "segments": data.get("segments", []),
        "cost_usd": cost,
    }
