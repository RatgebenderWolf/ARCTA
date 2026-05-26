"""
ARCTA - Audio File Processing
Konvertierung, Mono, Resampling, Normalisierung für hochgeladene Dateien.
"""
import logging
import os
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import yaml
from pydub import AudioSegment

logger = logging.getLogger("arcta.audio_file")

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"
SUPPORTED_FORMATS = {".wav", ".opus", ".mp3", ".flac"}


def _load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_target_sample_rate() -> int:
    cfg = _load_config()
    return cfg.get("audio", {}).get("target_sample_rate", 16000)


def _get_target_lufs() -> float:
    cfg = _load_config()
    return cfg.get("audio", {}).get("target_lufs", -23.0)


def load_audio(file_path: str) -> tuple[np.ndarray, int]:
    ext = Path(file_path).suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {ext}. Supported: {SUPPORTED_FORMATS}")

    if ext == ".wav":
        try:
            audio, sr = librosa.load(file_path, sr=None, mono=False)
            return audio.astype(np.float32), sr
        except Exception:
            pass

    segment = AudioSegment.from_file(file_path)
    samples = np.array(segment.get_array_of_samples(), dtype=np.float32)
    if segment.channels > 1:
        samples = samples.reshape((-1, segment.channels))
    samples /= np.iinfo(np.int16).max if segment.sample_width == 2 else 1.0
    return samples, segment.frame_rate


def convert_to_mono(audio: np.ndarray, orig_channels: int) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float32)
    if orig_channels == 1:
        return audio.astype(np.float32)
    return np.mean(audio, axis=0 if audio.ndim == 2 and audio.shape[0] == orig_channels else -1).astype(np.float32)


def resample_16khz(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    target_sr = _get_target_sample_rate()
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    return librosa.resample(audio.astype(np.float64), orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def normalize_loudness(audio: np.ndarray, sample_rate: int, target_lufs: float = -23.0) -> np.ndarray:
    meter = pyln.Meter(sample_rate)
    current_loudness = meter.integrated_loudness(audio)
    if np.isinf(current_loudness) or np.isnan(current_loudness) or current_loudness < -70:
        return audio
    normalized = pyln.normalize.loudness(audio, current_loudness, target_lufs)
    peak = np.max(np.abs(normalized))
    if peak > 1.0:
        normalized /= peak
    return normalized.astype(np.float32)


def preprocess_audio(file_path: str, target_lufs: Optional[float] = None) -> np.ndarray:
    if target_lufs is None:
        target_lufs = _get_target_lufs()

    logger.info("Loading: %s", file_path)
    audio, orig_sr = load_audio(file_path)

    channels = 1 if audio.ndim == 1 else audio.shape[-1] if audio.ndim == 2 else 1
    logger.info("Original: sr=%d, channels=%d, shape=%s", orig_sr, channels, audio.shape)

    audio = convert_to_mono(audio, channels)
    logger.info("Converted to mono: shape=%s", audio.shape)

    audio = resample_16khz(audio, orig_sr)
    target_sr = _get_target_sample_rate()
    logger.info("Resampled to %d Hz", target_sr)

    audio = normalize_loudness(audio, target_sr, target_lufs)
    logger.info("Normalized to %.1f LUFS", target_lufs)

    return audio


def save_temp_wav(audio: np.ndarray, sample_rate: int, output_path: str) -> str:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    sf.write(output_path, audio, sample_rate, subtype="PCM_16")
    return output_path
