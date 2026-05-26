"""
ARCTA - Live Audio & VAD Segmentation
Mikrofon-Streaming (sounddevice), Voice Activity Detection (webrtcvad),
und dateibasierte VAD-Segmentierung.
"""
import logging
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import sounddevice as sd
import webrtcvad
import yaml

logger = logging.getLogger("arcta.audio_live")

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"

FRAME_DURATION_MS = 30
VAD_MODE = 1


def _load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_silence_timeout_seconds() -> float:
    cfg = _load_config()
    return float(cfg.get("vad", {}).get("silence_timeout_seconds", 10))


def _get_sample_rate() -> int:
    cfg = _load_config()
    return int(cfg.get("vad", {}).get("sample_rate", 16000))


@dataclass
class AudioSegment:
    audio: np.ndarray
    sample_rate: int
    start_time: float
    end_time: float


def _frame_generator(audio: np.ndarray, sample_rate: int, frame_duration_ms: int = 30):
    frame_size = int(sample_rate * frame_duration_ms / 1000)
    offset = 0
    while offset + frame_size <= len(audio):
        yield audio[offset : offset + frame_size]
        offset += frame_size


def _float_to_pcm16(frame: np.ndarray) -> bytes:
    clipped = np.clip(frame, -1.0, 1.0)
    return (clipped * 32767).astype(np.int16).tobytes()


def segment_audio(
    audio: np.ndarray,
    sample_rate: int = 16000,
    silence_timeout_seconds: Optional[float] = None,
) -> List[AudioSegment]:
    if silence_timeout_seconds is None:
        silence_timeout_seconds = _get_silence_timeout_seconds()

    frame_size = int(sample_rate * FRAME_DURATION_MS / 1000)
    silence_frames = int(silence_timeout_seconds * 1000 / FRAME_DURATION_MS)

    vad = webrtcvad.Vad(VAD_MODE)
    segments: List[AudioSegment] = []
    speech_buffer: List[np.ndarray] = []
    speech_start_idx: Optional[int] = None
    silence_count = 0
    in_speech = False

    for idx, frame in enumerate(_frame_generator(audio, sample_rate, FRAME_DURATION_MS)):
        pcm = _float_to_pcm16(frame)
        try:
            is_speech = vad.is_speech(pcm, sample_rate)
        except Exception:
            is_speech = False

        if is_speech:
            if not in_speech:
                in_speech = True
                speech_buffer = [frame]
                speech_start_idx = idx
            else:
                speech_buffer.append(frame)
            silence_count = 0
        else:
            if in_speech:
                silence_count += 1
                speech_buffer.append(frame)
                if silence_count >= silence_frames:
                    full_audio = np.concatenate(speech_buffer)
                    seg = AudioSegment(
                        audio=full_audio.astype(np.float32),
                        sample_rate=sample_rate,
                        start_time=speech_start_idx * FRAME_DURATION_MS / 1000.0,
                        end_time=(idx + 1) * FRAME_DURATION_MS / 1000.0,
                    )
                    segments.append(seg)
                    in_speech = False
                    speech_buffer = []
                    speech_start_idx = None
                    silence_count = 0

    if in_speech and speech_buffer:
        full_audio = np.concatenate(speech_buffer)
        total_frames = int(len(audio) / frame_size)
        seg = AudioSegment(
            audio=full_audio.astype(np.float32),
            sample_rate=sample_rate,
            start_time=speech_start_idx * FRAME_DURATION_MS / 1000.0,
            end_time=total_frames * FRAME_DURATION_MS / 1000.0,
        )
        segments.append(seg)

    return segments


def segment_file(file_path: str, silence_timeout_seconds: Optional[float] = None) -> List[AudioSegment]:
    from src.backend.audio_file import preprocess_audio

    audio = preprocess_audio(file_path)
    sr = _get_sample_rate()
    return segment_audio(audio, sr, silence_timeout_seconds)
