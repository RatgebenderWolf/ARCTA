"""
ARCTA - Audio File Processing
Konvertierung (pydub/ffmpeg), Mono, Resampling, Peak-Normalisierung (-20 dBFS)
und Silero-VAD-Segmentierung für hochgeladene Dateien.
"""
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
import yaml
from pydub import AudioSegment as PydubAudio
from scipy.signal import butter, sosfilt

logger = logging.getLogger("arcta.audio_file")

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"
SUPPORTED_FORMATS = {".wav", ".opus", ".mp3", ".flac"}

_silero_model = None
_silero_get_ts = None


@dataclass
class AudioChunk:
    audio: np.ndarray
    sample_rate: int
    start_time: float
    end_time: float


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_target_sample_rate() -> int:
    return int(_load_config().get("audio_processing", {}).get("target_sample_rate", 16000))


def _get_normalization_dbfs() -> float:
    return float(_load_config().get("audio_processing", {}).get("normalization_dbfs", -20.0))


def load_audio(file_path: str) -> tuple[np.ndarray, int]:
    ext = Path(file_path).suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {ext}. Supported: {SUPPORTED_FORMATS}")

    seg = PydubAudio.from_file(file_path)
    samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
    if seg.channels > 1:
        samples = samples.reshape((-1, seg.channels))
    samples /= float(1 << (8 * seg.sample_width - 1))
    return samples, seg.frame_rate


def convert_to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float32)
    return np.mean(audio, axis=-1).astype(np.float32)


def resample_16khz(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    target_sr = _get_target_sample_rate()
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    seg = PydubAudio(pcm.tobytes(), frame_rate=orig_sr, sample_width=2, channels=1)
    seg = seg.set_frame_rate(target_sr)
    return np.array(seg.get_array_of_samples(), dtype=np.float32) / 32768.0


def normalize_peak(audio: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    peak = np.max(np.abs(audio))
    if peak < 1e-9:
        return audio.astype(np.float32)
    target_amplitude = 10.0 ** (target_dbfs / 20.0)
    return (audio * (target_amplitude / peak)).astype(np.float32)


def normalize_rms(audio: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 1e-9:
        return audio.astype(np.float32)
    target_rms = 10.0 ** (target_dbfs / 20.0)
    scaled = audio * (target_rms / rms)
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def bandpass_radio(audio: np.ndarray, sample_rate: int,
                   low_hz: float = 300.0, high_hz: float = 3400.0) -> np.ndarray:
    """4th-order Butterworth bandpass für BOS-Funkaufnahmen (300–3400 Hz)."""
    nyq = sample_rate / 2.0
    sos = butter(4, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def _load_silero():
    global _silero_model, _silero_get_ts
    if _silero_model is None:
        from silero_vad import load_silero_vad, get_speech_timestamps
        _silero_model = load_silero_vad()
        _silero_get_ts = get_speech_timestamps
    return _silero_model, _silero_get_ts


def segment_audio(
    audio: np.ndarray,
    sample_rate: int = 16000,
    silence_timeout_seconds: Optional[float] = None,
) -> List[AudioChunk]:
    cfg = _load_config()
    if silence_timeout_seconds is not None:
        vad_silence_ms = int(silence_timeout_seconds * 1000)
    else:
        vad_silence_ms = int(cfg.get("audio_processing", {}).get("vad_silence_ms", 800))

    min_speech_ms = int(cfg.get("audio_processing", {}).get("vad_min_speech_ms", 1500))

    try:
        import torch
        model, get_speech_timestamps = _load_silero()
        wav = torch.FloatTensor(audio)
        speech_ts = get_speech_timestamps(
            wav,
            model,
            sampling_rate=sample_rate,
            min_silence_duration_ms=vad_silence_ms,
            min_speech_duration_ms=min_speech_ms,
            return_seconds=False,
        )
        chunks = []
        for ts in speech_ts:
            s, e = ts["start"], ts["end"]
            chunks.append(AudioChunk(
                audio=audio[s:e].astype(np.float32),
                sample_rate=sample_rate,
                start_time=s / sample_rate,
                end_time=e / sample_rate,
            ))
        return chunks if chunks else [AudioChunk(audio=audio.astype(np.float32), sample_rate=sample_rate, start_time=0.0, end_time=len(audio) / sample_rate)]
    except Exception as e:
        logger.warning("Silero-VAD unavailable (%s), using energy-based fallback.", e)
        return _energy_vad(audio, sample_rate, vad_silence_ms)


def _energy_vad(
    audio: np.ndarray,
    sample_rate: int,
    vad_silence_ms: float,
) -> List[AudioChunk]:
    frame_ms = 30
    frame_size = int(sample_rate * frame_ms / 1000)
    silence_frames = max(1, int(vad_silence_ms / frame_ms))
    threshold = 0.01

    chunks: List[AudioChunk] = []
    speech_buf: List[np.ndarray] = []
    speech_start: Optional[int] = None
    silence_count = 0
    in_speech = False

    for idx in range(0, len(audio) - frame_size + 1, frame_size):
        frame = audio[idx : idx + frame_size]
        is_speech = float(np.sqrt(np.mean(frame ** 2))) > threshold

        if is_speech:
            if not in_speech:
                in_speech = True
                speech_buf = [frame]
                speech_start = idx
            else:
                speech_buf.append(frame)
            silence_count = 0
        elif in_speech:
            silence_count += 1
            speech_buf.append(frame)
            if silence_count >= silence_frames:
                full = np.concatenate(speech_buf).astype(np.float32)
                end_idx = idx + frame_size
                chunks.append(AudioChunk(
                    audio=full,
                    sample_rate=sample_rate,
                    start_time=speech_start / sample_rate,
                    end_time=end_idx / sample_rate,
                ))
                in_speech = False
                speech_buf = []
                speech_start = None
                silence_count = 0

    if in_speech and speech_buf:
        chunks.append(AudioChunk(
            audio=np.concatenate(speech_buf).astype(np.float32),
            sample_rate=sample_rate,
            start_time=speech_start / sample_rate,
            end_time=len(audio) / sample_rate,
        ))

    return chunks if chunks else [AudioChunk(audio=audio.astype(np.float32), sample_rate=sample_rate, start_time=0.0, end_time=len(audio) / sample_rate)]


def segment_file(file_path: str, silence_timeout_seconds: Optional[float] = None) -> List[AudioChunk]:
    audio = preprocess_audio(file_path)
    return segment_audio(audio, _get_target_sample_rate(), silence_timeout_seconds)


def preprocess_audio(file_path: str, target_dbfs: Optional[float] = None) -> np.ndarray:
    if target_dbfs is None:
        target_dbfs = _get_normalization_dbfs()

    cfg = _load_config()
    radio_mode = bool(cfg.get("audio_processing", {}).get("radio_preprocessing", False))

    logger.info("Loading: %s", file_path)
    audio, orig_sr = load_audio(file_path)

    audio = convert_to_mono(audio)
    logger.info("Mono: shape=%s", audio.shape)

    audio = resample_16khz(audio, orig_sr)
    sr = _get_target_sample_rate()
    logger.info("Resampled to %d Hz", sr)

    if radio_mode:
        audio = bandpass_radio(audio, sr)
        logger.info("Bandpass 300-3400 Hz applied")
        audio = normalize_rms(audio, target_dbfs)
        logger.info("RMS-normalized to %.1f dBFS", target_dbfs)
    else:
        audio = normalize_peak(audio, target_dbfs)
        logger.info("Peak-normalized to %.1f dBFS", target_dbfs)

    return audio


def save_temp_wav(audio: np.ndarray, sample_rate: int, output_path: str) -> str:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    sf.write(output_path, audio, sample_rate, subtype="PCM_16")
    return output_path
