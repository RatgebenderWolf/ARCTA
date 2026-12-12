"""
ARCTA - Pytest Fixtures
Shared test utilities and fixtures.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

TEST_CONFIG = Path(__file__).resolve().parent / "config_test.yaml"


@pytest.fixture(autouse=True)
def use_test_config(monkeypatch):
    """Patcht CONFIG_PATH in allen Backend-Modulen auf config_test.yaml.

    Dadurch laufen Tests immer mit mode=local und stabilen Einstellungen,
    unabhaengig davon, was in config/config.yaml steht.
    """
    import backend.stt_client
    import backend.llm_client
    import backend.audio_file
    monkeypatch.setattr(backend.stt_client, "CONFIG_PATH", TEST_CONFIG)
    monkeypatch.setattr(backend.llm_client, "CONFIG_PATH", TEST_CONFIG)
    monkeypatch.setattr(backend.audio_file, "CONFIG_PATH", TEST_CONFIG)


@pytest.fixture(autouse=True)
def llm_trace_path(monkeypatch, tmp_path):
    """Leitet das LLM-Protokoll in ein Temp-Verzeichnis um (nicht work/)."""
    import backend.llm_client
    path = tmp_path / "llm_trace.log"
    monkeypatch.setattr(backend.llm_client, "LLM_TRACE_PATH", path)
    return path


@pytest.fixture
def sample_rate_16k():
    return 16000


@pytest.fixture
def sample_rate_44k():
    return 44100


@pytest.fixture
def mono_sine_16k(sample_rate_16k):
    """1 second 440 Hz mono sine at 16 kHz."""
    duration = 1.0
    t = np.linspace(0, duration, int(sample_rate_16k * duration), endpoint=False)
    audio = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
    return audio


@pytest.fixture
def stereo_sine_16k(sample_rate_16k):
    """1 second 440 Hz stereo sine at 16 kHz."""
    duration = 1.0
    n = int(sample_rate_16k * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    left = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
    right = (np.sin(2 * np.pi * 550 * t) * 0.3).astype(np.float32)
    return np.column_stack([left, right])


@pytest.fixture
def mono_sine_44k(sample_rate_44k):
    """1 second 440 Hz mono sine at 44.1 kHz."""
    duration = 1.0
    t = np.linspace(0, duration, int(sample_rate_44k * duration), endpoint=False)
    audio = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
    return audio


@pytest.fixture
def silent_audio_16k(sample_rate_16k):
    """1 second silence at 16 kHz."""
    return np.zeros(int(sample_rate_16k * 1.0), dtype=np.float32)


@pytest.fixture
def quiet_audio_16k(sample_rate_16k):
    """Very quiet audio (-40 dB)."""
    duration = 1.0
    t = np.linspace(0, duration, int(sample_rate_16k * duration), endpoint=False)
    audio = (np.sin(2 * np.pi * 440 * t) * 0.01).astype(np.float32)
    return audio


@pytest.fixture
def fixtures_dir():
    d = Path(__file__).parent / "fixtures"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def sample_wav_path(fixtures_dir, mono_sine_16k, sample_rate_16k):
    """Write a test WAV file."""
    import soundfile as sf
    path = str(fixtures_dir / "test_sine_16k.wav")
    sf.write(path, mono_sine_16k, sample_rate_16k, subtype="PCM_16")
    return path


@pytest.fixture
def speech_with_silence_16k(sample_rate_16k):
    """3s audio: 1s speech, 1s silence, 1s speech at 16 kHz."""
    sr = sample_rate_16k
    speech = (np.sin(2 * np.pi * 440 * np.linspace(0, 1, sr, endpoint=False)) * 0.5).astype(np.float32)
    silence = np.zeros(sr, dtype=np.float32)
    return np.concatenate([speech, silence, speech])


@pytest.fixture
def speech_continuous_16k(sample_rate_16k):
    """2s continuous speech at 16 kHz."""
    sr = sample_rate_16k
    t = np.linspace(0, 2, sr * 2, endpoint=False)
    freq = 300 + 200 * np.sin(2 * np.pi * 2 * t)
    return (np.sin(2 * np.pi * freq.cumsum() / sr) * 0.5).astype(np.float32)


@pytest.fixture
def short_silent_gap_16k(sample_rate_16k):
    """1.5s speech, 0.5s silence, 1.5s speech."""
    sr = sample_rate_16k
    speech1 = (np.sin(2 * np.pi * 440 * np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)) * 0.5).astype(np.float32)
    silence = np.zeros(int(sr * 0.5), dtype=np.float32)
    speech2 = (np.sin(2 * np.pi * 550 * np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)) * 0.5).astype(np.float32)
    return np.concatenate([speech1, silence, speech2])


@pytest.fixture(autouse=True)
def projects_dir(monkeypatch, tmp_path):
    """Leitet den Projekt-Speicher in ein Temp-Verzeichnis um (nicht work/projects)."""
    import backend.project_store
    path = tmp_path / "projects"
    monkeypatch.setattr(backend.project_store, "PROJECTS_DIR", path)
    return path
