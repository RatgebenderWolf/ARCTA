"""
ARCTA - Pytest Fixtures
Shared test utilities and fixtures.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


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
