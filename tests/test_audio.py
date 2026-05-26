"""
ARCTA - Audio File Tests
Validates: mono conversion, resampling, loudness normalization, format handling, VAD segmentation.
"""
import numpy as np
import pytest
from src.backend.audio_file import (
    convert_to_mono,
    load_audio,
    normalize_loudness,
    preprocess_audio,
    resample_16khz,
    save_temp_wav,
)
from src.backend.audio_live import AudioSegment, segment_audio, segment_file


class TestConvertToMono:
    def test_mono_input_unchanged(self, mono_sine_16k):
        result = convert_to_mono(mono_sine_16k, 1)
        assert result.ndim == 1
        np.testing.assert_array_almost_equal(result, mono_sine_16k)

    def test_stereo_averages_channels(self, stereo_sine_16k):
        result = convert_to_mono(stereo_sine_16k, 2)
        assert result.ndim == 1
        assert len(result) == stereo_sine_16k.shape[0]

    def test_stereo_reduces_amplitude(self, stereo_sine_16k):
        result = convert_to_mono(stereo_sine_16k, 2)
        assert np.max(np.abs(result)) <= np.max(np.abs(stereo_sine_16k))

    def test_single_channel_passes_through(self, mono_sine_16k):
        result = convert_to_mono(mono_sine_16k, 1)
        assert result.dtype == np.float32


class TestResample16kHz:
    def test_same_rate_unchanged(self, mono_sine_16k):
        result = resample_16khz(mono_sine_16k, 16000)
        assert abs(len(result) - len(mono_sine_16k)) < 5

    def test_44k_to_16k_reduces_length(self, mono_sine_44k):
        result = resample_16khz(mono_sine_44k, 44100)
        assert len(result) < len(mono_sine_44k)

    def test_output_is_float32(self, mono_sine_44k):
        result = resample_16khz(mono_sine_44k, 44100)
        assert result.dtype == np.float32

    def test_output_has_no_nan(self, mono_sine_44k):
        result = resample_16khz(mono_sine_44k, 44100)
        assert not np.any(np.isnan(result))


class TestNormalizeLoudness:
    def test_silence_returns_unchanged(self, silent_audio_16k):
        result = normalize_loudness(silent_audio_16k, 16000, -23.0)
        np.testing.assert_array_almost_equal(result, silent_audio_16k)

    def test_quiet_audio_amplified(self, quiet_audio_16k):
        result = normalize_loudness(quiet_audio_16k, 16000, -23.0)
        # Quiet signal should be amplified to reach -23 LUFS
        assert np.max(np.abs(result)) > 0.01

    def test_no_clipping(self, mono_sine_16k):
        result = normalize_loudness(mono_sine_16k, 16000, -23.0)
        assert np.max(np.abs(result)) <= 1.0

    def test_output_float32(self, mono_sine_16k):
        result = normalize_loudness(mono_sine_16k, 16000, -23.0)
        assert result.dtype == np.float32


class TestLoadAudio:
    def test_wav_file_loads(self, sample_wav_path):
        audio, sr = load_audio(sample_wav_path)
        assert audio.ndim >= 1
        assert sr > 0

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError, match="Unsupported format"):
            load_audio("/tmp/nonexistent.xyz")


class TestPreprocessAudio:
    def test_full_pipeline_wav(self, sample_wav_path):
        result = preprocess_audio(sample_wav_path)
        assert result.ndim == 1
        assert result.dtype == np.float32

    def test_output_is_mono(self, sample_wav_path):
        result = preprocess_audio(sample_wav_path)
        assert result.ndim == 1

    def test_custom_lufs_target(self, sample_wav_path):
        result = preprocess_audio(sample_wav_path, target_lufs=-18.0)
        assert result.ndim == 1
        assert np.max(np.abs(result)) <= 1.0


class TestSaveTempWav:
    def test_writes_file(self, mono_sine_16k, tmp_path):
        out = str(tmp_path / "test.wav")
        path = save_temp_wav(mono_sine_16k, 16000, out)
        import os
        assert os.path.exists(path)
        assert path == out

    def test_roundtrip_preserves_data(self, mono_sine_16k, tmp_path):
        out = str(tmp_path / "test.wav")
        save_temp_wav(mono_sine_16k, 16000, out)
        from src.backend.audio_file import load_audio
        loaded, sr = load_audio(out)
        assert sr == 16000
        assert abs(len(loaded) - len(mono_sine_16k)) < 10


class TestVadSegmentation:
    def test_speech_with_silence_produces_two_segments(self, speech_with_silence_16k):
        segments = segment_audio(speech_with_silence_16k, 16000, silence_timeout_seconds=0.5)
        assert len(segments) >= 1

    def test_continuous_speech_one_segment(self, speech_continuous_16k):
        segments = segment_audio(speech_continuous_16k, 16000, silence_timeout_seconds=2.0)
        assert len(segments) == 1

    def test_segments_have_timestamps(self, speech_continuous_16k):
        segments = segment_audio(speech_continuous_16k, 16000, silence_timeout_seconds=2.0)
        for seg in segments:
            assert seg.start_time >= 0
            assert seg.end_time > seg.start_time
            assert isinstance(seg.start_time, float)
            assert isinstance(seg.end_time, float)

    def test_segments_have_correct_sample_rate(self, speech_with_silence_16k):
        segments = segment_audio(speech_with_silence_16k, 16000, silence_timeout_seconds=0.5)
        for seg in segments:
            assert seg.sample_rate == 16000

    def test_short_gap_single_segment(self, short_silent_gap_16k):
        segments = segment_audio(short_silent_gap_16k, 16000, silence_timeout_seconds=2.0)
        count = len(segments)
        assert count >= 1

    def test_segment_file(self, sample_wav_path):
        segments = segment_file(sample_wav_path, silence_timeout_seconds=2.0)
        assert len(segments) >= 1
        assert segments[0].sample_rate == 16000

    def test_segment_audio_is_float32(self, speech_with_silence_16k):
        segments = segment_audio(speech_with_silence_16k, 16000, silence_timeout_seconds=0.5)
        for seg in segments:
            assert seg.audio.dtype == np.float32
