"""Unit tests for `meetki.audio`."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from meetki.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    FFmpegNotFoundError,
    WavSliceReader,
    convert_to_wav_16k_mono,
    ensure_ffmpeg,
    get_audio_duration,
    normalized_audio,
    read_wav_slice,
)


def _create_synthetic_m4a(tmp_path: Path, duration_sec: float = 2.0) -> Path:
    """Create a synthetic stereo 44.1 kHz `.m4a` file using ffmpeg."""
    ffmpeg, _ = ensure_ffmpeg()
    out_path = tmp_path / "sample.m4a"
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=44100:duration={duration_sec}",
        "-ac",
        "2",
        "-c:a",
        "aac",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path


def test_ensure_ffmpeg_succeeds() -> None:
    ffmpeg, ffprobe = ensure_ffmpeg()
    assert Path(ffmpeg).is_file()
    assert Path(ffprobe).is_file()


def test_ensure_ffmpeg_missing_raises_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetki.audio.shutil.which", lambda _name: None)
    with pytest.raises(FFmpegNotFoundError, match="brew install ffmpeg"):
        ensure_ffmpeg()


def test_get_audio_duration_and_convert_m4a(tmp_path: Path) -> None:
    m4a_path = _create_synthetic_m4a(tmp_path, duration_sec=2.5)
    duration = get_audio_duration(m4a_path)
    assert duration == pytest.approx(2.5, abs=0.15)

    wav_path = convert_to_wav_16k_mono(m4a_path, tmp_path / "out.wav")
    assert wav_path.is_file()
    info = sf.info(str(wav_path))
    assert info.samplerate == TARGET_SAMPLE_RATE
    assert info.channels == TARGET_CHANNELS
    assert info.subtype == "PCM_16"
    assert info.duration == pytest.approx(duration, abs=0.1)


def test_get_audio_duration_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_audio_duration(tmp_path / "does_not_exist.m4a")


def test_normalized_audio_cleans_up_on_success_and_error(tmp_path: Path) -> None:
    m4a_path = _create_synthetic_m4a(tmp_path, duration_sec=1.0)

    with normalized_audio(m4a_path) as wav_path:
        assert wav_path.is_file()
        temp_dir = wav_path.parent
        assert sf.info(str(wav_path)).samplerate == TARGET_SAMPLE_RATE
    assert not wav_path.exists()
    assert not temp_dir.exists()

    with pytest.raises(RuntimeError, match="boom"):
        with normalized_audio(m4a_path) as wav_path_err:
            assert wav_path_err.is_file()
            temp_dir_err = wav_path_err.parent
            raise RuntimeError("boom")
    assert not wav_path_err.exists()
    assert not temp_dir_err.exists()


def test_read_wav_slice_and_reader(tmp_path: Path) -> None:
    sr = TARGET_SAMPLE_RATE
    # 1s of 0.0 followed by 1s of 0.5
    signal = np.concatenate(
        [
            np.zeros(sr, dtype=np.float32),
            np.full(sr, 0.5, dtype=np.float32),
        ]
    )
    wav_path = tmp_path / "step.wav"
    sf.write(str(wav_path), signal, sr, subtype="PCM_16")

    first_half, out_sr = read_wav_slice(wav_path, 0.0, 0.5)
    assert out_sr == sr
    assert len(first_half) == sr // 2
    assert np.allclose(first_half, 0.0, atol=1e-3)

    second_half, _ = read_wav_slice(wav_path, 1.2, 1.7)
    assert len(second_half) == sr // 2
    assert np.allclose(second_half, 0.5, atol=1e-3)

    # Clamping out-of-bounds and empty/inverted slices
    with WavSliceReader(wav_path) as reader:
        assert reader.sample_rate == sr
        assert reader.frames == 2 * sr
        assert reader.duration == pytest.approx(2.0)

        clamped = reader.read_slice(-1.0, 10.0)
        assert len(clamped) == 2 * sr

        empty = reader.read_slice(1.5, 1.0)
        assert len(empty) == 0
        assert empty.dtype == np.float32
