"""Unit tests for `meetki.diarizers.sherpa`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from meetki.audio import AudioError
from meetki.diarizers.base import SpeakerSegment
from meetki.diarizers.sherpa import SherpaDiarizer, format_speaker_label


def test_format_speaker_label() -> None:
    assert format_speaker_label(0) == "SPEAKER_01"
    assert format_speaker_label(5) == "SPEAKER_06"
    assert format_speaker_label(11) == "SPEAKER_12"


def test_build_config_maps_num_speakers_and_threshold(tmp_path: Path) -> None:
    diarizer = SherpaDiarizer(num_threads=2)
    seg = tmp_path / "seg.onnx"
    emb = tmp_path / "emb.onnx"

    cfg_auto = diarizer._build_config(seg, emb, num_speakers=0, threshold=0.65)
    assert cfg_auto.clustering.num_clusters == -1
    assert cfg_auto.clustering.threshold == pytest.approx(0.65)

    cfg_fixed = diarizer._build_config(seg, emb, num_speakers=6, threshold=0.5)
    assert cfg_fixed.clustering.num_clusters == 6


def test_diarize_validates_missing_file_and_sample_rate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    diarizer = SherpaDiarizer()

    with pytest.raises(FileNotFoundError):
        diarizer.diarize(tmp_path / "missing.wav")

    # Wrong sample rate (8 kHz instead of 16 kHz)
    bad_wav = tmp_path / "bad_8k.wav"
    sf.write(str(bad_wav), np.zeros(8000, dtype=np.float32), 8000, subtype="PCM_16")

    class _DummySD:
        sample_rate = 16000

        def __init__(self, _cfg: Any) -> None:
            pass

    monkeypatch.setattr(
        diarizer,
        "_resolve_weights",
        lambda offline_only: (tmp_path / "s", tmp_path / "e"),
    )
    monkeypatch.setattr("meetki.diarizers.sherpa.sherpa_onnx.OfflineSpeakerDiarization", _DummySD)

    with pytest.raises(AudioError, match="16000 Hz"):
        diarizer.diarize(bad_wav, quiet=True)


def test_diarize_runs_callback_and_formats_segments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "audio.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

    @dataclass
    class _FakeSeg:
        start: float
        end: float
        speaker: int

    class _FakeResult:
        def sort_by_start_time(self) -> list[_FakeSeg]:
            return [
                _FakeSeg(0.2, 1.5, 0),
                _FakeSeg(1.6, 3.0, 2),
            ]

    callback_calls: list[tuple[int, int]] = []

    class _FakeSD:
        sample_rate = 16000

        def __init__(self, _cfg: Any) -> None:
            pass

        def process(self, samples: Any, callback: Any = None) -> _FakeResult:
            assert len(samples) == 16000
            if callback is not None:
                assert callback(1, 2) == 0
                assert callback(2, 2) == 0
                callback_calls.append((1, 2))
                callback_calls.append((2, 2))
            return _FakeResult()

    diarizer = SherpaDiarizer()
    monkeypatch.setattr(
        diarizer,
        "_resolve_weights",
        lambda offline_only: (tmp_path / "s", tmp_path / "e"),
    )
    monkeypatch.setattr("meetki.diarizers.sherpa.sherpa_onnx.OfflineSpeakerDiarization", _FakeSD)

    segments = diarizer.diarize(wav_path, num_speakers=3, quiet=True)
    assert callback_calls == [(1, 2), (2, 2)]
    assert segments == [
        SpeakerSegment(start=0.2, end=1.5, speaker="SPEAKER_01"),
        SpeakerSegment(start=1.6, end=3.0, speaker="SPEAKER_03"),
    ]
