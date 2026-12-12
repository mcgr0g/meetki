"""Unit tests for `meetki.transcribers.gigaam_onnx`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from meetki.audio import TARGET_SAMPLE_RATE
from meetki.postprocess import PreparedTurn
from meetki.transcribers.base import TranscriptSegment
from meetki.transcribers.gigaam_onnx import GigaAMTranscriber


def test_invalid_variant_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported GigaAM variant"):
        GigaAMTranscriber(variant="unknown-model")


def test_transcribe_turns_slices_chunks_and_joins_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "meeting.wav"
    sr = TARGET_SAMPLE_RATE
    # 4 seconds of audio: 0..2s = 0.1, 2..4s = 0.2
    audio = np.concatenate(
        [
            np.full(2 * sr, 0.1, dtype=np.float32),
            np.full(2 * sr, 0.2, dtype=np.float32),
        ]
    )
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")

    seen_calls: list[tuple[int, int]] = []
    responses = iter(["Первая часть", "вторая часть.", "   "])

    class _FakeModel:
        def recognize(self, samples: np.ndarray, *, sample_rate: int = 16000) -> str:
            seen_calls.append((len(samples), sample_rate))
            return next(responses)

    transcriber = GigaAMTranscriber(variant="gigaam-v4")
    monkeypatch.setattr(transcriber, "_resolve_snapshot_dir", lambda offline_only: tmp_path)
    monkeypatch.setattr(transcriber, "_load_model", lambda _dir: _FakeModel())

    turns = [
        PreparedTurn(
            turn_id=0,
            start=0.0,
            end=2.0,
            speaker="SPEAKER_01",
            audio_start=0.0,
            audio_end=2.0,
            chunks=((0.0, 1.0), (1.0, 2.0)),
        ),
        PreparedTurn(
            turn_id=1,
            start=2.5,
            end=3.5,
            speaker="SPEAKER_02",
            audio_start=2.5,
            audio_end=3.5,
            chunks=((2.5, 3.5),),
        ),
    ]

    result = transcriber.transcribe_turns(wav_path, turns, quiet=True)
    assert seen_calls == [(sr, sr), (sr, sr), (sr, sr)]
    # Turn 1 returned only whitespace so it is omitted cleanly
    assert result == [
        TranscriptSegment(
            start=0.0,
            end=2.0,
            speaker="SPEAKER_01",
            text="Первая часть вторая часть.",
        )
    ]
