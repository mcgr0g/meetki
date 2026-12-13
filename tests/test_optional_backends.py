"""Unit tests for optional `[mlx]` (Qwen3-ASR) and `[senko]` (CoreML) backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from meetki.audio import TARGET_SAMPLE_RATE
from meetki.cli import main
from meetki.diarizers.base import SpeakerSegment
from meetki.diarizers.senko_coreml import MissingSenkoDependencyError, SenkoDiarizer
from meetki.postprocess import PreparedTurn
from meetki.transcribers.base import TranscriptSegment
from meetki.transcribers.qwen_mlx import MissingMlxDependencyError, QwenMlxTranscriber


def test_qwen_invalid_variant_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported Qwen3-ASR variant"):
        QwenMlxTranscriber(variant="qwen3-99b")


def test_qwen_missing_mlx_raises_helpful_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "call.wav"
    sf.write(str(wav_path), np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32), TARGET_SAMPLE_RATE)

    def _fail_import(name: str) -> Any:
        raise ImportError(f"No module named {name!r}")

    monkeypatch.setattr("meetki.transcribers.qwen_mlx.importlib.import_module", _fail_import)

    transcriber = QwenMlxTranscriber(variant="qwen3-1.7b")
    turn = PreparedTurn(0, 0.0, 1.0, "SPEAKER_01", 0.0, 1.0, ((0.0, 1.0),))
    with pytest.raises(MissingMlxDependencyError, match=r"\[mlx\]"):
        transcriber.transcribe_turns(wav_path, [turn], quiet=True)


def test_qwen_transcribes_with_prompt_and_clears_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "call.wav"
    sr = TARGET_SAMPLE_RATE
    sf.write(str(wav_path), np.zeros(3 * sr, dtype=np.float32), sr, subtype="PCM_16")

    clear_calls = 0
    seen_prompts: list[str | None] = []

    class _FakeMx:
        @staticmethod
        def clear_cache() -> None:
            nonlocal clear_calls
            clear_calls += 1

    @dataclass
    class _FakeOut:
        text: str

    class _FakeModel:
        def __init__(self, model_dir: str) -> None:
            self.model_dir = model_dir

        def generate(self, audio: np.ndarray, prompt: str | None = None) -> _FakeOut:
            assert audio.dtype == np.float32
            seen_prompts.append(prompt)
            return _FakeOut(text=f"chunk-{len(seen_prompts)}")

    monkeypatch.setattr(
        "meetki.transcribers.qwen_mlx._import_mlx_backend",
        lambda: (_FakeMx, _FakeModel),
    )

    transcriber = QwenMlxTranscriber(variant="qwen3-0.6b", clear_cache_every=2)
    monkeypatch.setattr(transcriber, "_resolve_snapshot_dir", lambda offline_only: tmp_path)

    turns = [
        PreparedTurn(0, 0.0, 2.0, "SPEAKER_01", 0.0, 2.0, ((0.0, 1.0), (1.0, 2.0))),
        PreparedTurn(1, 2.0, 3.0, "SPEAKER_02", 2.0, 3.0, ((2.0, 3.0),)),
    ]

    result = transcriber.transcribe_turns(wav_path, turns, prompt="Kubernetes, gRPC", quiet=True)
    assert result == [
        TranscriptSegment(0.0, 2.0, "SPEAKER_01", "chunk-1 chunk-2"),
        TranscriptSegment(2.0, 3.0, "SPEAKER_02", "chunk-3"),
    ]
    assert seen_prompts == ["Kubernetes, gRPC"] * 3
    # Called once after chunk 2 (clear_cache_every=2) + once in finally
    assert clear_calls == 2


def test_senko_missing_dependency_raises_helpful_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "call.wav"
    sf.write(str(wav_path), np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32), TARGET_SAMPLE_RATE)

    def _fail_import(name: str) -> Any:
        raise ImportError(f"No module named {name!r}")

    monkeypatch.setattr("meetki.diarizers.senko_coreml.importlib.import_module", _fail_import)

    with pytest.raises(MissingSenkoDependencyError, match=r"\[senko\]"):
        SenkoDiarizer().diarize(wav_path, quiet=True)


def test_senko_diarize_normalizes_segments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "call.wav"
    sf.write(str(wav_path), np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32), TARGET_SAMPLE_RATE)

    init_args: dict[str, Any] = {}

    class _FakeDiarizer:
        def __init__(
            self,
            device: str = "coreml",
            warmup: bool = True,
            quiet: bool = False,
            mer_cos: float = 0.875,
        ) -> None:
            init_args.update(device=device, warmup=warmup, quiet=quiet, mer_cos=mer_cos)

        def diarize(self, path: str, generate_colors: bool = False) -> dict[str, Any]:
            assert Path(path) == wav_path
            assert generate_colors is False
            return {
                "merged_segments": [
                    {"start": 2.0, "end": 4.0, "speaker": "spk_b"},
                    {"start": 0.5, "end": 1.8, "speaker": "spk_a"},
                ]
            }

    class _FakeSenkoMod:
        Diarizer = _FakeDiarizer

    monkeypatch.setattr("meetki.diarizers.senko_coreml._import_senko", lambda: _FakeSenkoMod)

    segments = SenkoDiarizer(mer_cos=0.9).diarize(wav_path, quiet=True)
    assert init_args == {"device": "coreml", "warmup": True, "quiet": True, "mer_cos": 0.9}
    assert segments == [
        SpeakerSegment(0.5, 1.8, "SPEAKER_02"),
        SpeakerSegment(2.0, 4.0, "SPEAKER_01"),
    ]


def test_cli_reports_missing_optional_extras(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wav_path = tmp_path / "call.wav"
    sf.write(str(wav_path), np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32), TARGET_SAMPLE_RATE)

    code_senko = main([str(wav_path), "--diarizer", "senko", "--quiet"])
    err_senko = capsys.readouterr().err
    assert code_senko == 1
    assert "[senko]" in err_senko

    code_mlx = main([str(wav_path), "--stt", "qwen3-1.7b", "--quiet"])
    err_mlx = capsys.readouterr().err
    assert code_mlx == 1
    assert "[mlx]" in err_mlx
