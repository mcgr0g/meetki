"""Unit tests for `meetki.cli`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from meetki.cli import _normalize_argv, _resolve_output_paths, main
from meetki.diarizers.base import SpeakerSegment
from meetki.formatter import MAX_STDOUT_SUMMARY_LINES
from meetki.memory import PhaseResult
from meetki.transcribers.base import TranscriptSegment


def test_normalize_argv_default_run_shorthand() -> None:
    assert _normalize_argv([]) == []
    assert _normalize_argv(["--version"]) == ["--version"]
    assert _normalize_argv(["doctor"]) == ["doctor"]
    assert _normalize_argv(["warmup", "--all"]) == ["warmup", "--all"]
    assert _normalize_argv(["run", "call.m4a"]) == ["run", "call.m4a"]
    assert _normalize_argv(["call.m4a", "-s", "6"]) == ["run", "call.m4a", "-s", "6"]


def test_resolve_output_paths(tmp_path: Path) -> None:
    audio = tmp_path / "sync.m4a"
    assert _resolve_output_paths(audio, None, "md") == (tmp_path / "sync.transcript.md", None)
    assert _resolve_output_paths(audio, None, "json") == (None, tmp_path / "sync.transcript.json")
    assert _resolve_output_paths(audio, None, "both") == (
        tmp_path / "sync.transcript.md",
        tmp_path / "sync.transcript.json",
    )
    custom = str(tmp_path / "out" / "notes.md")
    assert _resolve_output_paths(audio, custom, "both") == (
        tmp_path / "out" / "notes.md",
        tmp_path / "out" / "notes.json",
    )


def test_cli_doctor(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["doctor"])
    out = capsys.readouterr().out
    assert code == 0
    assert "ffmpeg:  OK" in out
    assert "HF cache:" in out
    assert "Model sherpa/segmentation:" in out
    assert "Model gigaam-v4 (rnnt):" in out


def test_cli_run_writes_files_and_prints_compact_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_in = tmp_path / "meeting.wav"
    sf.write(str(wav_in), np.zeros(16000 * 3, dtype=np.float32), 16000, subtype="PCM_16")

    def fake_isolated(fn: Any, *args: Any, **kwargs: Any) -> PhaseResult[Any]:
        if fn.__name__ == "run_sherpa_diarization":
            return PhaseResult(
                value=[
                    SpeakerSegment(0.0, 1.5, "SPEAKER_01"),
                    SpeakerSegment(1.6, 2.9, "SPEAKER_02"),
                ],
                peak_rss_bytes=300 * 1024 * 1024,
                elapsed_sec=0.5,
            )
        if fn.__name__ == "run_gigaam_transcription":
            return PhaseResult(
                value=[
                    TranscriptSegment(0.0, 1.5, "SPEAKER_01", "Привет, начинаем созвон."),
                    TranscriptSegment(1.6, 2.9, "SPEAKER_02", "Да, деплой прошёл успешно."),
                ],
                peak_rss_bytes=550 * 1024 * 1024,
                elapsed_sec=0.8,
            )
        raise AssertionError(f"Unexpected phase function: {fn}")

    monkeypatch.setattr("meetki.cli.run_in_isolated_process", fake_isolated)

    code = main(
        [
            str(wav_in),
            "--format",
            "both",
            "--speaker-map",
            "SPEAKER_01=Влад,SPEAKER_02=Алексей",
            "--quiet",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""

    summary_lines = captured.out.strip().splitlines()
    assert len(summary_lines) <= MAX_STDOUT_SUMMARY_LINES
    assert "Влад" in captured.out
    assert "Алексей" in captured.out
    assert "Peak RAM: 550 MB" in captured.out

    md_file = tmp_path / "meeting.transcript.md"
    json_file = tmp_path / "meeting.transcript.json"
    assert md_file.is_file()
    assert json_file.is_file()
    assert "**[00:00:00 – 00:00:02] Влад:** Привет, начинаем созвон." in md_file.read_text("utf-8")

    data = json.loads(json_file.read_text("utf-8"))
    assert len(data["segments"]) == 2
    assert data["segments"][1]["speaker"] == "Алексей"


def test_cli_install_skill(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))

    code = main(["install-skill"])
    out = capsys.readouterr().out
    assert code == 0

    agy_skill = tmp_path / ".gemini" / "config" / "skills" / "diarize" / "SKILL.md"
    omp_skill = tmp_path / ".omp" / "agent" / "skills" / "diarize" / "SKILL.md"
    assert agy_skill.is_file()
    assert omp_skill.is_file()
    assert "name: diarize" in agy_skill.read_text(encoding="utf-8")
    assert str(agy_skill) in out
    assert str(omp_skill) in out
