"""End-to-end bilingual (RU + EN) smoke test using macOS `say`, `ffmpeg`, and cached models."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from meetki.audio import AudioError, ensure_ffmpeg, get_audio_duration
from meetki.cli import main
from meetki.formatter import MAX_STDOUT_SUMMARY_LINES
from meetki.models_hub import (
    GIGAAM_V4_RNNT_INT8_FILES,
    SHERPA_EMBEDDING_MODEL,
    SHERPA_SEGMENTATION_MODEL,
    are_files_cached,
    is_file_cached,
)

HARD_RAM_CAP_MB = 4096.0


def _available_say_voices() -> set[str]:
    proc = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return set()
    voices: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if parts:
            voices.add(parts[0])
    return voices


def _require_e2e_prerequisites() -> tuple[str, str, str]:
    if sys.platform != "darwin" or shutil.which("say") is None:
        pytest.skip("E2E smoke test requires macOS `say` command")

    try:
        ensure_ffmpeg()
    except Exception as exc:
        pytest.skip(f"ffmpeg not available: {exc}")

    if not (
        is_file_cached(SHERPA_SEGMENTATION_MODEL)
        and is_file_cached(SHERPA_EMBEDDING_MODEL)
        and are_files_cached(GIGAAM_V4_RNNT_INT8_FILES)
    ):
        pytest.skip("Default models not cached in HF hub; run `diarize warmup` first")

    voices = _available_say_voices()
    needed = ("Milena", "Fred", "Samantha")
    missing = [v for v in needed if v not in voices]
    if missing:
        pytest.skip(f"Missing required macOS voices: {', '.join(missing)}")
    return needed


def _synthesize_bilingual_meeting_m4a(tmp_path: Path, voices: tuple[str, str, str]) -> Path:
    """Generate a synthetic 3-speaker RU + EN `.m4a` dialogue via macOS `say` + `ffmpeg`."""
    ru_voice, en_male, en_female = voices
    ffmpeg, _ = ensure_ffmpeg()

    turns = [
        (ru_voice, "Привет всем! Давайте обсудим релиз микросервиса и план деплоя."),
        (en_male, "Sounds good. I checked the Kubernetes cluster and the pipeline is green."),
        (en_female, "Great, let us merge the pull request right after this meeting."),
        (ru_voice, "Отлично, тогда я обновлю документацию и закрою задачу сегодня вечером."),
    ]

    clip_paths: list[Path] = []
    silence_wav = tmp_path / "silence.wav"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "0.8",
            "-c:a",
            "pcm_s16le",
            str(silence_wav),
        ],
        check=True,
    )

    for idx, (voice, text) in enumerate(turns):
        raw_aiff = tmp_path / f"turn_{idx}.aiff"
        norm_wav = tmp_path / f"turn_{idx}.wav"
        subprocess.run(["say", "-v", voice, "-o", str(raw_aiff), text], check=True)
        try:
            clip_dur = get_audio_duration(raw_aiff)
        except AudioError:
            clip_dur = 0.0
        if clip_dur < 0.2:
            pytest.skip("macOS `say` produced empty audio (speechsynthesisd blocked in sandbox)")
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(raw_aiff),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(norm_wav),
            ],
            check=True,
        )
        clip_paths.append(norm_wav)
        clip_paths.append(silence_wav)

    concat_list = tmp_path / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in clip_paths) + "\n",
        encoding="utf-8",
    )

    out_m4a = tmp_path / "synthetic_meeting.m4a"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(out_m4a),
        ],
        check=True,
    )
    return out_m4a


def test_e2e_bilingual_diarize_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    voices = _require_e2e_prerequisites()
    m4a_path = _synthesize_bilingual_meeting_m4a(tmp_path, voices)

    exit_code = main([str(m4a_path), "--speakers", "3", "--format", "both", "--quiet"])
    captured = capsys.readouterr()

    assert exit_code == 0, f"diarize failed: {captured.err}"

    summary_lines = captured.out.strip().splitlines()
    assert 4 <= len(summary_lines) <= MAX_STDOUT_SUMMARY_LINES

    md_path = tmp_path / "synthetic_meeting.transcript.md"
    json_path = tmp_path / "synthetic_meeting.transcript.json"
    assert md_path.is_file()
    assert json_path.is_file()

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Speakers" in md_text
    assert "## Timeline" in md_text

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["speakers"]) == 3
    assert len(payload["segments"]) >= 3

    combined_text = " ".join(seg["text"] for seg in payload["segments"]).lower()
    # Verify bilingual transcription produced both Cyrillic and Latin words
    assert any("а" <= ch <= "я" for ch in combined_text), f"No Russian text in: {combined_text!r}"
    assert any("a" <= ch <= "z" for ch in combined_text), f"No English text in: {combined_text!r}"

    metrics = payload["metadata"]["metrics"]
    assert metrics["diarize_peak_rss_mb"] < HARD_RAM_CAP_MB
    assert metrics["stt_peak_rss_mb"] < HARD_RAM_CAP_MB
    assert metrics["peak_rss_mb"] < HARD_RAM_CAP_MB
