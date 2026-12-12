"""Unit tests for `meetki.formatter`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from meetki.formatter import (
    MAX_STDOUT_SUMMARY_LINES,
    RunMetadata,
    apply_speaker_map,
    compute_speaker_stats,
    format_duration_minutes,
    format_timestamp,
    parse_speaker_map,
    render_json,
    render_markdown,
    render_stdout_summary,
)
from meetki.transcribers.base import TranscriptSegment


def _sample_metadata(prompt: str | None = None) -> RunMetadata:
    return RunMetadata(
        source_file="/tmp/weekly_sync.m4a",
        duration_sec=125.0,
        diarizer="sherpa",
        stt="gigaam-v4",
        diarize_elapsed_sec=3.2,
        stt_elapsed_sec=8.5,
        diarize_peak_rss_mb=420.0,
        stt_peak_rss_mb=780.0,
        total_elapsed_sec=12.1,
        prompt=prompt,
        created_at="2026-12-12T00:00:00Z",
    )


def _sample_segments() -> list[TranscriptSegment]:
    return [
        TranscriptSegment(0.0, 30.0, "SPEAKER_01", "Привет! Давайте обсудим релиз Kubernetes."),
        TranscriptSegment(31.0, 41.0, "SPEAKER_02", "Да, у нас готов PR по миграции."),
        TranscriptSegment(42.0, 52.0, "SPEAKER_01", "Отлично, мержим сегодня после CI."),
    ]


def test_format_helpers() -> None:
    assert format_timestamp(0.0) == "00:00:00"
    assert format_timestamp(724.4) == "00:12:04"
    assert format_timestamp(3661.0) == "01:01:01"
    assert format_duration_minutes(45.0) == "45s"
    assert format_duration_minutes(150.0) == "2.5m"


def test_parse_and_apply_speaker_map() -> None:
    assert parse_speaker_map(None) == {}
    assert parse_speaker_map("  ") == {}
    mapping = parse_speaker_map("SPEAKER_01=Влад, SPEAKER_02 = Алексей")
    assert mapping == {"SPEAKER_01": "Влад", "SPEAKER_02": "Алексей"}

    renamed = apply_speaker_map(_sample_segments(), mapping)
    assert [s.speaker for s in renamed] == ["Влад", "Алексей", "Влад"]

    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_speaker_map("SPEAKER_01")
    with pytest.raises(ValueError, match="non-empty"):
        parse_speaker_map("SPEAKER_01=")


def test_compute_speaker_stats() -> None:
    stats = compute_speaker_stats(_sample_segments())
    assert len(stats) == 2
    assert stats[0].speaker == "SPEAKER_01"
    assert stats[0].speaking_sec == pytest.approx(40.0)
    assert stats[0].share_pct == pytest.approx(80.0)
    assert stats[0].turn_count == 2
    assert "Kubernetes" in stats[0].sample_quote

    assert stats[1].speaker == "SPEAKER_02"
    assert stats[1].speaking_sec == pytest.approx(10.0)
    assert stats[1].share_pct == pytest.approx(20.0)


def test_render_markdown_and_json() -> None:
    segs = _sample_segments()
    meta = _sample_metadata(prompt="Kubernetes, CI, PR")

    md = render_markdown(segs, meta)
    assert md.startswith("---\n")
    assert 'diarizer: "sherpa"' in md
    assert 'stt: "gigaam-v4"' in md
    assert 'prompt: "Kubernetes, CI, PR"' in md
    assert "| SPEAKER_01 |" in md
    assert "**[00:00:00 – 00:00:30] SPEAKER_01:** Привет! Давайте обсудим релиз Kubernetes." in md

    raw_json = render_json(segs, meta)
    parsed = json.loads(raw_json)
    assert parsed["metadata"]["diarizer"] == "sherpa"
    assert parsed["metadata"]["metrics"]["peak_rss_mb"] == 780.0
    assert len(parsed["speakers"]) == 2
    assert len(parsed["segments"]) == 3


def test_render_stdout_summary_is_compact_even_with_many_speakers() -> None:
    meta = _sample_metadata()
    many_segments = [
        TranscriptSegment(
            start=float(i * 10),
            end=float(i * 10 + 5),
            speaker=f"SPEAKER_{i + 1:02d}",
            text=f"Реплика номер {i + 1} " + ("x" * 150),
        )
        for i in range(25)
    ]
    summary = render_stdout_summary(
        many_segments,
        meta,
        [Path("/tmp/weekly_sync.transcript.md")],
    )
    lines = summary.splitlines()
    assert len(lines) <= MAX_STDOUT_SUMMARY_LINES
    assert "Output: /tmp/weekly_sync.transcript.md" in lines[0]
    assert "Peak RAM: 780 MB" in lines[1]
    assert "more speakers" in lines[-1]
