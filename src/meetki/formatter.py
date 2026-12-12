"""Markdown, JSON, and compact stdout summary formatters for `meetki`."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from meetki.transcribers.base import TranscriptSegment

MAX_QUOTE_CHARS = 110
MAX_STDOUT_SUMMARY_LINES = 20


@dataclass(frozen=True)
class RunMetadata:
    """Metadata and performance metrics for a completed transcription run."""

    source_file: str
    duration_sec: float
    diarizer: str
    stt: str
    diarize_elapsed_sec: float
    stt_elapsed_sec: float
    diarize_peak_rss_mb: float
    stt_peak_rss_mb: float
    total_elapsed_sec: float
    prompt: str | None = None
    created_at: str | None = None

    @property
    def peak_rss_mb(self) -> float:
        return max(self.diarize_peak_rss_mb, self.stt_peak_rss_mb)


@dataclass(frozen=True)
class SpeakerStats:
    """Aggregated speaking time and representative quote for one speaker."""

    speaker: str
    speaking_sec: float
    share_pct: float
    turn_count: int
    sample_quote: str


def format_timestamp(seconds: float) -> str:
    """Format seconds as `HH:MM:SS`."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_duration_minutes(seconds: float) -> str:
    """Format speaking duration compactly (`12.4m` or `45s`)."""
    if seconds < 60.0:
        return f"{seconds:.0f}s"
    return f"{seconds / 60.0:.1f}m"


def parse_speaker_map(spec: str | None) -> dict[str, str]:
    """Parse `--speaker-map` string like `SPEAKER_01=Влад,SPEAKER_02=Алексей`."""
    if not spec or not spec.strip():
        return {}
    mapping: dict[str, str] = {}
    for entry in spec.split(","):
        item = entry.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid --speaker-map entry {item!r}; expected format KEY=VALUE"
            )
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise ValueError(
                f"Invalid --speaker-map entry {item!r}; both speaker ID and name must be non-empty"
            )
        mapping[key] = value
    return mapping


def apply_speaker_map(
    segments: Sequence[TranscriptSegment],
    speaker_map: Mapping[str, str],
) -> list[TranscriptSegment]:
    """Return segments with speaker labels renamed according to `speaker_map`."""
    if not speaker_map:
        return list(segments)
    return [
        TranscriptSegment(
            start=seg.start,
            end=seg.end,
            speaker=speaker_map.get(seg.speaker, seg.speaker),
            text=seg.text,
        )
        for seg in segments
    ]


def _truncate_quote(text: str, max_chars: int = MAX_QUOTE_CHARS) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def _pick_sample_quote(texts: Sequence[str], max_chars: int = MAX_QUOTE_CHARS) -> str:
    cleaned = [" ".join(t.split()) for t in texts if t and t.strip()]
    if not cleaned:
        return ""
    # Prefer the longest informative utterance (up to reasonable length) so roles are recognizable.
    best = max(cleaned, key=len)
    return _truncate_quote(best, max_chars=max_chars)


def compute_speaker_stats(segments: Sequence[TranscriptSegment]) -> list[SpeakerStats]:
    """Compute speaking time, share percentage, turn count, and sample quote per speaker."""
    if not segments:
        return []

    by_speaker: dict[str, list[TranscriptSegment]] = {}
    for seg in segments:
        by_speaker.setdefault(seg.speaker, []).append(seg)

    total_speech = sum(seg.duration for seg in segments)
    stats: list[SpeakerStats] = []
    for speaker in sorted(by_speaker):
        turns = by_speaker[speaker]
        speaking_sec = sum(t.duration for t in turns)
        share_pct = (speaking_sec / total_speech * 100.0) if total_speech > 0 else 0.0
        quote = _pick_sample_quote([t.text for t in turns])
        stats.append(
            SpeakerStats(
                speaker=speaker,
                speaking_sec=speaking_sec,
                share_pct=share_pct,
                turn_count=len(turns),
                sample_quote=quote,
            )
        )
    return stats


def render_markdown(
    segments: Sequence[TranscriptSegment],
    metadata: RunMetadata,
) -> str:
    """Render the full meeting transcript as a clean Markdown document with YAML frontmatter."""
    created_at = metadata.created_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    stats = compute_speaker_stats(segments)

    lines: list[str] = [
        "---",
        f"source: {json.dumps(metadata.source_file, ensure_ascii=False)}",
        f"date: {json.dumps(created_at)}",
        f"duration: {json.dumps(format_timestamp(metadata.duration_sec))}",
        f"duration_sec: {metadata.duration_sec:.2f}",
        f"diarizer: {json.dumps(metadata.diarizer)}",
        f"stt: {json.dumps(metadata.stt)}",
        f"speakers: {len(stats)}",
    ]
    if metadata.prompt:
        lines.append(f"prompt: {json.dumps(metadata.prompt, ensure_ascii=False)}")
    lines.append("---")
    lines.append("")
    lines.append(f"# Transcript: {Path(metadata.source_file).name}")
    lines.append("")

    if stats:
        lines.append("## Speakers")
        lines.append("")
        lines.append("| Speaker | Time | Share | Turns | Sample |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for st in stats:
            safe_quote = st.sample_quote.replace("|", "\\|")
            lines.append(
                f"| {st.speaker} | {format_duration_minutes(st.speaking_sec)} "
                f"| {st.share_pct:.1f}% | {st.turn_count} | {safe_quote} |"
            )
        lines.append("")

    lines.append("## Timeline")
    lines.append("")
    if not segments:
        lines.append("_No speech detected._")
    else:
        for seg in segments:
            ts_start = format_timestamp(seg.start)
            ts_end = format_timestamp(seg.end)
            lines.append(f"**[{ts_start} – {ts_end}] {seg.speaker}:** {seg.text}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_json(
    segments: Sequence[TranscriptSegment],
    metadata: RunMetadata,
) -> str:
    """Render full metadata, speaker statistics, and transcript segments as JSON."""
    created_at = metadata.created_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    stats = compute_speaker_stats(segments)

    payload = {
        "metadata": {
            "source_file": metadata.source_file,
            "created_at": created_at,
            "duration_sec": round(metadata.duration_sec, 3),
            "duration": format_timestamp(metadata.duration_sec),
            "diarizer": metadata.diarizer,
            "stt": metadata.stt,
            "prompt": metadata.prompt,
            "metrics": {
                "total_elapsed_sec": round(metadata.total_elapsed_sec, 3),
                "diarize_elapsed_sec": round(metadata.diarize_elapsed_sec, 3),
                "stt_elapsed_sec": round(metadata.stt_elapsed_sec, 3),
                "diarize_peak_rss_mb": round(metadata.diarize_peak_rss_mb, 1),
                "stt_peak_rss_mb": round(metadata.stt_peak_rss_mb, 1),
                "peak_rss_mb": round(metadata.peak_rss_mb, 1),
            },
        },
        "speakers": [
            {
                "speaker": st.speaker,
                "speaking_sec": round(st.speaking_sec, 2),
                "share_pct": round(st.share_pct, 1),
                "turn_count": st.turn_count,
                "sample_quote": st.sample_quote,
            }
            for st in stats
        ],
        "segments": [
            {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "speaker": seg.speaker,
                "text": seg.text,
            }
            for seg in segments
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def render_stdout_summary(
    segments: Sequence[TranscriptSegment],
    metadata: RunMetadata,
    output_paths: Sequence[Path],
) -> str:
    """Render a compact summary for `stdout` (strictly <= 20 lines) to save agent context."""
    stats = compute_speaker_stats(segments)
    paths_str = ", ".join(str(p) for p in output_paths) if output_paths else "(none)"

    lines: list[str] = [
        f"Output: {paths_str}",
        (
            f"Audio: {format_timestamp(metadata.duration_sec)} | "
            f"Time: {metadata.total_elapsed_sec:.1f}s "
            f"(diarize {metadata.diarize_elapsed_sec:.1f}s, stt {metadata.stt_elapsed_sec:.1f}s) | "
            f"Peak RAM: {metadata.peak_rss_mb:.0f} MB "
            f"(diarize {metadata.diarize_peak_rss_mb:.0f} MB, "
            f"stt {metadata.stt_peak_rss_mb:.0f} MB)"
        ),
        f"Models: diarizer={metadata.diarizer}, stt={metadata.stt} | Segments: {len(segments)}",
        f"Speakers ({len(stats)}):",
    ]

    if not stats:
        lines.append("- (no speech detected)")
        return "\n".join(lines)

    # Reserve at most MAX_STDOUT_SUMMARY_LINES total lines (including overflow line if needed).
    remaining = MAX_STDOUT_SUMMARY_LINES - len(lines)
    if len(stats) <= remaining:
        shown = stats
        hidden = 0
    else:
        shown = stats[: max(1, remaining - 1)]
        hidden = len(stats) - len(shown)

    for st in shown:
        quote = _truncate_quote(st.sample_quote, max_chars=96)
        lines.append(
            f"- {st.speaker} ({st.share_pct:.0f}%, {format_duration_minutes(st.speaking_sec)}): "
            f'"{quote}"'
        )

    if hidden > 0:
        lines.append(f"... and {hidden} more speakers (see full transcript file)")

    return "\n".join(lines)
