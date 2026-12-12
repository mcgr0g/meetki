"""Timeline post-processing for diarization segments before Phase 2 STT."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from meetki.diarizers.base import SpeakerSegment

DEFAULT_MAX_MERGE_GAP_SEC = 0.6
DEFAULT_MIN_DURATION_SEC = 0.35
DEFAULT_PADDING_SEC = 0.15
DEFAULT_MAX_CHUNK_SEC = 30.0
DEFAULT_TARGET_CHUNK_SEC = 25.0


@dataclass(frozen=True)
class PreparedTurn:
    """A post-processed speaker turn ready for chunked STT transcription.

    `start`/`end` are the logical turn timestamps shown in the final transcript.
    `audio_start`/`audio_end` include soft padding clamped to file & neighbor bounds.
    `chunks` splits long turns (>30s) into ~25s sub-spans for O(1) STT memory; their
    transcribed texts are joined back into this single turn.
    """

    turn_id: int
    start: float
    end: float
    speaker: str
    audio_start: float
    audio_end: float
    chunks: tuple[tuple[float, float], ...]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def merge_same_speaker_segments(
    segments: Sequence[SpeakerSegment],
    *,
    max_gap_sec: float = DEFAULT_MAX_MERGE_GAP_SEC,
) -> list[SpeakerSegment]:
    """Merge consecutive segments from the same speaker separated by `<= max_gap_sec`."""
    if not segments:
        return []

    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    merged: list[SpeakerSegment] = [ordered[0]]

    for seg in ordered[1:]:
        prev = merged[-1]
        gap = seg.start - prev.end
        if seg.speaker == prev.speaker and gap <= max_gap_sec:
            merged[-1] = SpeakerSegment(
                start=prev.start,
                end=max(prev.end, seg.end),
                speaker=prev.speaker,
            )
        else:
            merged.append(seg)

    return merged


def filter_short_segments(
    segments: Sequence[SpeakerSegment],
    *,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
) -> list[SpeakerSegment]:
    """Drop short noise blips whose duration is strictly below `min_duration_sec`."""
    return [seg for seg in segments if seg.duration >= min_duration_sec]


def compute_padded_bounds(
    segments: Sequence[SpeakerSegment],
    *,
    audio_duration: float | None = None,
    padding_sec: float = DEFAULT_PADDING_SEC,
) -> list[tuple[float, float]]:
    """Compute soft-padded `[audio_start, audio_end]` for each segment.

    Padding is clamped to `[0.0, audio_duration]` and never crosses the midpoint
    between neighboring segments so it does not encroach into another speaker's turn.
    """
    n = len(segments)
    bounds: list[tuple[float, float]] = []

    for i, seg in enumerate(segments):
        pad_start = max(0.0, seg.start - padding_sec)
        pad_end = seg.end + padding_sec
        if audio_duration is not None:
            pad_end = min(audio_duration, pad_end)

        if i > 0:
            prev = segments[i - 1]
            if prev.end <= seg.start:
                midpoint = (prev.end + seg.start) / 2.0
                pad_start = max(pad_start, midpoint)
            else:
                # Already overlapping with previous segment: do not expand further left.
                pad_start = max(pad_start, seg.start)

        if i + 1 < n:
            nxt = segments[i + 1]
            if nxt.start >= seg.end:
                midpoint = (seg.end + nxt.start) / 2.0
                pad_end = min(pad_end, midpoint)
            else:
                # Already overlapping with next segment: do not expand further right.
                pad_end = min(pad_end, seg.end)

        if pad_end < pad_start:
            pad_start = max(0.0, seg.start)
            pad_end = max(pad_start, seg.end)
            if audio_duration is not None:
                pad_end = min(audio_duration, pad_end)

        bounds.append((pad_start, pad_end))

    return bounds


def split_long_span(
    start: float,
    end: float,
    *,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    target_chunk_sec: float = DEFAULT_TARGET_CHUNK_SEC,
) -> tuple[tuple[float, float], ...]:
    """Split a span longer than `max_chunk_sec` into balanced sub-spans of `<= target_chunk_sec`."""
    if max_chunk_sec <= 0 or target_chunk_sec <= 0:
        raise ValueError("max_chunk_sec and target_chunk_sec must be positive")
    if target_chunk_sec > max_chunk_sec:
        raise ValueError("target_chunk_sec must not exceed max_chunk_sec")

    duration = end - start
    if duration <= 0:
        return ()
    if duration <= max_chunk_sec:
        return ((start, end),)

    num_chunks = math.ceil(duration / target_chunk_sec)
    step = duration / num_chunks
    chunks: list[tuple[float, float]] = []
    for idx in range(num_chunks):
        c_start = start + idx * step
        c_end = end if idx == num_chunks - 1 else start + (idx + 1) * step
        chunks.append((c_start, c_end))
    return tuple(chunks)


def postprocess_segments(
    segments: Sequence[SpeakerSegment],
    *,
    audio_duration: float | None = None,
    max_gap_sec: float = DEFAULT_MAX_MERGE_GAP_SEC,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    padding_sec: float = DEFAULT_PADDING_SEC,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    target_chunk_sec: float = DEFAULT_TARGET_CHUNK_SEC,
) -> list[PreparedTurn]:
    """Run the full diarization post-processing pipeline:

    1. Merge adjacent same-speaker segments with pauses `<= max_gap_sec`.
    2. Filter out noise bursts shorter than `min_duration_sec`.
    3. Merge again in case removing a short noise blip reconnected one speaker's turn.
    4. Compute soft-padded audio bounds clamped to file and neighbor boundaries.
    5. Split continuous monologues `> max_chunk_sec` into balanced `~target_chunk_sec` chunks.
    """
    if not segments:
        return []

    merged = merge_same_speaker_segments(segments, max_gap_sec=max_gap_sec)
    filtered = filter_short_segments(merged, min_duration_sec=min_duration_sec)
    cleaned = merge_same_speaker_segments(filtered, max_gap_sec=max_gap_sec)
    if not cleaned:
        return []

    padded_bounds = compute_padded_bounds(
        cleaned,
        audio_duration=audio_duration,
        padding_sec=padding_sec,
    )

    turns: list[PreparedTurn] = []
    for idx, (seg, (a_start, a_end)) in enumerate(zip(cleaned, padded_bounds, strict=True)):
        chunks = split_long_span(
            a_start,
            a_end,
            max_chunk_sec=max_chunk_sec,
            target_chunk_sec=target_chunk_sec,
        )
        turns.append(
            PreparedTurn(
                turn_id=idx,
                start=seg.start,
                end=seg.end,
                speaker=seg.speaker,
                audio_start=a_start,
                audio_end=a_end,
                chunks=chunks,
            )
        )
    return turns


def join_chunk_texts(texts: Sequence[str]) -> str:
    """Join transcribed sub-chunk texts of one long monologue back into a single utterance."""
    parts = [part.strip() for part in texts if part and part.strip()]
    return " ".join(parts)
