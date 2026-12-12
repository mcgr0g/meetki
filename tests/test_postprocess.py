"""Unit tests for `meetki.postprocess`."""

from __future__ import annotations

import pytest

from meetki.diarizers.base import SpeakerSegment
from meetki.postprocess import (
    compute_padded_bounds,
    filter_short_segments,
    join_chunk_texts,
    merge_same_speaker_segments,
    postprocess_segments,
    split_long_span,
)


def test_empty_segments() -> None:
    assert postprocess_segments([]) == []
    assert merge_same_speaker_segments([]) == []


def test_merge_same_speaker_respects_gap_and_order() -> None:
    raw = [
        SpeakerSegment(start=2.5, end=4.0, speaker="SPEAKER_01"),
        SpeakerSegment(start=0.5, end=2.0, speaker="SPEAKER_01"),  # gap 0.5 <= 0.6 -> merge
        SpeakerSegment(start=4.7, end=6.0, speaker="SPEAKER_01"),  # gap 0.7 > 0.6 -> keep separate
        SpeakerSegment(start=6.1, end=7.5, speaker="SPEAKER_02"),  # different speaker
    ]
    merged = merge_same_speaker_segments(raw, max_gap_sec=0.6)
    assert len(merged) == 3
    assert merged[0] == SpeakerSegment(start=0.5, end=4.0, speaker="SPEAKER_01")
    assert merged[1] == SpeakerSegment(start=4.7, end=6.0, speaker="SPEAKER_01")
    assert merged[2] == SpeakerSegment(start=6.1, end=7.5, speaker="SPEAKER_02")


def test_filter_short_segments_and_reconnect_interrupted_speaker() -> None:
    # A 0.20s noise blip from SPEAKER_02 sits inside SPEAKER_01's utterance
    raw = [
        SpeakerSegment(start=1.0, end=3.0, speaker="SPEAKER_01"),
        SpeakerSegment(start=3.1, end=3.3, speaker="SPEAKER_02"),  # 0.2s < 0.35s -> drop
        SpeakerSegment(start=3.4, end=5.0, speaker="SPEAKER_01"),  # gap from 3.0 is 0.4 <= 0.6
    ]
    turns = postprocess_segments(raw, audio_duration=10.0)
    assert len(turns) == 1
    assert turns[0].speaker == "SPEAKER_01"
    assert turns[0].start == pytest.approx(1.0)
    assert turns[0].end == pytest.approx(5.0)


def test_short_initial_fragment_saved_by_first_merge() -> None:
    raw = [
        SpeakerSegment(start=1.0, end=1.2, speaker="SPEAKER_01"),  # 0.2s, but followed closely
        SpeakerSegment(start=1.35, end=2.5, speaker="SPEAKER_01"),
    ]
    turns = postprocess_segments(raw, audio_duration=5.0)
    assert len(turns) == 1
    assert turns[0].start == pytest.approx(1.0)
    assert turns[0].end == pytest.approx(2.5)


def test_filter_short_segments_standalone() -> None:
    segs = [
        SpeakerSegment(0.0, 0.34, "SPEAKER_01"),
        SpeakerSegment(1.0, 1.35, "SPEAKER_02"),
    ]
    kept = filter_short_segments(segs, min_duration_sec=0.35)
    assert kept == [SpeakerSegment(1.0, 1.35, "SPEAKER_02")]


def test_padding_clamped_to_file_and_neighbor_midpoints() -> None:
    segs = [
        SpeakerSegment(start=0.05, end=2.0, speaker="SPEAKER_01"),
        SpeakerSegment(start=2.10, end=4.0, speaker="SPEAKER_02"),  # gap 0.10 -> midpoint 2.05
        SpeakerSegment(start=5.00, end=5.95, speaker="SPEAKER_03"),  # clamped at 6.0 right
    ]
    bounds = compute_padded_bounds(segs, audio_duration=6.0, padding_sec=0.15)
    assert bounds[0] == pytest.approx((0.0, 2.05))
    assert bounds[1] == pytest.approx((2.05, 4.15))
    assert bounds[2] == pytest.approx((4.85, 6.0))


def test_padding_overlapping_speakers_does_not_expand_into_neighbor() -> None:
    segs = [
        SpeakerSegment(start=1.0, end=3.0, speaker="SPEAKER_01"),
        SpeakerSegment(start=2.5, end=5.0, speaker="SPEAKER_02"),
    ]
    bounds = compute_padded_bounds(segs, audio_duration=10.0, padding_sec=0.15)
    assert bounds[0] == pytest.approx((0.85, 3.0))
    assert bounds[1] == pytest.approx((2.5, 5.15))


def test_split_long_span_balances_chunks() -> None:
    # Under max_chunk_sec -> single chunk
    assert split_long_span(0.0, 29.5) == ((0.0, 29.5),)

    # 32s (> 30s) -> 2 balanced chunks of 16s
    chunks_32 = split_long_span(10.0, 42.0, max_chunk_sec=30.0, target_chunk_sec=25.0)
    assert len(chunks_32) == 2
    assert chunks_32[0] == pytest.approx((10.0, 26.0))
    assert chunks_32[1] == pytest.approx((26.0, 42.0))

    # 60s -> 3 balanced chunks of 20s
    chunks_60 = split_long_span(0.0, 60.0, max_chunk_sec=30.0, target_chunk_sec=25.0)
    assert len(chunks_60) == 3
    for c_start, c_end in chunks_60:
        assert c_end - c_start == pytest.approx(20.0)
    assert chunks_60[0][0] == 0.0
    assert chunks_60[-1][1] == 60.0


def test_postprocess_long_monologue_and_six_speakers() -> None:
    raw = [
        SpeakerSegment(0.0, 65.0, "SPEAKER_01"),
        SpeakerSegment(66.0, 70.0, "SPEAKER_02"),
        SpeakerSegment(71.0, 75.0, "SPEAKER_03"),
        SpeakerSegment(76.0, 80.0, "SPEAKER_04"),
        SpeakerSegment(81.0, 85.0, "SPEAKER_05"),
        SpeakerSegment(86.0, 90.0, "SPEAKER_06"),
    ]
    turns = postprocess_segments(raw, audio_duration=91.0)
    assert len(turns) == 6
    assert [t.speaker for t in turns] == [f"SPEAKER_0{i}" for i in range(1, 7)]
    # 65.15s padded monologue -> 3 chunks (~21.7s each), all <= 25s
    assert len(turns[0].chunks) == 3
    for c_start, c_end in turns[0].chunks:
        assert (c_end - c_start) <= 25.0 + 1e-6


def test_join_chunk_texts() -> None:
    assert join_chunk_texts(["  Привет, ", "", "  как дела?  ", "   "]) == "Привет, как дела?"
