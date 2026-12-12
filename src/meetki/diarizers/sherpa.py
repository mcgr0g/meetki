"""Default offline speaker diarizer powered by `sherpa-onnx` (pyannote-3.0 + CAM++)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from tqdm import tqdm

from meetki.audio import TARGET_SAMPLE_RATE, AudioError
from meetki.diarizers.base import BaseDiarizer, SpeakerSegment
from meetki.models_hub import (
    SHERPA_EMBEDDING_MODEL,
    SHERPA_SEGMENTATION_MODEL,
    ModelFileSpec,
    resolve_model_file,
)


def _default_num_threads() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def format_speaker_label(speaker_index: int) -> str:
    """Convert 0-based diarizer speaker index into `SPEAKER_01`-style label."""
    return f"SPEAKER_{speaker_index + 1:02d}"


class SherpaDiarizer(BaseDiarizer):
    """Offline speaker diarization via `sherpa-onnx` (no torch required)."""

    name = "sherpa"

    def __init__(
        self,
        *,
        segmentation_spec: ModelFileSpec = SHERPA_SEGMENTATION_MODEL,
        embedding_spec: ModelFileSpec = SHERPA_EMBEDDING_MODEL,
        num_threads: int | None = None,
        min_duration_on: float = 0.3,
        min_duration_off: float = 0.5,
        offline_only: bool = False,
    ) -> None:
        self.segmentation_spec = segmentation_spec
        self.embedding_spec = embedding_spec
        self.num_threads = num_threads if num_threads is not None else _default_num_threads()
        self.min_duration_on = min_duration_on
        self.min_duration_off = min_duration_off
        self.offline_only = offline_only

    def _resolve_weights(self, *, offline_only: bool) -> tuple[Path, Path]:
        seg_path = resolve_model_file(self.segmentation_spec, offline_only=offline_only)
        emb_path = resolve_model_file(self.embedding_spec, offline_only=offline_only)
        return seg_path, emb_path

    def warmup(self) -> None:
        self._resolve_weights(offline_only=False)

    def _build_config(
        self,
        seg_path: Path,
        emb_path: Path,
        *,
        num_speakers: int,
        threshold: float,
    ) -> sherpa_onnx.OfflineSpeakerDiarizationConfig:
        # sherpa-onnx uses num_clusters > 0 for fixed speaker count and -1 for threshold clustering.
        num_clusters = num_speakers if num_speakers > 0 else -1
        return sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(seg_path),
                ),
                num_threads=self.num_threads,
                debug=False,
                provider="cpu",
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(emb_path),
                num_threads=self.num_threads,
                debug=False,
                provider="cpu",
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=num_clusters,
                threshold=threshold,
            ),
            min_duration_on=self.min_duration_on,
            min_duration_off=self.min_duration_off,
        )

    def diarize(
        self,
        wav_path: Path,
        *,
        num_speakers: int = 0,
        threshold: float = 0.5,
        quiet: bool = False,
    ) -> list[SpeakerSegment]:
        wav = Path(wav_path)
        if not wav.is_file():
            raise FileNotFoundError(f"WAV file not found: {wav}")

        seg_path, emb_path = self._resolve_weights(offline_only=self.offline_only)
        config = self._build_config(
            seg_path,
            emb_path,
            num_speakers=num_speakers,
            threshold=threshold,
        )
        sd = sherpa_onnx.OfflineSpeakerDiarization(config)

        samples, sample_rate = sf.read(str(wav), dtype="float32", always_2d=False)
        if sample_rate != sd.sample_rate:
            raise AudioError(
                f"Expected {sd.sample_rate} Hz WAV (TARGET_SAMPLE_RATE={TARGET_SAMPLE_RATE}), "
                f"got {sample_rate} Hz: {wav}"
            )
        samples_arr = np.asarray(samples, dtype=np.float32)
        if samples_arr.ndim > 1:
            samples_arr = samples_arr.mean(axis=1, dtype=np.float32)
        if samples_arr.size == 0:
            return []

        pbar: tqdm | None = None
        last_processed = 0

        def _progress_callback(num_processed_chunks: int, num_total_chunks: int) -> int:
            nonlocal pbar, last_processed
            if quiet or num_total_chunks <= 0:
                return 0
            if pbar is None:
                pbar = tqdm(
                    total=num_total_chunks,
                    desc="Diarization",
                    unit="chunk",
                    file=sys.stderr,
                    leave=False,
                )
            delta = max(0, num_processed_chunks - last_processed)
            if delta:
                pbar.update(delta)
                last_processed = num_processed_chunks
            return 0

        try:
            raw_result = sd.process(samples_arr, callback=_progress_callback)
        finally:
            if pbar is not None:
                pbar.close()

        segments = [
            SpeakerSegment(
                start=float(seg.start),
                end=float(seg.end),
                speaker=format_speaker_label(int(seg.speaker)),
            )
            for seg in raw_result.sort_by_start_time()
        ]
        return segments


def run_sherpa_diarization(
    wav_path: str | Path,
    *,
    num_speakers: int = 0,
    threshold: float = 0.5,
    quiet: bool = False,
    num_threads: int | None = None,
    offline_only: bool = False,
) -> list[SpeakerSegment]:
    """Top-level picklable entry point for running Sherpa diarization in an isolated process."""
    diarizer = SherpaDiarizer(num_threads=num_threads, offline_only=offline_only)
    return diarizer.diarize(
        Path(wav_path),
        num_speakers=num_speakers,
        threshold=threshold,
        quiet=quiet,
    )
