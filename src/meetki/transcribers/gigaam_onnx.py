"""Default bilingual (RU + EN) STT backend powered by `onnx-asr` + GigaAM-v4 E2E."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import onnx_asr
import onnxruntime as ort
from tqdm import tqdm

from meetki.audio import WavSliceReader
from meetki.models_hub import (
    GIGAAM_V4_CTC_INT8_FILES,
    GIGAAM_V4_RNNT_INT8_FILES,
    ModelFileSpec,
    resolve_model_files,
)
from meetki.postprocess import PreparedTurn, join_chunk_texts
from meetki.transcribers.base import BaseTranscriber, TranscriptSegment


@dataclass(frozen=True)
class GigaAMVariant:
    """Mapping from CLI `--stt` name to `onnx-asr` model configuration."""

    cli_name: str
    onnx_asr_name: str
    quantization: str
    files: tuple[ModelFileSpec, ...]


GIGAAM_VARIANTS: dict[str, GigaAMVariant] = {
    "gigaam-v4": GigaAMVariant(
        cli_name="gigaam-v4",
        onnx_asr_name="gigaam-v4-e2e-rnnt",
        quantization="int8",
        files=GIGAAM_V4_RNNT_INT8_FILES,
    ),
    "gigaam-v4-ctc": GigaAMVariant(
        cli_name="gigaam-v4-ctc",
        onnx_asr_name="gigaam-v4-e2e-ctc",
        quantization="int8",
        files=GIGAAM_V4_CTC_INT8_FILES,
    ),
}


def _default_num_threads() -> int:
    return max(1, min(4, os.cpu_count() or 1))


class GigaAMTranscriber(BaseTranscriber):
    """Chunked offline STT using `onnx-asr` and GigaAM-v4 E2E (RNNT or CTC, int8)."""

    def __init__(
        self,
        *,
        variant: str = "gigaam-v4",
        num_threads: int | None = None,
        offline_only: bool = False,
    ) -> None:
        if variant not in GIGAAM_VARIANTS:
            supported = ", ".join(sorted(GIGAAM_VARIANTS))
            raise ValueError(f"Unsupported GigaAM variant {variant!r}. Choose from: {supported}")
        self.variant = GIGAAM_VARIANTS[variant]
        self.name = self.variant.cli_name
        self.num_threads = num_threads if num_threads is not None else _default_num_threads()
        self.offline_only = offline_only

    def _resolve_snapshot_dir(self, *, offline_only: bool) -> Path:
        return resolve_model_files(self.variant.files, offline_only=offline_only)

    def warmup(self) -> None:
        self._resolve_snapshot_dir(offline_only=False)

    def _load_model(self, snapshot_dir: Path) -> onnx_asr.adapters.TextResultsAsrAdapter:
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.num_threads
        sess_options.inter_op_num_threads = 1
        return onnx_asr.load_model(
            self.variant.onnx_asr_name,
            path=snapshot_dir,
            quantization=self.variant.quantization,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

    def transcribe_turns(
        self,
        wav_path: Path,
        turns: Sequence[PreparedTurn],
        *,
        prompt: str | None = None,
        quiet: bool = False,
    ) -> list[TranscriptSegment]:
        # Note: GigaAM-v4 ONNX does not consume a text prompt; `prompt` is preserved in MD metadata.
        _ = prompt
        if not turns:
            return []

        wav = Path(wav_path)
        snapshot_dir = self._resolve_snapshot_dir(offline_only=self.offline_only)
        model = self._load_model(snapshot_dir)

        total_chunks = sum(len(turn.chunks) for turn in turns)
        pbar: tqdm | None = None
        if not quiet and total_chunks > 0:
            pbar = tqdm(
                total=total_chunks,
                desc=f"STT ({self.name})",
                unit="chunk",
                file=sys.stderr,
                leave=False,
            )

        results: list[TranscriptSegment] = []
        try:
            with WavSliceReader(wav) as reader:
                sr = reader.sample_rate
                for turn in turns:
                    chunk_texts: list[str] = []
                    for c_start, c_end in turn.chunks:
                        samples = reader.read_slice(c_start, c_end, dtype="float32")
                        if samples.size > 0:
                            recognized = model.recognize(samples, sample_rate=sr)
                            if isinstance(recognized, str):
                                chunk_texts.append(recognized)
                        if pbar is not None:
                            pbar.update(1)

                    text = join_chunk_texts(chunk_texts)
                    if text:
                        results.append(
                            TranscriptSegment(
                                start=turn.start,
                                end=turn.end,
                                speaker=turn.speaker,
                                text=text,
                            )
                        )
        finally:
            if pbar is not None:
                pbar.close()

        return results


def run_gigaam_transcription(
    wav_path: str | Path,
    turns: Sequence[PreparedTurn],
    *,
    variant: str = "gigaam-v4",
    prompt: str | None = None,
    quiet: bool = False,
    num_threads: int | None = None,
    offline_only: bool = False,
) -> list[TranscriptSegment]:
    """Top-level picklable entry point for running GigaAM-v4 STT in an isolated process."""
    transcriber = GigaAMTranscriber(
        variant=variant,
        num_threads=num_threads,
        offline_only=offline_only,
    )
    return transcriber.transcribe_turns(
        Path(wav_path),
        turns,
        prompt=prompt,
        quiet=quiet,
    )
