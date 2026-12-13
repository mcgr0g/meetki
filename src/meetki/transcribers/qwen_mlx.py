"""Optional bilingual (RU + EN) STT backend powered by `mlx-audio` + Qwen3-ASR."""

from __future__ import annotations

import gc
import importlib
import inspect
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from tqdm import tqdm

from meetki.audio import WavSliceReader
from meetki.models_hub import (
    QWEN3_ASR_0_6B_MODEL,
    QWEN3_ASR_1_7B_MODEL,
    ModelSnapshotSpec,
    resolve_hf_snapshot,
)
from meetki.postprocess import PreparedTurn, join_chunk_texts
from meetki.transcribers.base import BaseTranscriber, TranscriptSegment

DEFAULT_CLEAR_CACHE_EVERY = 10

QWEN_VARIANTS: dict[str, ModelSnapshotSpec] = {
    "qwen3-0.6b": QWEN3_ASR_0_6B_MODEL,
    "qwen3-1.7b": QWEN3_ASR_1_7B_MODEL,
}


class MissingMlxDependencyError(ImportError):
    """Raised when `--stt qwen3-*` is requested without the optional `[mlx]` extra."""


def _import_mlx_backend() -> tuple[Any, Callable[[str], Any]]:
    """Lazily import `mlx.core` and `mlx_audio` STT loader."""
    try:
        mx = importlib.import_module("mlx.core")
        stt_mod = importlib.import_module("mlx_audio.stt")
    except ImportError as exc:
        raise MissingMlxDependencyError(
            "Optional backend `[mlx]` (`mlx-audio`) is not installed. "
            'Install it with `uv sync --extra mlx` or `uv tool install "meetki[mlx] @ ..."`.'
        ) from exc

    loader = getattr(stt_mod, "load", None)
    if loader is None:
        utils_mod = importlib.import_module("mlx_audio.stt.utils")
        loader = getattr(utils_mod, "load_model", None) or getattr(utils_mod, "load", None)
    if not callable(loader):
        raise MissingMlxDependencyError(
            "Installed `mlx-audio` does not expose `mlx_audio.stt.load` or `load_model`."
        )
    return mx, loader


def _extract_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    text = getattr(output, "text", None)
    if isinstance(text, str):
        return text
    if isinstance(output, dict) and isinstance(output.get("text"), str):
        return output["text"]
    return str(output) if output is not None else ""


def _build_generate_kwargs(generate_fn: Callable[..., Any], prompt: str | None) -> dict[str, Any]:
    if not prompt:
        return {}
    try:
        params = inspect.signature(generate_fn).parameters
    except (TypeError, ValueError):
        return {"prompt": prompt}

    if "prompt" in params:
        return {"prompt": prompt}
    if "context" in params:
        return {"context": prompt}
    if "initial_prompt" in params:
        return {"initial_prompt": prompt}
    return {}


class QwenMlxTranscriber(BaseTranscriber):
    """Chunked offline STT using `mlx-audio` + Qwen3-ASR (0.6B or 1.7B 8-bit)."""

    def __init__(
        self,
        *,
        variant: str = "qwen3-1.7b",
        clear_cache_every: int = DEFAULT_CLEAR_CACHE_EVERY,
        offline_only: bool = False,
    ) -> None:
        if variant not in QWEN_VARIANTS:
            supported = ", ".join(sorted(QWEN_VARIANTS))
            raise ValueError(f"Unsupported Qwen3-ASR variant {variant!r}. Choose from: {supported}")
        self.spec = QWEN_VARIANTS[variant]
        self.name = variant
        self.clear_cache_every = max(1, clear_cache_every)
        self.offline_only = offline_only

    def _resolve_snapshot_dir(self, *, offline_only: bool) -> Path:
        return resolve_hf_snapshot(
            self.spec.repo_id,
            revision=self.spec.revision,
            repo_type=self.spec.repo_type,
            allow_patterns=self.spec.allow_patterns,
            offline_only=offline_only,
        )

    def warmup(self) -> None:
        self._resolve_snapshot_dir(offline_only=False)

    def transcribe_turns(
        self,
        wav_path: Path,
        turns: Sequence[PreparedTurn],
        *,
        prompt: str | None = None,
        quiet: bool = False,
    ) -> list[TranscriptSegment]:
        if not turns:
            return []

        mx, load_stt = _import_mlx_backend()
        snapshot_dir = self._resolve_snapshot_dir(offline_only=self.offline_only)
        model = load_stt(str(snapshot_dir))

        generate_fn = getattr(model, "generate", None)
        if not callable(generate_fn):
            raise RuntimeError(f"Loaded MLX STT model {type(model).__name__} has no `generate()`.")
        gen_kwargs = _build_generate_kwargs(generate_fn, prompt)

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
        processed_chunks = 0
        try:
            with WavSliceReader(Path(wav_path)) as reader:
                for turn in turns:
                    chunk_texts: list[str] = []
                    for c_start, c_end in turn.chunks:
                        samples = reader.read_slice(c_start, c_end, dtype="float32")
                        if samples.size > 0:
                            out = generate_fn(samples, **gen_kwargs)
                            chunk_texts.append(_extract_text(out))
                        processed_chunks += 1
                        if processed_chunks % self.clear_cache_every == 0:
                            mx.clear_cache()
                            gc.collect()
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
            mx.clear_cache()
            gc.collect()
            if pbar is not None:
                pbar.close()

        return results


def run_qwen_transcription(
    wav_path: str | Path,
    turns: Sequence[PreparedTurn],
    *,
    variant: str = "qwen3-1.7b",
    prompt: str | None = None,
    quiet: bool = False,
    clear_cache_every: int = DEFAULT_CLEAR_CACHE_EVERY,
    offline_only: bool = False,
) -> list[TranscriptSegment]:
    """Top-level picklable entry point for running Qwen3-ASR MLX in an isolated process."""
    transcriber = QwenMlxTranscriber(
        variant=variant,
        clear_cache_every=clear_cache_every,
        offline_only=offline_only,
    )
    return transcriber.transcribe_turns(
        Path(wav_path),
        turns,
        prompt=prompt,
        quiet=quiet,
    )
