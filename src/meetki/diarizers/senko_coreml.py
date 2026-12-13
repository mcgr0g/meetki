"""Optional CoreML-accelerated speaker diarizer powered by `senko`."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any

from meetki.diarizers.base import BaseDiarizer, SpeakerSegment

DEFAULT_SENKO_MER_COS = 0.875


class MissingSenkoDependencyError(ImportError):
    """Raised when `--diarizer senko` is requested without the optional `[senko]` extra."""


def _import_senko() -> Any:
    try:
        return importlib.import_module("senko")
    except ImportError as exc:
        raise MissingSenkoDependencyError(
            "Optional backend `[senko]` is not installed. "
            'Install it with `uv sync --extra senko` or `uv tool install "meetki[senko] @ ..."`.'
        ) from exc


def _normalize_speaker_label(raw: Any, seen: dict[str, str]) -> str:
    key = str(raw)
    if key not in seen:
        seen[key] = f"SPEAKER_{len(seen) + 1:02d}"
    return seen[key]


class SenkoDiarizer(BaseDiarizer):
    """Speaker diarizer using `senko` with Apple Silicon CoreML acceleration."""

    name = "senko"

    def __init__(
        self,
        *,
        device: str = "coreml",
        mer_cos: float = DEFAULT_SENKO_MER_COS,
    ) -> None:
        self.device = device
        self.mer_cos = mer_cos

    def _create_diarizer(self, senko_mod: Any, *, quiet: bool) -> Any:
        diarizer_cls = getattr(senko_mod, "Diarizer", None)
        if diarizer_cls is None:
            raise MissingSenkoDependencyError("Installed `senko` does not expose `senko.Diarizer`.")

        kwargs: dict[str, Any] = {"device": self.device, "warmup": True, "quiet": quiet}
        try:
            params = inspect.signature(diarizer_cls).parameters
            if "mer_cos" in params:
                kwargs["mer_cos"] = self.mer_cos
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        except (TypeError, ValueError):
            pass
        return diarizer_cls(**kwargs)

    def warmup(self) -> None:
        senko_mod = _import_senko()
        self._create_diarizer(senko_mod, quiet=False)

    def diarize(
        self,
        wav_path: Path,
        *,
        num_speakers: int = 0,
        threshold: float = 0.5,
        quiet: bool = False,
    ) -> list[SpeakerSegment]:
        _ = (num_speakers, threshold)
        wav = Path(wav_path)
        if not wav.is_file():
            raise FileNotFoundError(f"WAV file not found: {wav}")

        senko_mod = _import_senko()
        engine = self._create_diarizer(senko_mod, quiet=quiet)

        diarize_fn = engine.diarize
        call_kwargs: dict[str, Any] = {}
        try:
            params = inspect.signature(diarize_fn).parameters
            if "generate_colors" in params:
                call_kwargs["generate_colors"] = False
            if "mer_cos" in params:
                call_kwargs["mer_cos"] = self.mer_cos
        except (TypeError, ValueError):
            pass

        result = diarize_fn(str(wav), **call_kwargs)
        raw_segments = (
            result.get("merged_segments")
            or result.get("raw_segments")
            or []
            if isinstance(result, dict)
            else result
        )

        seen_speakers: dict[str, str] = {}
        segments: list[SpeakerSegment] = []
        for item in raw_segments:
            if isinstance(item, dict):
                start = float(item["start"])
                end = float(item["end"])
                raw_spk = item["speaker"]
            else:
                start = float(item.start)
                end = float(item.end)
                raw_spk = item.speaker
            segments.append(
                SpeakerSegment(
                    start=start,
                    end=end,
                    speaker=_normalize_speaker_label(raw_spk, seen_speakers),
                )
            )
        segments.sort(key=lambda s: (s.start, s.end))
        return segments


def run_senko_diarization(
    wav_path: str | Path,
    *,
    num_speakers: int = 0,
    threshold: float = 0.5,
    mer_cos: float = DEFAULT_SENKO_MER_COS,
    quiet: bool = False,
) -> list[SpeakerSegment]:
    """Picklable entry point for running Senko CoreML diarization in an isolated process."""
    diarizer = SenkoDiarizer(device="coreml", mer_cos=mer_cos)
    return diarizer.diarize(
        Path(wav_path),
        num_speakers=num_speakers,
        threshold=threshold,
        quiet=quiet,
    )
