"""Base interfaces and data structures for speaker diarization backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SpeakerSegment:
    """A single speaker turn with start/end timestamps in seconds."""

    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class BaseDiarizer(ABC):
    """Abstract interface implemented by all diarization backends."""

    name: str

    @abstractmethod
    def warmup(self) -> None:
        """Ensure all required model weights are downloaded into the HF cache."""

    @abstractmethod
    def diarize(
        self,
        wav_path: Path,
        *,
        num_speakers: int = 0,
        threshold: float = 0.5,
        quiet: bool = False,
    ) -> list[SpeakerSegment]:
        """Run diarization on a 16 kHz mono WAV file and return ordered segments."""
