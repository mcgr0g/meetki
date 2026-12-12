"""Base interfaces and data structures for STT transcription backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from meetki.postprocess import PreparedTurn


@dataclass(frozen=True)
class TranscriptSegment:
    """A single transcribed speaker utterance."""

    start: float
    end: float
    speaker: str
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class BaseTranscriber(ABC):
    """Abstract interface implemented by all STT backends."""

    name: str

    @abstractmethod
    def warmup(self) -> None:
        """Ensure all required model weights are downloaded into the HF cache."""

    @abstractmethod
    def transcribe_turns(
        self,
        wav_path: Path,
        turns: Sequence[PreparedTurn],
        *,
        prompt: str | None = None,
        quiet: bool = False,
    ) -> list[TranscriptSegment]:
        """Transcribe post-processed speaker turns from a 16 kHz mono WAV in O(1) memory."""
