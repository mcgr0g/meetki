"""Speech-to-text (STT) transcription backends for `meetki`."""

from meetki.transcribers.base import BaseTranscriber, TranscriptSegment
from meetki.transcribers.gigaam_onnx import (
    GIGAAM_VARIANTS,
    GigaAMTranscriber,
    run_gigaam_transcription,
)

__all__ = [
    "BaseTranscriber",
    "GIGAAM_VARIANTS",
    "GigaAMTranscriber",
    "TranscriptSegment",
    "run_gigaam_transcription",
]
