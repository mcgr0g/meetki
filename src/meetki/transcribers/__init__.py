"""Speech-to-text (STT) transcription backends for `meetki`."""

from meetki.transcribers.base import BaseTranscriber, TranscriptSegment
from meetki.transcribers.gigaam_onnx import (
    GIGAAM_VARIANTS,
    GigaAMTranscriber,
    run_gigaam_transcription,
)
from meetki.transcribers.qwen_mlx import (
    QWEN_VARIANTS,
    MissingMlxDependencyError,
    QwenMlxTranscriber,
    run_qwen_transcription,
)

__all__ = [
    "BaseTranscriber",
    "GIGAAM_VARIANTS",
    "GigaAMTranscriber",
    "MissingMlxDependencyError",
    "QWEN_VARIANTS",
    "QwenMlxTranscriber",
    "TranscriptSegment",
    "run_gigaam_transcription",
    "run_qwen_transcription",
]
