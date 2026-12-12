"""Audio inspection, normalization (16 kHz mono WAV), and O(1)-memory slicing."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1


class AudioError(RuntimeError):
    """Base error for audio probing, conversion, or reading failures."""


class FFmpegNotFoundError(AudioError):
    """Raised when `ffmpeg` or `ffprobe` is not available on PATH."""


def _find_binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise FFmpegNotFoundError(
            f"`{name}` not found on PATH. Install it on macOS with: brew install ffmpeg"
        )
    return path


def ensure_ffmpeg() -> tuple[str, str]:
    """Verify that both `ffmpeg` and `ffprobe` are installed and return their paths."""
    return _find_binary("ffmpeg"), _find_binary("ffprobe")


def get_audio_duration(path: str | Path) -> float:
    """Return media duration in seconds using `ffprobe`."""
    media_path = Path(path)
    if not media_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {media_path}")

    ffprobe = _find_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or "unknown ffprobe error"
        raise AudioError(f"ffprobe failed for {media_path}: {stderr}")

    raw = proc.stdout.strip()
    try:
        duration = float(raw)
    except ValueError as exc:
        raise AudioError(f"Could not parse duration from ffprobe output: {raw!r}") from exc

    if duration < 0 or not np.isfinite(duration):
        raise AudioError(f"Invalid duration reported by ffprobe: {duration}")
    return duration


def convert_to_wav_16k_mono(input_path: str | Path, output_path: str | Path) -> Path:
    """Stream-convert any ffmpeg-supported media file to 16 kHz mono s16le WAV."""
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = _find_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        "-ac",
        str(TARGET_CHANNELS),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or "unknown ffmpeg error"
        raise AudioError(f"ffmpeg conversion failed for {src}: {stderr}")

    if not dst.is_file():
        raise AudioError(f"ffmpeg succeeded but output WAV was not created: {dst}")
    return dst


@contextlib.contextmanager
def normalized_audio(input_path: str | Path) -> Iterator[Path]:
    """Convert `input_path` to a temporary 16 kHz mono WAV and always clean it up."""
    with tempfile.TemporaryDirectory(prefix="meetki_") as tmp_dir:
        wav_path = Path(tmp_dir) / "norm_16k_mono.wav"
        yield convert_to_wav_16k_mono(input_path, wav_path)


class WavSliceReader:
    """Random-access WAV reader that seeks and reads only requested time slices."""

    def __init__(self, wav_path: str | Path) -> None:
        self._path = Path(wav_path)
        self._sf: sf.SoundFile | None = None

    def __enter__(self) -> WavSliceReader:
        if not self._path.is_file():
            raise FileNotFoundError(f"WAV file not found: {self._path}")
        self._sf = sf.SoundFile(str(self._path), mode="r")
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        if self._sf is not None:
            self._sf.close()
            self._sf = None

    def _require_open(self) -> sf.SoundFile:
        if self._sf is None:
            raise AudioError("WavSliceReader is not open; use it as a context manager.")
        return self._sf

    @property
    def sample_rate(self) -> int:
        return int(self._require_open().samplerate)

    @property
    def frames(self) -> int:
        return int(self._require_open().frames)

    @property
    def duration(self) -> float:
        handle = self._require_open()
        return float(handle.frames) / float(handle.samplerate) if handle.samplerate else 0.0

    def read_slice(
        self,
        start_sec: float,
        end_sec: float,
        *,
        dtype: str = "float32",
    ) -> np.ndarray:
        """Read samples in `[start_sec, end_sec]` without loading the whole file."""
        handle = self._require_open()
        sr = handle.samplerate
        total_frames = handle.frames

        start_frame = max(0, min(total_frames, int(round(start_sec * sr))))
        end_frame = max(0, min(total_frames, int(round(end_sec * sr))))
        num_frames = end_frame - start_frame
        if num_frames <= 0:
            return np.empty(0, dtype=dtype)

        handle.seek(start_frame)
        data = handle.read(frames=num_frames, dtype=dtype, always_2d=False)
        return np.asarray(data, dtype=dtype)


def read_wav_slice(
    wav_path: str | Path,
    start_sec: float,
    end_sec: float,
    *,
    dtype: str = "float32",
) -> tuple[np.ndarray, int]:
    """Read a time slice `[start_sec, end_sec]` from a WAV file via `seek` + `read`."""
    with WavSliceReader(wav_path) as reader:
        samples = reader.read_slice(start_sec, end_sec, dtype=dtype)
        return samples, reader.sample_rate
