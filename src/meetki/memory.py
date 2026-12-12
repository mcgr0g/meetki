"""Process-level phase isolation (`spawn`) and peak RSS measurement."""

from __future__ import annotations

import gc
import multiprocessing
import pickle
import resource
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

T = TypeVar("T")

BYTES_PER_MIB = 1024 * 1024


class IsolatedPhaseError(RuntimeError):
    """Raised when a phase running in an isolated child process fails."""

    def __init__(
        self,
        message: str,
        *,
        remote_type: str | None = None,
        remote_traceback: str | None = None,
        exit_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.remote_type = remote_type
        self.remote_traceback = remote_traceback
        self.exit_code = exit_code


@dataclass(frozen=True)
class PhaseResult(Generic[T]):
    """Result and resource metrics of an isolated pipeline phase."""

    value: T
    peak_rss_bytes: int
    elapsed_sec: float

    @property
    def peak_rss_mb(self) -> float:
        return self.peak_rss_bytes / BYTES_PER_MIB


def get_current_peak_rss_bytes() -> int:
    """Return peak resident set size (RSS) of the current process in bytes."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports it in kilobytes.
    if sys.platform == "darwin":
        return int(rss)
    return int(rss) * 1024


def get_current_peak_rss_mb() -> float:
    """Return peak resident set size (RSS) of the current process in MiB."""
    return get_current_peak_rss_bytes() / BYTES_PER_MIB


def release_memory() -> None:
    """Trigger garbage collection and clear MLX cache if MLX is loaded."""
    gc.collect()
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None:
        clear_cache = getattr(mlx_core, "clear_cache", None)
        if callable(clear_cache):
            clear_cache()


def _worker_entry(
    result_path_str: str,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    result_path = Path(result_path_str)
    started = time.perf_counter()
    try:
        value = fn(*args, **kwargs)
        elapsed = time.perf_counter() - started
        peak_rss = get_current_peak_rss_bytes()
        payload: dict[str, Any] = {
            "ok": True,
            "value": value,
            "peak_rss_bytes": peak_rss,
            "elapsed_sec": elapsed,
        }
    except BaseException as exc:
        elapsed = time.perf_counter() - started
        payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
            "peak_rss_bytes": get_current_peak_rss_bytes(),
            "elapsed_sec": elapsed,
        }

    with result_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def run_in_isolated_process(
    fn: Callable[..., T],
    *args: Any,
    **kwargs: Any,
) -> PhaseResult[T]:
    """Run `fn(*args, **kwargs)` in a fresh `spawn` subprocess and return its result + peak RSS.

    Running each heavy ML phase (diarization, STT) in its own spawned process guarantees
    that macOS reclaims 100% of ONNX / CoreML / MLX memory when the phase exits.
    """
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="meetki_phase_") as tmp_dir:
        result_path = Path(tmp_dir) / "result.pkl"
        proc = ctx.Process(
            target=_worker_entry,
            args=(str(result_path), fn, args, kwargs),
        )
        proc.start()
        proc.join()

        if not result_path.is_file():
            raise IsolatedPhaseError(
                f"Isolated phase process exited unexpectedly with code {proc.exitcode}",
                exit_code=proc.exitcode,
            )

        with result_path.open("rb") as handle:
            payload = pickle.load(handle)

    if not payload.get("ok"):
        err_type = payload.get("error_type", "Exception")
        err_msg = payload.get("error_message", "")
        tb = payload.get("traceback")
        summary = f"{err_type}: {err_msg}" if err_msg else err_type
        raise IsolatedPhaseError(
            summary,
            remote_type=err_type,
            remote_traceback=tb,
            exit_code=proc.exitcode,
        )

    return PhaseResult(
        value=payload["value"],
        peak_rss_bytes=int(payload["peak_rss_bytes"]),
        elapsed_sec=float(payload["elapsed_sec"]),
    )
