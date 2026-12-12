"""Unit tests for `meetki.memory`."""

from __future__ import annotations

import os

import pytest

from meetki.memory import (
    IsolatedPhaseError,
    get_current_peak_rss_bytes,
    get_current_peak_rss_mb,
    release_memory,
    run_in_isolated_process,
)


def _add_numbers(a: int, b: int, *, multiplier: int = 1) -> int:
    return (a + b) * multiplier


def _return_pid() -> int:
    return os.getpid()


def _allocate_buffer(megabytes: int) -> int:
    size = megabytes * 1024 * 1024
    buf = bytearray(size)
    # Touch one byte per 4 KiB page so the OS commits resident pages.
    for i in range(0, size, 4096):
        buf[i] = 1
    return len(buf)


def _failing_worker(message: str) -> None:
    raise ValueError(message)


def test_run_in_isolated_process_returns_value_and_metrics() -> None:
    result = run_in_isolated_process(_add_numbers, 3, 4, multiplier=5)
    assert result.value == 35
    assert result.peak_rss_bytes > 0
    assert result.peak_rss_mb > 0
    assert result.elapsed_sec >= 0.0


def test_run_in_isolated_process_uses_separate_pid() -> None:
    child = run_in_isolated_process(_return_pid)
    assert child.value != os.getpid()


def test_run_in_isolated_process_measures_peak_rss() -> None:
    result = run_in_isolated_process(_allocate_buffer, 32)
    assert result.value == 32 * 1024 * 1024
    assert result.peak_rss_mb >= 32.0


def test_run_in_isolated_process_propagates_errors() -> None:
    with pytest.raises(IsolatedPhaseError, match="ValueError: bad input") as exc_info:
        run_in_isolated_process(_failing_worker, "bad input")
    assert exc_info.value.remote_type == "ValueError"
    assert exc_info.value.remote_traceback is not None
    assert "_failing_worker" in exc_info.value.remote_traceback


def test_current_rss_and_release_memory() -> None:
    assert get_current_peak_rss_bytes() > 0
    assert get_current_peak_rss_mb() > 0
    release_memory()
