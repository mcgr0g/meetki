"""Unit tests for `meetki.models_hub`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from meetki.models_hub import (
    ModelFileSpec,
    ModelNotCachedError,
    is_file_cached,
    resolve_hf_file,
    resolve_model_file,
)


def test_resolve_hf_file_uses_local_cache_with_token_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_file = tmp_path / "model.onnx"
    fake_file.write_bytes(b"onnx")
    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(fake_file)

    monkeypatch.setattr("meetki.models_hub.hf_hub_download", fake_download)

    result = resolve_hf_file("org/repo", "model.onnx", revision="abc123")
    assert result == fake_file
    assert len(calls) == 1
    assert calls[0]["local_files_only"] is True
    assert calls[0]["token"] is False
    assert calls[0]["revision"] == "abc123"


def test_resolve_hf_file_offline_only_raises_warmup_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_download(**kwargs: Any) -> str:
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr("meetki.models_hub.hf_hub_download", fake_download)

    with pytest.raises(ModelNotCachedError, match="diarize warmup"):
        resolve_hf_file("org/repo", "model.onnx", offline_only=True)


def test_resolve_hf_file_permission_error_retries_with_token_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_file = tmp_path / "model.onnx"
    fake_file.write_bytes(b"onnx")
    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise LocalEntryNotFoundError("miss")
        if "token" not in kwargs:
            raise PermissionError("blocked ~/.cache/huggingface/token")
        return str(fake_file)

    monkeypatch.setattr("meetki.models_hub.hf_hub_download", fake_download)

    result = resolve_hf_file("org/repo", "model.onnx")
    assert result == fake_file
    assert len(calls) == 3
    assert calls[0]["local_files_only"] is True and calls[0]["token"] is False
    assert calls[1]["local_files_only"] is False and "token" not in calls[1]
    assert calls[2]["local_files_only"] is False and calls[2]["token"] is False


def test_resolve_hf_file_network_error_raises_warmup_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_download(**kwargs: Any) -> str:
        if kwargs.get("local_files_only"):
            raise LocalEntryNotFoundError("miss")
        raise ConnectionError("network disabled in sandbox")

    monkeypatch.setattr("meetki.models_hub.hf_hub_download", fake_download)

    with pytest.raises(ModelNotCachedError, match="diarize warmup"):
        resolve_hf_file("org/repo", "model.onnx")


def test_is_file_cached(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    spec = ModelFileSpec(repo_id="org/repo", filename="model.onnx")
    fake_file = tmp_path / "model.onnx"
    fake_file.write_bytes(b"onnx")

    monkeypatch.setattr("meetki.models_hub.hf_hub_download", lambda **kw: str(fake_file))
    assert is_file_cached(spec) is True
    assert resolve_model_file(spec, offline_only=True) == fake_file

    def raise_miss(**kw: Any) -> str:
        raise LocalEntryNotFoundError("miss")

    monkeypatch.setattr("meetki.models_hub.hf_hub_download", raise_miss)
    assert is_file_cached(spec) is False
