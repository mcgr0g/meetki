"""Hugging Face Hub model resolution with sandbox-safe offline-first caching."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
)


class ModelNotCachedError(RuntimeError):
    """Raised when a required model is missing from the local HF cache and cannot be downloaded."""


@dataclass(frozen=True)
class ModelFileSpec:
    """Pinned single-file model artifact hosted on Hugging Face Hub."""

    repo_id: str
    filename: str
    revision: str | None = None
    repo_type: str | None = None


@dataclass(frozen=True)
class ModelSnapshotSpec:
    """Pinned repository snapshot hosted on Hugging Face Hub."""

    repo_id: str
    revision: str | None = None
    repo_type: str | None = None
    allow_patterns: tuple[str, ...] | None = None


# Default ungated ONNX models for Phase 1 diarization (sherpa-onnx)
SHERPA_SEGMENTATION_MODEL = ModelFileSpec(
    repo_id="csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
    filename="model.onnx",
    revision="9403a6902bb58e3d5ae8c7e77c3422de279db2e0",
)

SHERPA_EMBEDDING_MODEL = ModelFileSpec(
    repo_id="csukuangfj/speaker-embedding-models",
    filename="wespeaker_en_voxceleb_CAM++.onnx",
    revision="7829dca2f727a909e19d85983779c16db91a8f98",
)

# Default ungated bilingual (RU + EN) ONNX models for Phase 2 STT (onnx-asr / GigaAM-v4 E2E)
GIGAAM_V4_REPO_ID = "istupakov/gigaam-v4-onnx"
GIGAAM_V4_REVISION = "70b2e510c7d756ef5c4d6b98a74a9a8c53775ccf"

GIGAAM_V4_RNNT_INT8_FILES: tuple[ModelFileSpec, ...] = (
    ModelFileSpec(GIGAAM_V4_REPO_ID, "config.json", GIGAAM_V4_REVISION),
    ModelFileSpec(GIGAAM_V4_REPO_ID, "v4_rnnt_encoder.int8.onnx", GIGAAM_V4_REVISION),
    ModelFileSpec(GIGAAM_V4_REPO_ID, "v4_rnnt_e2e_decoder.int8.onnx", GIGAAM_V4_REVISION),
    ModelFileSpec(GIGAAM_V4_REPO_ID, "v4_rnnt_e2e_joint.int8.onnx", GIGAAM_V4_REVISION),
    ModelFileSpec(GIGAAM_V4_REPO_ID, "v4_rnnt_e2e_vocab.txt", GIGAAM_V4_REVISION),
)

GIGAAM_V4_CTC_INT8_FILES: tuple[ModelFileSpec, ...] = (
    ModelFileSpec(GIGAAM_V4_REPO_ID, "config.json", GIGAAM_V4_REVISION),
    ModelFileSpec(GIGAAM_V4_REPO_ID, "v4_ctc.int8.onnx", GIGAAM_V4_REVISION),
    ModelFileSpec(GIGAAM_V4_REPO_ID, "v4_ctc_e2e_vocab.txt", GIGAAM_V4_REVISION),
)

# Optional [mlx] bilingual STT models (Qwen3-ASR via mlx-audio)
QWEN3_ASR_0_6B_MODEL = ModelSnapshotSpec(
    repo_id="mlx-community/Qwen3-ASR-0.6B-8bit",
)

QWEN3_ASR_1_7B_MODEL = ModelSnapshotSpec(
    repo_id="mlx-community/Qwen3-ASR-1.7B-8bit",
)


def _format_offline_hint(target: str, cause: BaseException) -> str:
    return (
        f"Модель {target} не найдена в локальном кэше Hugging Face и недоступна для загрузки "
        f"({type(cause).__name__}). Запустите `diarize warmup` вне песочницы."
    )


def _is_network_or_offline_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (LocalEntryNotFoundError, OfflineModeIsEnabled, ConnectionError, TimeoutError),
    ):
        return True
    if isinstance(exc, HfHubHTTPError):
        return False
    # Covers httpx / httpx2 / httpcore / requests / OSError network blocks in sandboxes
    exc_name = type(exc).__name__
    if any(
        marker in exc_name
        for marker in ("ConnectError", "NetworkError", "Timeout", "ProxyError", "ReadError")
    ):
        return True
    if isinstance(exc, OSError) and exc.errno in (1, 13, 51, 60, 61, 64, 65):
        return True
    return False


def resolve_hf_file(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    repo_type: str | None = None,
    offline_only: bool = False,
) -> Path:
    """Resolve a file from the standard Hugging Face cache, downloading only if absent.

    Always tries `local_files_only=True, token=False` first so sandboxed runs never touch
    `~/.cache/huggingface/token` or make network requests when the file is already cached.
    """
    common_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
    }
    if revision is not None:
        common_kwargs["revision"] = revision
    if repo_type is not None:
        common_kwargs["repo_type"] = repo_type

    # 1. Local cache first — strictly without reading ~/.cache/huggingface/token
    try:
        local_path = hf_hub_download(**common_kwargs, local_files_only=True, token=False)
        return Path(local_path)
    except LocalEntryNotFoundError as cache_miss:
        if offline_only:
            raise ModelNotCachedError(
                _format_offline_hint(f"{repo_id}/{filename}", cache_miss)
            ) from cache_miss

    # 2. Fallback to online download (used by `diarize warmup` or first run outside sandbox)
    try:
        downloaded = hf_hub_download(**common_kwargs, local_files_only=False)
        return Path(downloaded)
    except PermissionError:
        # Sandbox blocked reading ~/.cache/huggingface/token — retry anonymously
        try:
            downloaded = hf_hub_download(**common_kwargs, local_files_only=False, token=False)
            return Path(downloaded)
        except Exception as exc:
            if _is_network_or_offline_error(exc) or isinstance(exc, PermissionError):
                raise ModelNotCachedError(
                    _format_offline_hint(f"{repo_id}/{filename}", exc)
                ) from exc
            raise
    except Exception as exc:
        if _is_network_or_offline_error(exc):
            raise ModelNotCachedError(
                _format_offline_hint(f"{repo_id}/{filename}", exc)
            ) from exc
        raise


def resolve_model_file(spec: ModelFileSpec, *, offline_only: bool = False) -> Path:
    """Resolve a `ModelFileSpec` via the standard Hugging Face cache."""
    return resolve_hf_file(
        repo_id=spec.repo_id,
        filename=spec.filename,
        revision=spec.revision,
        repo_type=spec.repo_type,
        offline_only=offline_only,
    )


def resolve_hf_snapshot(
    repo_id: str,
    *,
    revision: str | None = None,
    repo_type: str | None = None,
    allow_patterns: tuple[str, ...] | list[str] | None = None,
    offline_only: bool = False,
) -> Path:
    """Resolve a full or filtered repo snapshot from the standard Hugging Face cache."""
    common_kwargs: dict[str, Any] = {"repo_id": repo_id}
    if revision is not None:
        common_kwargs["revision"] = revision
    if repo_type is not None:
        common_kwargs["repo_type"] = repo_type
    if allow_patterns is not None:
        common_kwargs["allow_patterns"] = list(allow_patterns)

    try:
        local_dir = snapshot_download(**common_kwargs, local_files_only=True, token=False)
        return Path(local_dir)
    except LocalEntryNotFoundError as cache_miss:
        if offline_only:
            raise ModelNotCachedError(_format_offline_hint(repo_id, cache_miss)) from cache_miss

    try:
        downloaded_dir = snapshot_download(**common_kwargs, local_files_only=False)
        return Path(downloaded_dir)
    except PermissionError:
        try:
            downloaded_dir = snapshot_download(
                **common_kwargs, local_files_only=False, token=False
            )
            return Path(downloaded_dir)
        except Exception as exc:
            if _is_network_or_offline_error(exc) or isinstance(exc, PermissionError):
                raise ModelNotCachedError(_format_offline_hint(repo_id, exc)) from exc
            raise
    except Exception as exc:
        if _is_network_or_offline_error(exc):
            raise ModelNotCachedError(_format_offline_hint(repo_id, exc)) from exc
        raise


def resolve_model_files(
    specs: Sequence[ModelFileSpec],
    *,
    offline_only: bool = False,
) -> Path:
    """Resolve a set of files from one HF repo/revision and return their snapshot directory."""
    if not specs:
        raise ValueError("specs must not be empty")
    paths = [resolve_model_file(spec, offline_only=offline_only) for spec in specs]
    return paths[0].parent


def is_file_cached(spec: ModelFileSpec) -> bool:
    """Return True if `spec` is already present in the local Hugging Face cache."""
    try:
        resolve_model_file(spec, offline_only=True)
        return True
    except ModelNotCachedError:
        return False


def are_files_cached(specs: Sequence[ModelFileSpec]) -> bool:
    """Return True only if every file in `specs` is present in the local HF cache."""
    return all(is_file_cached(spec) for spec in specs)


def is_snapshot_cached(spec: ModelSnapshotSpec) -> bool:
    """Return True if `spec` is already present in the local Hugging Face cache."""
    try:
        resolve_hf_snapshot(
            repo_id=spec.repo_id,
            revision=spec.revision,
            repo_type=spec.repo_type,
            allow_patterns=spec.allow_patterns,
            offline_only=True,
        )
        return True
    except ModelNotCachedError:
        return False
