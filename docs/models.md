# Models & Hugging Face Cache

All model weights are stored in the **standard Hugging Face CLI cache** (`~/.cache/huggingface/hub`, or `HF_HOME` / `HF_HUB_CACHE`). `meetki` never creates custom model directories.

## Pinned Model Catalog (`models_hub.py`)

### Phase 1 — Diarization

| Backend | Extra | Repo ID | Artifact(s) | Pinned Revision |
| --- | --- | --- | --- | --- |
| `sherpa` *(default)* | built-in | `csukuangfj/sherpa-onnx-pyannote-segmentation-3-0` | `model.onnx` | `9403a6902bb58e3d5ae8c7e77c3422de279db2e0` |
| `sherpa` *(default)* | built-in | `csukuangfj/speaker-embedding-models` | `wespeaker_en_voxceleb_CAM++.onnx` | `7829dca2f727a909e19d85983779c16db91a8f98` |
| `senko` | `[senko]` | Managed by `senko` (`device="coreml"`) | CoreML weights | — |

### Phase 2 — Bilingual STT (RU + EN)

| Backend | Extra | Repo ID | Artifact(s) | Pinned Revision |
| --- | --- | --- | --- | --- |
| `gigaam-v4` *(default)* | built-in | `istupakov/gigaam-v4-onnx` | `config.json`, `v4_rnnt_encoder.int8.onnx`, `v4_rnnt_e2e_decoder.int8.onnx`, `v4_rnnt_e2e_joint.int8.onnx`, `v4_rnnt_e2e_vocab.txt` | `70b2e510c7d756ef5c4d6b98a74a9a8c53775ccf` |
| `gigaam-v4-ctc` | built-in | `istupakov/gigaam-v4-onnx` | `config.json`, `v4_ctc.int8.onnx`, `v4_ctc_e2e_vocab.txt` | `70b2e510c7d756ef5c4d6b98a74a9a8c53775ccf` |
| `qwen3-0.6b` | `[mlx]` | `mlx-community/Qwen3-ASR-0.6B-8bit` | Full snapshot | latest |
| `qwen3-1.7b` | `[mlx]` | `mlx-community/Qwen3-ASR-1.7B-8bit` | Full snapshot | latest |

All default models are **ungated**, so `diarize warmup` works on a fresh Mac without `hf auth login`.

## Sandbox-Safe Offline Resolution

When AI agents invoke `diarize` inside restricted sandboxes (`enclave`, AGY sandbox), network access is disabled and reading `~/.cache/huggingface/token` may raise `PermissionError`.

`models_hub.py` handles this deterministically:

1. **Local cache first:** calls `hf_hub_download(..., local_files_only=True, token=False)` (or `snapshot_download`) so cached models load instantaneously with zero network calls and without touching `~/.cache/huggingface/token`.
2. **Online fallback:** on a cache miss (e.g. during `diarize warmup` outside a sandbox), falls back to `local_files_only=False`. If reading the token file raises `PermissionError`, retries anonymously with `token=False`.
3. **Clear offline error:** if download fails due to sandbox network restrictions, raises `ModelNotCachedError` instructing the user to run `diarize warmup` outside the sandbox.

Because `istupakov/gigaam-v4-onnx` hosts both `rnnt` and `ctc` files in the same repository, `resolve_model_files()` and `are_files_cached()` verify every required filename individually to prevent false positives between variants.

## Adding a New Backend

- **New diarizer:** subclass `BaseDiarizer` in `src/meetki/diarizers/`, add a top-level picklable `run_<name>_diarization(...)` function (required for `spawn`), register its CLI name in `src/meetki/cli.py`, and add any heavy/platform-specific package under `[project.optional-dependencies]` in `pyproject.toml`.
- **New STT backend:** subclass `BaseTranscriber` in `src/meetki/transcribers/`, read audio chunk-by-chunk via `WavSliceReader` (`O(1)` memory), resolve weights via `models_hub.py`, expose a picklable `run_<name>_transcription(...)` entry point, and wire it into `cli.py` (`run`, `warmup`, `doctor`).
