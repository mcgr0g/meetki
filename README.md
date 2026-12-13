# meetki (`diarize`)

Offline speaker diarization and bilingual (RU + EN) meeting transcription CLI for macOS (Apple Silicon).

Designed to process 1–3 hour meetings with 5–6+ speakers **strictly under 4.0 GB peak RAM** by isolating diarization (Phase 1) and chunked STT (Phase 2) in separate `spawn` processes, using the standard Hugging Face CLI cache (`~/.cache/huggingface/hub`) for 100% offline execution inside AI-agent sandboxes.

---

## Prerequisites

- macOS on Apple Silicon (`arm64`)
- Python `3.11–3.13` managed via [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` / `ffprobe`:
  ```bash
  brew install ffmpeg
  ```

---

## Installation & Updates (GitHub only)

`meetki` is a private tool distributed directly from GitHub via `uv tool` (no PyPI publishing).

### Base install (lightweight, ~0.9 GB peak RAM — `sherpa-onnx` + `GigaAM-v4`)

```bash
uv tool install git+ssh://git@github.com/mcgr0g/meetki.git
```

### With optional `[mlx]` backend (`Qwen3-ASR-0.6B/1.7B-8bit` + `--prompt`)

```bash
uv tool install "meetki[mlx] @ git+ssh://git@github.com/mcgr0g/meetki.git"
```

### With optional `[senko]` CoreML diarizer

```bash
uv tool install "meetki[mlx,senko] @ git+ssh://git@github.com/mcgr0g/meetki.git"
```

### Updating on your work / home Mac

```bash
uv tool upgrade meetki
```

---

## First-Time Model Warmup

Run once in a regular terminal (with network access; respects system `HTTP_PROXY` / `HTTPS_PROXY`) to populate the standard Hugging Face cache (`~/.cache/huggingface/hub`):

```bash
# Default models (sherpa-onnx pyannote-3.0 + CAM++ & GigaAM-v4 E2E RNNT int8)
diarize warmup

# Optional: also cache GigaAM-v4 CTC
diarize warmup --all

# Optional (if [mlx] extra is installed):
diarize warmup --stt qwen3-1.7b

# Verify environment & cached models
diarize doctor
```

After warmup, `diarize <audio>` runs **100% offline** (including inside `enclave` / AGY sandboxes without network access or `~/.cache/huggingface/token` read permission).

---

## Connecting the Agent Skill (`diarize`)

The `SKILL.md` file is bundled directly inside the `meetki` package, so you do **not** need to clone this repository on a second Mac:

```bash
# Install the skill for both T3 Code + Antigravity (~/.gemini/config/skills/diarize)
# and oh-my-pi / omp.sh (~/.omp/agent/skills/diarize):
diarize install-skill

# Or install selectively:
diarize install-skill --agy
diarize install-skill --omp
```

After upgrading `meetki` (`uv tool upgrade meetki`), re-run `diarize install-skill` to refresh the installed skill file.

---

## Usage

```bash
# Basic transcription (writes meeting.transcript.md, prints <=20-line summary to stdout)
diarize meeting.m4a

# Specify exact speaker count (recommended for 5–6+ participants)
diarize meeting.m4a --speakers 6

# Rename speakers and export both Markdown and JSON
diarize meeting.m4a -s 4 --format both --speaker-map "SPEAKER_01=Влад,SPEAKER_02=Алексей"

# Use faster CTC variant or Qwen3-ASR with custom vocabulary prompt ([mlx])
diarize meeting.m4a --stt gigaam-v4-ctc
diarize meeting.m4a --stt qwen3-1.7b --prompt "Kubernetes, gRPC, ClickHouse, Влад, Алексей"
```

### Key Flags

| Flag | Default | Description |
| --- | --- | --- |
| `-s, --speakers INT` | `0` | Exact number of speakers (`0` = auto-detect via `--threshold`) |
| `--threshold FLOAT` | `0.5` | Clustering threshold for `sherpa-onnx` when `--speakers 0` |
| `--stt` | `gigaam-v4` | `gigaam-v4`, `gigaam-v4-ctc`, `qwen3-0.6b`, `qwen3-1.7b` |
| `--diarizer` | `sherpa` | `sherpa` (default CPU ONNX) or `senko` (optional CoreML) |
| `--mer-cos FLOAT` | `0.875` | Cosine merge threshold for `--diarizer senko` |
| `-p, --prompt TEXT` | — | Vocabulary/context prompt (passed to Qwen3-ASR and recorded in MD header) |
| `-o, --output PATH` | `<dir>/<stem>.transcript.md` | Output file path |
| `-f, --format` | `md` | Output format on disk: `md`, `json`, or `both` |
| `--speaker-map TEXT` | — | Rename speakers: `"SPEAKER_01=Name1,SPEAKER_02=Name2"` |
| `-q, --quiet` | `false` | Suppress progress logs on `stderr` |

---

## Choosing a Backend

### Speech-to-Text (`--stt`)

| Backend | Extra | Peak RAM | `--prompt` | Best for |
| --- | --- | --- | --- | --- |
| `gigaam-v4` *(default)* | built-in | ~0.5 GB | No | Fast (~25× realtime) CPU transcription of Russian meetings with punctuation and everyday English terms |
| `gigaam-v4-ctc` | built-in | ~0.4 GB | No | Fastest lightweight CTC alternative when speed matters most |
| `qwen3-0.6b` | `[mlx]` | ~1.5–2 GB | Yes | Lighter Apple Silicon GPU option with custom vocabulary prompting |
| `qwen3-1.7b` | `[mlx]` | ~2.5–3.2 GB | Yes | Dense RU + EN code-switching, heavy technical jargon, internal service names, and speaker name biasing via `--prompt` |

If `gigaam-v4` already gives clean results on your meetings, you do not need to install `[mlx]`. Add `[mlx]` when meetings mix Russian and English heavily within the same sentence or rely on domain-specific terminology that benefits from `--prompt`.

### Diarization (`--diarizer`)

- **`sherpa` *(default)*** — CPU ONNX (`pyannote-segmentation-3.0` + `CAM++`), no `torch` dependency, ~0.85 GB peak RAM on 30-min audio, supports both auto-detection (`--speakers 0`) and fixed speaker counts (`--speakers N` for 5–6+ participants).
- **`senko` *(`[senko]` extra)*** — CoreML-accelerated diarization on Apple Silicon (`--mer-cos` merge threshold, default `0.875`); faster on long recordings, but pulls `torch` into the environment.

---

## Benchmarks (Apple Silicon)

Measured 100% offline on **Apple M5** with default backends (`--diarizer sherpa --stt gigaam-v4`, isolated `spawn` phases):

| Audio length | Speakers / Segments | Phase 1: Diarization (`sherpa`) | Phase 2: STT (`gigaam-v4` int8) | Total time (speed) | Overall Peak RAM |
| --- | --- | --- | --- | --- | --- |
| `00:30:20` (`.m4a`, RU + EN) | 3 / 364 | 55.4 s · **857 MB** RSS | 16.4 s · **467 MB** RSS | **72.4 s** (~25× realtime) | **857 MB** (hard cap: 4096 MB) |

---

## Development

```bash
uv sync
.venv/bin/pytest -v
.venv/bin/ruff check src tests
```

See [docs/architecture.md](./docs/architecture.md), [docs/models.md](./docs/models.md), and [AGENTS.md](./AGENTS.md) for pipeline details, pinned model revisions, and development rules.
