# meetki (`diarize`)

Offline speaker diarization and bilingual (RU + EN) meeting transcription CLI for macOS (Apple Silicon).

See [ROADMAP.md](./ROADMAP.md) for the architecture and implementation plan.

## Benchmarks (Apple Silicon)

Measured offline on **Apple M5** with default backends (`--diarizer sherpa --stt gigaam-v4`, isolated `spawn` phases):

| Audio length | Speakers / Segments | Phase 1: Diarization (`sherpa`) | Phase 2: STT (`gigaam-v4` int8) | Total time (speed) | Overall Peak RAM |
| --- | --- | --- | --- | --- | --- |
| `00:30:20` (`.m4a`, RU + EN) | 3 / 364 | 55.4 s · **857 MB** RSS | 16.4 s · **467 MB** RSS | **72.4 s** (~25× realtime) | **857 MB** (hard cap: 4096 MB) |
