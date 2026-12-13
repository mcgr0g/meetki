# Architecture

`meetki` (`diarize`) is designed to diarize and transcribe 1–3 hour bilingual (Russian + English) meetings on Apple Silicon macOS while staying strictly under a **4.0 GB peak RAM** hard cap.

## Two-Phase Isolated Pipeline

```text
[Input media: .m4a / .mp3 / .mp4 / .ogg / .wav / ...]
        │
        ▼ (ffmpeg subprocess → tempfile.TemporaryDirectory()/norm_16k_mono.wav)
┌───────────────────────────────────────────────────────────┐
│ PHASE 1: Diarization (isolated `spawn` subprocess)        │
│  • default: sherpa-onnx (pyannote-seg-3.0 + CAM++ ONNX)   │
│    supports --speakers N (num_clusters=N) or auto (-1)    │
│  • optional [senko]: CoreML ANE/GPU (narcotic-sh/senko)   │
└───────────────────────────────────────────────────────────┘
        │  Output: list[SpeakerSegment(start, end, speaker)]
        │  Timeline post-processing (merge, filter, pad, chunk)
        │  ★ Subprocess exits → macOS reclaims 100% of Phase 1 RAM ★
        ▼
┌───────────────────────────────────────────────────────────┐
│ PHASE 2: Chunked STT (isolated `spawn` subprocess)        │
│  • reads slices via soundfile.SoundFile (seek + read)     │
│  • default: onnx-asr + GigaAM-v4 E2E int8 (RU + EN)       │
│  • optional [mlx]: mlx-audio + Qwen3-ASR (0.6B / 1.7B)    │
└───────────────────────────────────────────────────────────┘
        │
        ├──► Disk: <stem>.transcript.md (and/or .transcript.json)
        └──► stdout: compact summary (strictly ≤ 20 lines)
```

## Memory Guarantees (`memory.py` & `audio.py`)

1. **Never co-load Phase 1 and Phase 2 models:**
   - Each heavy ML phase runs inside `run_in_isolated_process()` using `multiprocessing.get_context("spawn")`.
   - Results and errors are serialized through a temporary pickle file inside `tempfile.TemporaryDirectory()` (avoiding macOS `Pipe` buffer deadlocks on large transcripts).
   - Each child reports its exact `ru_maxrss` (bytes on macOS, KiB on Linux) and elapsed wall-clock time via `PhaseResult`.
   - When Phase 1 exits, the OS reclaims 100% of ONNX / CoreML allocations before Phase 2 starts.
2. **O(1) audio slicing for STT:**
   - `normalized_audio()` streams any ffmpeg-supported container into a temporary `16000 Hz, mono, pcm_s16le` WAV and guarantees cleanup on both success and failure.
   - Phase 2 uses `WavSliceReader` (`soundfile.SoundFile` `seek` + `read`) to load only one `<= 25–30 s` chunk at a time.
3. **MLX Unified Memory hygiene:**
   - `QwenMlxTranscriber` calls `mlx.core.clear_cache()` and `gc.collect()` every `10` chunks (and in `finally`) to prevent Unified Memory growth on multi-hour recordings.

## Timeline Post-Processing (`postprocess.py`)

Raw diarization output on 5–6 speaker calls is often fragmented. `postprocess_segments()` applies five deterministic steps before Phase 2:

1. **Merge same-speaker pauses (`<= 0.6 s`):** eliminates chopped micro-phrases from the same speaker.
2. **Filter short noise bursts (`< 0.35 s`):** drops coughs, clicks, and cross-talk blips.
3. **Second merge pass (`<= 0.6 s`):** reconnects a speaker's turn if a short noise blip from another speaker was removed from the middle.
4. **Soft audio padding (`±0.15 s`):** expands each turn's STT read window (`audio_start`, `audio_end`) so leading/trailing consonants are not clipped, clamped to `[0.0, audio_duration]` and to the midpoint between neighboring speakers (never encroaching into adjacent speech). Logical display timestamps (`start`, `end`) remain untouched.
5. **Balanced long-monologue chunking (`> 30 s` → `~25 s`):** splits continuous monologues longer than `30 s` into equal sub-chunks (`<= 25 s` each) for constant STT memory; `join_chunk_texts()` reassembles them into a single transcript turn.

## CLI UX & Agent Context Contract (`formatter.py`, `cli.py`)

- Full transcripts are always written to disk (`.transcript.md` / `.transcript.json`).
- `stdout` prints only a compact summary (`<= 20` lines, even if 25+ speakers are detected): output paths, duration, per-phase time and peak RSS, and each speaker's speaking share with one representative quote.
- All progress bars (`tqdm`) and diagnostic logs go strictly to `stderr` (and are silenced by `--quiet`).
