---
name: diarize
description: >-
  Offline speaker diarization and bilingual (RU + EN) transcription of meeting audio/video
  recordings using the local `diarize` CLI (`meetki`). Use whenever the user asks to transcribe,
  diarize, decode, or summarize a meeting recording, voice memo, call, or video file
  (.m4a, .mp3, .wav, .ogg, .flac, .mp4, .mkv, .webm) — расшифровка записей встреч,
  транскрибация аудио и видео, диаризация спикеров, протокол и саммари созвона.
---

# `diarize` — Offline Meeting Diarization & Bilingual (RU + EN) Transcription

Use the local `diarize` CLI (`meetki`) to convert audio/video recordings into speaker-attributed
Markdown/JSON transcripts offline on macOS Apple Silicon (peak RAM < 4 GB).

## Workflow

1. **Run `diarize` on the input recording:**
   ```bash
   diarize "<audio_path>" --output "<output_dir>/<name>.transcript.md"
   ```
   - If the user mentioned the number of participants (e.g. 5 or 6 people), pass `--speakers <N>`
     for cleaner clustering:
     ```bash
     diarize "<audio_path>" --speakers 6 --output "<output_dir>/<name>.transcript.md"
     ```
   - If speaker names are already known from a previous run, pass `--speaker-map`:
     ```bash
     diarize "<audio_path>" --speaker-map "SPEAKER_01=Влад,SPEAKER_02=Алексей"
     ```
   - Default backends (`--diarizer sherpa --stt gigaam-v4`) run fast on CPU (~25× realtime, < 1 GB
     RAM) with RU + EN code-switching and punctuation.
   - If the user explicitly asks for maximum RU + EN technical vocabulary accuracy and `[mlx]` is
     installed (`diarize doctor` shows `[mlx]: installed`), use `--stt qwen3-1.7b` (or `qwen3-0.6b`)
     and pass domain terms / names via `--prompt "Kubernetes, gRPC, ..."` .
   - If structured JSON is also needed, add `--format both` (or `--format json`).

2. **Inspect the compact `stdout` summary first:**
   - `diarize` intentionally writes the full transcript to disk and prints only a compact summary
     (≤ 20 lines) to `stdout`: output path, audio duration, timing, peak RAM, and each
     `SPEAKER_XX`'s speaking share plus a sample quote.
   - Do **not** run `cat` on the `.transcript.md` in the shell (a 1-hour meeting is 40–60 KB and
     wastes context).

3. **Build meeting notes / summary / Action Items (when requested):**
   - Identify who each `SPEAKER_XX` is using the sample quotes in the `stdout` summary and user
     context (if ambiguous, ask the user briefly or keep `SPEAKER_XX` labels clearly noted).
   - Read the generated `.transcript.md` using your file-reading tool.
   - Produce the requested summary (decisions, action items with owners, key positions per speaker).

4. **Handling missing models in an offline sandbox:**
   - `diarize` always reads models offline from the standard Hugging Face cache
     (`~/.cache/huggingface/hub`) without touching `~/.cache/huggingface/token`.
   - If `diarize` fails with a cache/network error (`Запустите diarize warmup вне песочницы`):
     - Do **not** retry in a loop inside the offline sandbox.
     - Ask the user to run `diarize warmup` (or `diarize warmup --stt <model>` for optional
       models) in their regular terminal, or run `diarize doctor` to inspect which weights are
       missing.

5. **Privacy & Git hygiene:**
   - Meeting recordings and transcripts are confidential.
   - Never commit audio files or `*.transcript.md` / `*.transcript.json` files to Git.
