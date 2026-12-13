"""CLI entry point for the `diarize` command (`run`, `warmup`, `doctor`)."""

from __future__ import annotations

import argparse
import importlib.resources
import importlib.util
import platform
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import constants as hf_constants

from meetki import __version__
from meetki.audio import (
    AudioError,
    FFmpegNotFoundError,
    ensure_ffmpeg,
    get_audio_duration,
    normalized_audio,
)
from meetki.diarizers.senko_coreml import (
    DEFAULT_SENKO_MER_COS,
    MissingSenkoDependencyError,
    SenkoDiarizer,
    run_senko_diarization,
)
from meetki.diarizers.sherpa import SherpaDiarizer, run_sherpa_diarization
from meetki.formatter import (
    RunMetadata,
    apply_speaker_map,
    parse_speaker_map,
    render_json,
    render_markdown,
    render_stdout_summary,
)
from meetki.memory import IsolatedPhaseError, run_in_isolated_process
from meetki.models_hub import (
    GIGAAM_V4_CTC_INT8_FILES,
    GIGAAM_V4_RNNT_INT8_FILES,
    QWEN3_ASR_0_6B_MODEL,
    QWEN3_ASR_1_7B_MODEL,
    SHERPA_EMBEDDING_MODEL,
    SHERPA_SEGMENTATION_MODEL,
    ModelNotCachedError,
    are_files_cached,
    is_file_cached,
    is_snapshot_cached,
)
from meetki.postprocess import postprocess_segments
from meetki.transcribers.gigaam_onnx import (
    GIGAAM_VARIANTS,
    GigaAMTranscriber,
    run_gigaam_transcription,
)
from meetki.transcribers.qwen_mlx import (
    QWEN_VARIANTS,
    MissingMlxDependencyError,
    QwenMlxTranscriber,
    run_qwen_transcription,
)

SUBCOMMANDS = frozenset({"run", "warmup", "doctor", "install-skill"})
STT_CHOICES = ("gigaam-v4", "gigaam-v4-ctc", "qwen3-0.6b", "qwen3-1.7b")
DIARIZER_CHOICES = ("sherpa", "senko")
FORMAT_CHOICES = ("md", "json", "both")


def _log(message: str, *, quiet: bool = False) -> None:
    if not quiet:
        print(message, file=sys.stderr)


def _resolve_output_paths(
    audio_path: Path,
    output_arg: str | None,
    fmt: str,
) -> tuple[Path | None, Path | None]:
    """Resolve `(md_path, json_path)` according to `--output` and `--format`."""
    if output_arg is None:
        md_path = (
            audio_path.parent / f"{audio_path.stem}.transcript.md"
            if fmt in ("md", "both")
            else None
        )
        json_path = (
            audio_path.parent / f"{audio_path.stem}.transcript.json"
            if fmt in ("json", "both")
            else None
        )
        return md_path, json_path

    out = Path(output_arg)
    if fmt == "md":
        return out, None
    if fmt == "json":
        return None, out
    # fmt == "both"
    if out.suffix.lower() == ".json":
        return out.with_suffix(".md"), out
    if out.suffix.lower() == ".md":
        return out, out.with_suffix(".json")
    return out.with_suffix(".md"), out.with_suffix(".json")


def _normalize_argv(argv: Sequence[str]) -> list[str]:
    """Route `diarize <audio> [OPTIONS]` as shorthand for `diarize run <audio> [OPTIONS]`."""
    args = list(argv)
    if not args:
        return args
    first = args[0]
    if first in SUBCOMMANDS or first.startswith("-"):
        return args
    return ["run", *args]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diarize",
        description="Offline speaker diarization and bilingual (RU + EN) meeting transcription.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")

    # --- run ---
    run_parser = subparsers.add_parser(
        "run",
        help="Diarize and transcribe an audio or video recording (default subcommand).",
    )
    run_parser.add_argument("audio", help="Path to input audio/video file.")
    run_parser.add_argument(
        "-s",
        "--speakers",
        type=int,
        default=0,
        help="Exact number of speakers (0 = auto-detect, default: 0).",
    )
    run_parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Clustering threshold when --speakers 0 (default: 0.5).",
    )
    run_parser.add_argument(
        "--stt",
        choices=STT_CHOICES,
        default="gigaam-v4",
        help="Speech-to-text backend (default: gigaam-v4).",
    )
    run_parser.add_argument(
        "--diarizer",
        choices=DIARIZER_CHOICES,
        default="sherpa",
        help="Speaker diarization backend (default: sherpa).",
    )
    run_parser.add_argument(
        "--mer-cos",
        type=float,
        default=DEFAULT_SENKO_MER_COS,
        help=f"Cosine merge threshold for --diarizer senko (default: {DEFAULT_SENKO_MER_COS}).",
    )
    run_parser.add_argument(
        "-p",
        "--prompt",
        default=None,
        help="Optional context / vocabulary prompt (used by Qwen3-ASR and recorded in MD header).",
    )
    run_parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output transcript path (default: <input_dir>/<stem>.transcript.md).",
    )
    run_parser.add_argument(
        "-f",
        "--format",
        choices=FORMAT_CHOICES,
        default="md",
        help="Output format written to disk (default: md).",
    )
    run_parser.add_argument(
        "--speaker-map",
        default=None,
        help='Rename speakers, e.g. "SPEAKER_01=Влад,SPEAKER_02=Алексей".',
    )
    run_parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress logs on stderr.",
    )

    # --- warmup ---
    warmup_parser = subparsers.add_parser(
        "warmup",
        help="Pre-download model weights into the standard Hugging Face cache.",
    )
    warmup_parser.add_argument(
        "--all",
        action="store_true",
        help="Download all default ONNX models (sherpa + gigaam-v4 + gigaam-v4-ctc).",
    )
    warmup_parser.add_argument(
        "--diarizer",
        choices=DIARIZER_CHOICES,
        default="sherpa",
        help="Diarizer weights to download (default: sherpa).",
    )
    warmup_parser.add_argument(
        "--stt",
        choices=STT_CHOICES,
        default="gigaam-v4",
        help="STT weights to download (default: gigaam-v4).",
    )
    warmup_parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress logs on stderr.",
    )

    # --- doctor ---
    subparsers.add_parser(
        "doctor",
        help="Check ffmpeg, Hugging Face cache status, and optional backends.",
    )

    # --- install-skill ---
    skill_parser = subparsers.add_parser(
        "install-skill",
        help="Install the bundled `diarize` agent skill for AGY and/or omp.sh.",
    )
    skill_parser.add_argument(
        "--agy",
        action="store_true",
        help="Install into ~/.gemini/config/skills/diarize (T3 Code + AGY).",
    )
    skill_parser.add_argument(
        "--omp",
        action="store_true",
        help="Install into ~/.omp/agent/skills/diarize (oh-my-pi / omp.sh).",
    )

    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    quiet: bool = args.quiet
    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.is_file():
        print(f"Error: audio file not found: {audio_path}", file=sys.stderr)
        return 1

    if args.diarizer == "senko" and importlib.util.find_spec("senko") is None:
        raise MissingSenkoDependencyError(
            "Optional backend `[senko]` is not installed. "
            'Install it with `uv sync --extra senko` or `uv tool install "meetki[senko] @ ..."`.'
        )

    if args.stt in QWEN_VARIANTS and importlib.util.find_spec("mlx_audio") is None:
        raise MissingMlxDependencyError(
            "Optional backend `[mlx]` (`mlx-audio`) is not installed. "
            'Install it with `uv sync --extra mlx` or `uv tool install "meetki[mlx] @ ..."`.'
        )

    speaker_map = parse_speaker_map(args.speaker_map)
    md_path, json_path = _resolve_output_paths(audio_path, args.output, args.format)

    started_total = time.perf_counter()
    ensure_ffmpeg()
    duration_sec = get_audio_duration(audio_path)

    _log(
        f"[meetki] Converting {audio_path.name} ({duration_sec:.1f}s) to 16 kHz mono WAV...",
        quiet=quiet,
    )
    with normalized_audio(audio_path) as wav_path:
        spk_label = args.speakers or "auto"
        _log(
            f"[meetki] Phase 1/2: Diarization ({args.diarizer}, speakers={spk_label})...",
            quiet=quiet,
        )
        if args.diarizer == "senko":
            diar_res = run_in_isolated_process(
                run_senko_diarization,
                wav_path,
                num_speakers=args.speakers,
                threshold=args.threshold,
                mer_cos=args.mer_cos,
                quiet=quiet,
            )
        else:
            diar_res = run_in_isolated_process(
                run_sherpa_diarization,
                wav_path,
                num_speakers=args.speakers,
                threshold=args.threshold,
                quiet=quiet,
            )
        _log(
            f"[meetki] Phase 1 done in {diar_res.elapsed_sec:.1f}s "
            f"(peak RSS: {diar_res.peak_rss_mb:.0f} MB, raw segments: {len(diar_res.value)}).",
            quiet=quiet,
        )

        turns = postprocess_segments(diar_res.value, audio_duration=duration_sec)
        _log(
            f"[meetki] Phase 2/2: STT ({args.stt}, turns: {len(turns)})...",
            quiet=quiet,
        )
        if args.stt in QWEN_VARIANTS:
            stt_res = run_in_isolated_process(
                run_qwen_transcription,
                wav_path,
                turns,
                variant=args.stt,
                prompt=args.prompt,
                quiet=quiet,
            )
        else:
            stt_res = run_in_isolated_process(
                run_gigaam_transcription,
                wav_path,
                turns,
                variant=args.stt,
                prompt=args.prompt,
                quiet=quiet,
            )
        _log(
            f"[meetki] Phase 2 done in {stt_res.elapsed_sec:.1f}s "
            f"(peak RSS: {stt_res.peak_rss_mb:.0f} MB, utterances: {len(stt_res.value)}).",
            quiet=quiet,
        )

    total_elapsed = time.perf_counter() - started_total
    segments = apply_speaker_map(stt_res.value, speaker_map)

    metadata = RunMetadata(
        source_file=str(audio_path),
        duration_sec=duration_sec,
        diarizer=args.diarizer,
        stt=args.stt,
        diarize_elapsed_sec=diar_res.elapsed_sec,
        stt_elapsed_sec=stt_res.elapsed_sec,
        diarize_peak_rss_mb=diar_res.peak_rss_mb,
        stt_peak_rss_mb=stt_res.peak_rss_mb,
        total_elapsed_sec=total_elapsed,
        prompt=args.prompt,
    )

    written: list[Path] = []
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(segments, metadata), encoding="utf-8")
        written.append(md_path)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(render_json(segments, metadata), encoding="utf-8")
        written.append(json_path)

    print(render_stdout_summary(segments, metadata, written))
    return 0


def _cmd_warmup(args: argparse.Namespace) -> int:
    quiet: bool = args.quiet

    if args.all or args.diarizer == "sherpa":
        _log("[meetki] Downloading sherpa-onnx diarization weights into HF cache...", quiet=quiet)
        SherpaDiarizer().warmup()
        _log("[meetki] sherpa-onnx weights ready.", quiet=quiet)

    if args.diarizer == "senko":
        _log("[meetki] Warming up senko CoreML diarizer...", quiet=quiet)
        SenkoDiarizer().warmup()
        _log("[meetki] senko weights ready.", quiet=quiet)

    stt_targets = list(GIGAAM_VARIANTS) if args.all else [args.stt]
    for stt_name in stt_targets:
        _log(f"[meetki] Downloading {stt_name} weights into HF cache...", quiet=quiet)
        if stt_name in QWEN_VARIANTS:
            QwenMlxTranscriber(variant=stt_name).warmup()
        else:
            GigaAMTranscriber(variant=stt_name).warmup()
        _log(f"[meetki] {stt_name} weights ready.", quiet=quiet)

    print(f"Warmup complete (HF cache: {hf_constants.HF_HUB_CACHE}).")
    return 0


def _cmd_doctor() -> int:
    ok = True
    sys_info = f"Python {platform.python_version()} ({platform.system()} {platform.machine()})"
    print(f"meetki {__version__} | {sys_info}")
    print(f"HF cache: {hf_constants.HF_HUB_CACHE}")

    try:
        ffmpeg_path, ffprobe_path = ensure_ffmpeg()
        print(f"ffmpeg:  OK ({ffmpeg_path})")
        print(f"ffprobe: OK ({ffprobe_path})")
    except FFmpegNotFoundError as exc:
        print(f"ffmpeg:  MISSING ({exc})")
        ok = False

    sherpa_seg_ok = is_file_cached(SHERPA_SEGMENTATION_MODEL)
    sherpa_emb_ok = is_file_cached(SHERPA_EMBEDDING_MODEL)
    gigaam_rnnt_ok = are_files_cached(GIGAAM_V4_RNNT_INT8_FILES)
    gigaam_ctc_ok = are_files_cached(GIGAAM_V4_CTC_INT8_FILES)

    def _status(flag: bool, hint: str = "diarize warmup") -> str:
        return "cached" if flag else f"not cached (run `{hint}`)"

    print(f"Model sherpa/segmentation: {_status(sherpa_seg_ok)}")
    print(f"Model sherpa/embedding:    {_status(sherpa_emb_ok)}")
    print(f"Model gigaam-v4 (rnnt):    {_status(gigaam_rnnt_ok)}")
    print(
        "Model gigaam-v4-ctc:       "
        f"{_status(gigaam_ctc_ok, 'diarize warmup --stt gigaam-v4-ctc')}"
    )

    has_mlx = importlib.util.find_spec("mlx_audio") is not None
    has_senko = importlib.util.find_spec("senko") is not None
    print(f"Optional [mlx] (mlx-audio): {'installed' if has_mlx else 'not installed'}")
    if has_mlx:
        q06_ok = is_snapshot_cached(QWEN3_ASR_0_6B_MODEL)
        q17_ok = is_snapshot_cached(QWEN3_ASR_1_7B_MODEL)
        print(f"Model qwen3-0.6b:          {_status(q06_ok, 'diarize warmup --stt qwen3-0.6b')}")
        print(f"Model qwen3-1.7b:          {_status(q17_ok, 'diarize warmup --stt qwen3-1.7b')}")
    print(f"Optional [senko]:           {'installed' if has_senko else 'not installed'}")

    return 0 if ok else 1


def _load_bundled_skill() -> str:
    """Load `SKILL.md` from installed wheel package data (or repo root in editable mode)."""
    try:
        data_file = importlib.resources.files("meetki").joinpath("data", "SKILL.md")
        if data_file.is_file():
            return data_file.read_text(encoding="utf-8")
    except Exception:
        pass

    repo_skill = Path(__file__).resolve().parents[2] / "skills" / "diarize" / "SKILL.md"
    if repo_skill.is_file():
        return repo_skill.read_text(encoding="utf-8")

    raise FileNotFoundError("Bundled `SKILL.md` was not found in the installed `meetki` package.")


def _cmd_install_skill(args: argparse.Namespace) -> int:
    install_agy = args.agy or (not args.agy and not args.omp)
    install_omp = args.omp or (not args.agy and not args.omp)

    content = _load_bundled_skill()
    home = Path.home()
    targets: list[Path] = []
    if install_agy:
        targets.append(home / ".gemini" / "config" / "skills" / "diarize" / "SKILL.md")
    if install_omp:
        targets.append(home / ".omp" / "agent" / "skills" / "diarize" / "SKILL.md")

    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        print(f"Installed skill: {target}")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized = _normalize_argv(raw_argv)
    parser = build_parser()
    args = parser.parse_args(normalized)

    if not args.command:
        parser.print_help()
        return 0

    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "warmup":
            return _cmd_warmup(args)
        if args.command == "doctor":
            return _cmd_doctor()
        if args.command == "install-skill":
            return _cmd_install_skill(args)
    except (
        ModelNotCachedError,
        MissingMlxDependencyError,
        MissingSenkoDependencyError,
        AudioError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except IsolatedPhaseError as exc:
        print(f"Error during isolated phase: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
