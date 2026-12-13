# agents_bootstrap.md — Быстрый контекст репозитория `meetki`

Этот файл даёт AI-агенту карту репозитория и команды проверки без необходимости сканировать все файлы при старте новой сессии. Архитектурные ограничения находятся в [AGENTS.md](../AGENTS.md).

## Структура репозитория

```text
meetki/
├── AGENTS.md                         # Жёсткие правила и ограничения проекта
├── README.md                         # Установка из GitHub, CLI-флаги, выбор бэкенда, бенчмарки
├── pyproject.toml                    # Пакет `meetki`, CLI `diarize`, extras `[mlx]` / `[senko]`, force-include `SKILL.md`
├── docs/
│   ├── agents_bootstrap.md           # Этот файл (карта проекта и dev-команды)
│   ├── architecture.md               # Двухфазный пайплайн, изоляция памяти, эвристики postprocess
│   └── models.md                     # Реестр моделей HF, ревизии, офлайн-кэш и добавление бэкендов
├── skills/
│   └── diarize/
│       └── SKILL.md                  # Агентский скилл `diarize` (упаковывается в wheel как `meetki/data/SKILL.md`)
├── src/
│   └── meetki/
│       ├── __init__.py               # Версия пакета
│       ├── cli.py                    # CLI: `run` (по умолчанию), `warmup`, `doctor`, `install-skill`
│       ├── audio.py                  # Проверка `ffmpeg`/`ffprobe`, конвертация в 16kHz mono WAV, `WavSliceReader`
│       ├── memory.py                 # `run_in_isolated_process` (`spawn`) и замер `ru_maxrss`
│       ├── models_hub.py             # Офлайн-first резолв весов через кэш HF (`local_files_only=True, token=False`)
│       ├── postprocess.py            # Склейка пауз, отсев шума, мягкий паддинг, разбиение монологов >30с
│       ├── formatter.py              # Генерация Markdown, JSON, `--speaker-map` и компактной stdout-сводки (≤ 20 строк)
│       ├── diarizers/
│       │   ├── base.py               # `SpeakerSegment`, `BaseDiarizer`
│       │   ├── sherpa.py             # Базовый диаризатор: `sherpa-onnx` (pyannote-3.0 + CAM++, без `torch`)
│       │   └── senko_coreml.py       # Опциональный диаризатор `[senko]` (CoreML, `--mer-cos`)
│       └── transcribers/
│           ├── base.py               # `TranscriptSegment`, `BaseTranscriber`
│           ├── gigaam_onnx.py        # Базовый STT: `onnx-asr` (`gigaam-v4`, `gigaam-v4-ctc`, int8)
│           └── qwen_mlx.py           # Опциональный STT `[mlx]`: `mlx-audio` (`qwen3-0.6b`, `qwen3-1.7b`, `--prompt`)
└── tests/
    ├── test_audio.py                 # Конвертация, длительность, `WavSliceReader`, очистка temp-файлов
    ├── test_memory.py                # Изоляция PID, замер пикового RSS, проброс исключений
    ├── test_models_hub.py            # Офлайн-кэш, `token=False`, `PermissionError` фоллбэк, подсказка `warmup`
    ├── test_diarizer_sherpa.py       # Маппинг `--speakers`, валидация 16kHz, коллбэк прогресса
    ├── test_postprocess.py           # Склейка, фильтр шума, паддинг, балансировка чанков >30с
    ├── test_transcriber_gigaam.py    # Чанковая транскрибация через `WavSliceReader`
    ├── test_formatter.py             # Markdown, JSON, `--speaker-map`, лимит ≤ 20 строк в stdout
    ├── test_cli.py                   # Шорткат `diarize <file>`, `doctor`, `run`, `install-skill`
    ├── test_optional_backends.py     # `[mlx]` (`Qwen3-ASR`), `[senko]` и понятные ошибки при их отсутствии
    └── test_e2e_smoke.py             # E2E синтетический диалог (macOS `say` + `ffmpeg`, RU+EN, <4GB RAM)
```

## Полезные команды разработки

```bash
# Установка / синхронизация зависимостей (требует сеть, запускать вне офлайн-песочницы)
uv sync

# Запуск тестов и линтера (работают внутри песочницы без записи кэш-директорий)
.venv/bin/pytest -v -p no:cacheprovider
.venv/bin/ruff check --no-cache src tests

# E2E smoke-тест (требует доступ к macOS `say` / speechsynthesisd и прогретый кэш HF)
.venv/bin/pytest -v -p no:cacheprovider tests/test_e2e_smoke.py

# Проверка сборки wheel (включая `meetki/data/SKILL.md`)
uv build --wheel --out-dir /tmp/meetki_wheel_check && rm -rf /tmp/meetki_wheel_check
```

## Смежная документация

- [docs/architecture.md](./architecture.md) — двухфазный пайплайн, гарантии памяти и правила постобработки.
- [docs/models.md](./models.md) — точные идентификаторы/ревизии моделей HF и расширение бэкендов.
