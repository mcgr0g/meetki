# ROADMAP.md — План реализации и ТЗ проекта `meetki`

## Цель проекта

Создать репозиторий **`meetki`** с лёгким, полностью локальным CLI-инструментом **`diarize`** для macOS (Apple Silicon), который:
1. Принимает аудио- или видеозапись встречи (5–6+ участников, русская речь с английскими терминами и code-switching RU + EN).
2. Выполняет диаризацию и транскрибацию **в пределах ≤ 4 ГБ свободной RAM** без свопа и без закрытия рабочих приложений.
3. Устанавливается глобально на рабочий и домашний Mac **только из GitHub** через `uv tool install git+ssh://...` (публикация в PyPI не планируется).
4. Подключается как единый навык **`diarize`** (`skills/diarize/SKILL.md`) одновременно в **T3 Code + Antigravity (`~/.gemini/config/skills/diarize`)** и **oh-my-pi / `omp.sh` (`~/.omp/agent/skills/diarize`)**.

Обязательно соблюдай все архитектурные ограничения из [AGENTS.md](./AGENTS.md).

---

## Архитектура пайплайна

```text
[Входной файл: .m4a / .mp3 / .mp4 / .ogg / .wav]
        │
        ▼ (ffmpeg subprocess → tempfile /tmp/.../norm_16k_mono.wav)
┌───────────────────────────────────────────────────────────┐
│ ФАЗА 1: Диаризация (изолированный шаг / процесс)          │
│  • default: sherpa-onnx (pyannote-seg-3.0 + CAM++ ONNX)   │
│    поддержка --speakers N (num_clusters=N) или auto (0)   │
│  • optional [senko]: CoreML ANE/GPU (narcotic-sh/senko)   │
└───────────────────────────────────────────────────────────┘
        │  Результат: список сегментов [{start, end, speaker}]
        │  Постобработка таймлайнов (collar merge, split >30s, padding)
        │  ★ Полная выгрузка моделей Фазы 1 из памяти ★
        ▼
┌───────────────────────────────────────────────────────────┐
│ ФАЗА 2: Билингвальный STT (RU + EN) по нарезанным репликам │
│  • default: onnx-asr + GigaAM-v4 E2E (пунктуация, RU+EN)  │
│  • optional [mlx]: mlx-audio + Qwen3-ASR-1.7B-8bit / 0.6B │
│    (поддержка --prompt со словарём терминов и имён)       │
└───────────────────────────────────────────────────────────┘
        │
        ├──► Файл на диске: <audio>.transcript.md (+ опционально .json)
        └──► stdout: короткая сводка на 10–15 строк для человека/агента
```

---

## Целевая структура репозитория

```text
meetki/
├── AGENTS.md
├── ROADMAP.md
├── README.md
├── .gitignore
├── pyproject.toml              # name = "meetki", script: diarize = "meetki.cli:main"
├── skills/
│   └── diarize/
│       └── SKILL.md            # Универсальный скилл `diarize` для T3 Code + AGY и omp.sh
├── src/
│   └── meetki/
│       ├── __init__.py
│       ├── cli.py              # CLI (typer или argparse): run, warmup, doctor
│       ├── models_hub.py       # Резолв весов через стандартный кэш Hugging Face
│       ├── audio.py            # Проверка ffmpeg, конвертация в 16kHz mono WAV, срезка чанков
│       ├── postprocess.py      # Склейка микропауз, фильтрация шума, разбиение монологов >30с
│       ├── formatter.py        # Генерация Markdown, JSON и компактной stdout-сводки
│       ├── memory.py           # Изоляция фаз (subprocess/worker) и замер пикового RSS
│       ├── diarizers/
│       │   ├── base.py
│       │   ├── sherpa.py       # Базовый бэкенд: sherpa-onnx
│       │   └── senko_coreml.py # Опциональный бэкенд: senko (CoreML)
│       └── transcribers/
│           ├── base.py
│           ├── gigaam_onnx.py  # Базовый бэкенд: onnx-asr (GigaAM-v4 E2E)
│           └── qwen_mlx.py     # Опциональный бэкенд: mlx-audio (Qwen3-ASR)
└── tests/
    ├── test_postprocess.py
    ├── test_formatter.py
    └── test_e2e_smoke.py       # Синтетический тест через macOS `say` + ffmpeg
```

---

## Модели и зависимости (всё через стандартный кэш Hugging Face)

Все загрузки выполняются через `huggingface_hub` в стандартный `~/.cache/huggingface/hub` (никаких кастомных папок):

1. **Диаризация (`sherpa-onnx`, базовый бэкенд, без `torch`):**
   - Сегментация: репозиторий `csukuangfj/sherpa-onnx-pyannote-segmentation-3-0` (файл `model.onnx` или `model.int8.onnx`).
   - Голосовые эмбеддинги: репозиторий `csukuangfj/speaker-embedding-models` — выбрать мультиязычную модель на VoxCeleb, например `wespeaker_en_voxceleb_CAM++.onnx` (или `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`). *Примечание:* при реализации `M2` проверить точный список файлов в `csukuangfj/speaker-embedding-models` через `huggingface_hub.list_repo_files` и зафиксировать точное имя `.onnx` файла и его ревизию/SHA.
2. **STT Базовый (`onnx-asr`, лёгкий билингвальный RU + EN, ~0.5–1.2 ГБ RAM):**
   - Пакет: `onnx-asr[cpu,hub]` (проверить актуальную версию на PyPI; если релиз на PyPI ещё не включает поддержку `gigaam-v4`, подключить git-зависимость `onnx-asr[cpu,hub] @ git+https://github.com/istupakov/onnx-asr.git`).
   - Модель по умолчанию: `gigaam-v4-e2e-rnnt` (или `gigaam-v4-e2e-ctc` из `istupakov/gigaam-v4-onnx`) — обязательно **`e2e`**, чтобы из коробки работали пунктуация, регистр и латиница для английских терминов.
3. **STT Опциональный (`[mlx]` extra, максимальное качество RU + EN code-switching и промптинг словаря, ~1.8–3.2 ГБ RAM):**
   - Пакет в optional-dependencies `[mlx]`: `mlx-audio` (или специализированный `qwen3-asr-mlx` — выбрать наиболее легковесный по транзитивным зависимостям при реализации `M4`).
   - Модели: `mlx-community/Qwen3-ASR-0.6B-8bit` (быстрая/лёгкая) и `mlx-community/Qwen3-ASR-1.7B-8bit` (основная для тяжёлого билингвального сленга, поддерживает контекст/словарь через `--prompt`).
4. **Диаризация Опциональная (`[senko]` extra):**
   - `senko @ git+https://github.com/narcotic-sh/senko.git` (CoreML ускорение на Apple Silicon, параметр порога слияния `--mer-cos`, по умолчанию `0.875`). Вынесена в отдельный extra, так как тянет `torch` в `.venv`.

---

## Спецификация CLI (`diarize`)

Поддержать удобный вызов как с подкомандой, так и напрямую:

```bash
# Основной запуск (подкоманда run по умолчанию, если первый аргумент — путь к файлу)
diarize meeting.m4a [OPTIONS]
diarize run meeting.m4a [OPTIONS]

# Ключевые флаги:
#   -s, --speakers INT          Точное число спикеров (0 = автоопределение, по умолчанию 0; напр. --speakers 6)
#   --threshold FLOAT           Порог кластеризации sherpa-onnx при --speakers 0 (по умолчанию 0.5)
#   --stt [gigaam-v4|qwen3-0.6b|qwen3-1.7b]   Бэкенд распознавания (по умолчанию gigaam-v4)
#   --diarizer [sherpa|senko]   Бэкенд диаризации (по умолчанию sherpa)
#   -p, --prompt TEXT           Контекст / словарь терминов и имён (используется в Qwen3-ASR и пишется в шапку MD)
#   -o, --output PATH           Путь к выходному файлу (по умолчанию <input_dir>/<stem>.transcript.md)
#   -f, --format [md|json|both] Формат сохранения на диск (по умолчанию md)
#   --speaker-map TEXT          Переименование спикеров, напр. "SPEAKER_01=Влад,SPEAKER_02=Алексей"
#   -q, --quiet                 Подавить прогресс-логи в stderr

# Предварительная загрузка и проверка весов в стандартный кэш HF (запускается вне песочницы):
diarize warmup [--all | --stt ... --diarizer ...]

# Диагностика окружения (наличие ffmpeg, статус моделей в ~/.cache/huggingface/hub, доступность MLX/CoreML):
diarize doctor
```

---

## Этапы реализации (Milestones)

### Milestone 1: Каркас проекта, `.gitignore` и аудио-препроцессинг
- [x] Инициализировать `pyproject.toml` под `uv`:
  - `name = "meetki"`, `requires-python = ">=3.11,<3.14"`;
  - классификатор `"Private :: Do Not Upload"` (публикация в PyPI не планируется);
  - entry point: `[project.scripts]` → `diarize = "meetki.cli:main"`.
- [x] Настроить жёсткий `.gitignore` (блокировка всех аудио/видео/транскриптов).
- [x] Реализовать `audio.py`:
  - проверка наличия системного `ffmpeg` / `ffprobe` с понятной ошибкой (`brew install ffmpeg`);
  - чтение длительности исходника через `ffprobe`;
  - потоковая конвертация любого входного контейнера в `16000 Hz, mono, s16le WAV` во временной директории;
  - быстрое чтение нужного временного среза `[start_sec, end_sec]` из подготовленного `16 kHz WAV` через `soundfile.SoundFile` (`seek` + `read`), **не загружая весь часовой WAV целиком в память**, если это не требуется конкретному API.
- [x] Реализовать `memory.py`: утилиту запуска тяжёлой фазы в отдельном дочернем процессе (`multiprocessing` со `spawn`), чтобы по завершении Фазы 1 macOS на 100% возвращала всю выделенную ONNX/CoreML/MLX память операционной системе до старта Фазы 2, плюс замер пикового `ru_maxrss` каждой фазы.

### Milestone 2: Фаза 1 — Диаризация (`sherpa-onnx`) и постобработка сегментов
- [x] Реализовать `models_hub.py` с использованием `huggingface_hub.hf_hub_download`:
  - сначала попытка `local_files_only=True, token=False` (мгновенная офлайн-работа в песочницах `enclave` / AGY без сетевых запросов и без `PermissionError` при закрытом `~/.cache/huggingface/token`);
  - если локально файлов нет — фоллбэк на скачивание (`local_files_only=False`, со стандартным токеном окружения/CLI, если он доступен; при `PermissionError` на чтении файла токена — повтор с `token=False`), а при сетевой ошибке в песочнице — чёткое сообщение с просьбой запустить `diarize warmup`.
- [x] Реализовать `diarizers/sherpa.py` (`OfflineSpeakerDiarizationConfig`):
  - проброс `--speakers` в `num_clusters` (`> 0` — фиксированное число кластеров, `0` — авто по `--threshold`);
  - прогресс-бар в `stderr`.
- [x] Реализовать `postprocess.py` (критично для читаемости диалога 5–6 человек!):
  1. Склейка соседних сегментов одного и того же спикера, если пауза между ними `<= 0.6 сек` (убирает рваные микрофразы).
  2. Отсев слишком коротких шумовых всплесков `< 0.35 сек` без речи.
  3. Добавление мягкого паддинга `±0.15 сек` (в пределах границ файла и без заезда глубоко на чужую речь) при нарезке аудио для STT, чтобы не съедались первые и последние согласные.
  4. Разбиение непрерывных монологов одного спикера длиннее `30 сек` на подсегменты по `~25 сек` (с последующей склейкой текста обратно в одну реплику спикера), чтобы STT гарантированно работал в константной памяти.
- [x] Написать unit-тесты `tests/test_postprocess.py`.

### Milestone 3: Фаза 2 — Базовый билингвальный STT (`GigaAM-v4` через `onnx-asr`) и форматирование вывода
- [x] Подключить `onnx-asr` с моделью `gigaam-v4-e2e-rnnt` (или `gigaam-v4-e2e-ctc` — сравнить скорость и качество на тестовой билингвальной фразе RU+EN, оставить лучший вариант дефолтом, второй доступным через флаг).
- [x] Реализовать `formatter.py`:
  - **Markdown-файл (`<stem>.transcript.md`):**
    - компактная YAML/табличная шапка: исходный файл, дата, длительность, модели диаризации и STT, таблица спикеров со статистикой времени говорения (и плейсхолдерами для быстрого переименования);
    - чистый таймлайн реплик вида `**[00:12:04 – 00:12:19] SPEAKER_01:** Текст реплики...`
  - **JSON-файл (при `--format json|both`):** полные метаданные + массив сегментов для машинной обработки.
  - **Компактная сводка в `stdout` (строго ≤ 20 строк):** путь к `.transcript.md`, время работы и пик RAM по фазам, список спикеров с `%` эфирного времени и одной показательной цитатой на каждого спикера.
- [x] Реализовать `diarize warmup` и `diarize doctor`.

### Milestone 4: Опциональные бэкенды `[mlx]` (`Qwen3-ASR`) и `[senko]`
- [x] Добавить optional extra `[mlx]` с поддержкой `mlx-community/Qwen3-ASR-0.6B-8bit` и `mlx-community/Qwen3-ASR-1.7B-8bit`:
  - передача `--prompt` (список английских терминов, названий микросервисов, имён участников);
  - периодический сброс кэша `mlx.core.clear_cache()` каждые N реплик, чтобы пиковая Unified Memory на часовом файле держалась строго `< 3.5 ГБ`.
- [x] Добавить optional extra `[senko]` для сверхбыстрой CoreML-диаризации (`device="coreml"`), с понятной ошибкой при вызове `--diarizer senko`, если extra не установлен.

### Milestone 5: End-to-End проверка памяти и билингвальный Smoke-тест
- [x] Реализовать `tests/test_e2e_smoke.py`:
  - генерация синтетического диалога из нескольких разных голосов macOS `say` (русские голоса + английские фразы/вставки, склеенные через `ffmpeg` в один `.m4a` файл на 3–5 спикеров);
  - прогон полного CLI `diarize`;
  - проверка: выходной `.transcript.md` создан, `stdout` компактный (< 25 строк), обнаружено ожидаемое число спикеров, пиковый RSS обеих фаз существенно ниже `4.0 ГБ`.
- [x] Провести стресс-замер памяти на длинном аудио (имитация 30–60 мин записи путём конкатенации через `ffmpeg`) и зафиксировать реальные цифры пикового RAM и скорости в `README.md`.

### Milestone 6: Агентский навык (`skills/diarize/SKILL.md`) и документация по установке на два Мака
- [x] Создать `skills/diarize/SKILL.md` (валидный YAML frontmatter `name: diarize` + чёткий `description` на английском/русском с триггерами: расшифровка записей встреч, транскрибация аудио/видео, диаризация спикеров — для точной активации как в `T3 Code + AGY`, так и в `omp.sh`):
  - чётко описать агенту рабочий цикл:
    1. Запустить `diarize "<path>" --speakers <N>` (если число участников известно) с выводом `--output` в рабочую папку.
    2. Прочитать короткую сводку из `stdout` (где уже видны примеры реплик каждого `SPEAKER_XX`).
    3. Если пользователь просит протокол/саммари встречи (Action Items, решения, позиции участников) — сопоставить имена спикеров по примерам реплик или контексту и прочитать сгенерированный `.transcript.md` инструментом чтения файлов.
    4. Если `diarize` сообщил об отсутствии модели в офлайн-песочнице — попросить пользователя выполнить `diarize warmup` в обычном терминале (либо запросить запуск вне песочницы).
- [x] Оформить `README.md` с командами быстрой установки и обновления на рабочем и домашнем Mac (**только через GitHub**, без упоминаний PyPI):
  - установка CLI из GitHub: `uv tool install git+ssh://git@github.com/<user>/meetki.git` (и вариант с `[mlx]`: `uv tool install "meetki[mlx] @ git+ssh://git@github.com/<user>/meetki.git"`);
  - обновление на втором Маке: `uv tool upgrade meetki`;
  - первый прогрев кэша HF: `diarize warmup`;
  - два симлинка для подключения скилла в `~/.gemini/config/skills/diarize` (T3 Code + AGY) и `~/.omp/agent/skills/diarize` (`omp.sh`).
