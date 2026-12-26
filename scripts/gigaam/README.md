# GigaAM-v4 → ONNX: экспорт и бенчмарк (Phase 1)

Скрипты одноразовой подготовки модели для Rust-бэкенда RuVoice (`ort` / ONNX Runtime).
В рантайме приложения Python не нужен: только готовые `.onnx`, токенизаторы, YAML-конфиг и `manifest.json`.

## Окружение

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Пакет `gigaam` с PyPI (0.1.0) устарел, поэтому ставится из GitHub (коммит зафиксирован в `requirements.txt`; версия на нём — 1.0.0, с поддержкой GigaAM-v4).
Веса скачиваются при первом запуске в `~/.cache/gigaam` (около 486 МБ для `v4_rnnt.ckpt`).

## Экспорт

Полный контекст (основной вариант для MVP):

```bash
python scripts/gigaam/export_onnx.py \
  --model v4_rnnt \
  --out models/gigaam-v4-onnx \
  --dtype fp32
```

Стриминг (контексты 160 / 320 / 640 мс; 160 мс используется для живого предпросмотра в Handy):

```bash
python scripts/gigaam/export_onnx.py --out models/gigaam-v4-streaming-160 \
  --streaming --context-ms 160
```

Проверка streaming-режима Rust-бэкенда:

```bash
gigaam-cli --model-dir models/gigaam-v4-streaming-160 \
  --audio one.wav --streaming --print-partials
```

Мультиязычная GigaAM Multilingual v2 (21 язык, вход `language_vector`, слот 0 = auto):

```bash
python scripts/gigaam/export_onnx.py --model multilingual_v2_rnnt \
  --out models/gigaam-multilingual-v2-onnx
```

Скрипт пишет в каталог экспорта `manifest.json`: список файлов, размеры, sha256, dtype, режим и время экспорта. Веса в git не коммитятся — только манифесты в `manifests/`.

## Установка в RuVoice

```bash
scripts/gigaam/install_local.sh models/gigaam-v4-onnx
```

Если рядом есть `models/gigaam-v4-streaming-160` (второй аргумент), скрипт
дополнительно копирует streaming-бандл в `<бандл>/streaming-160/` — тогда
RuVoice включает живой предпросмотр; без него запись идёт через batch.

Скрипт копирует бандл в каталог данных приложения:

- macOS: `~/Library/Application Support/com.ruvoice.app/models/gigaam-v4-onnx`
- Linux: `~/.local/share/com.ruvoice.app/models/gigaam-v4-onnx`
- Windows-оболочки (Git Bash/MSYS): `%APPDATA%\com.ruvoice.app\models\gigaam-v4-onnx`

В обычной сборке приложения модели **GigaAM v4 (RU/EN)** и **GigaAM Multilingual v2** скачиваются из интерфейса (Настройки → Модели, раздел GigaAM). Локальная установка скриптом нужна для разработки: после перезапуска RuVoice (или кнопки «Пересканировать» в Настройки → Модели) модель появится в списке, приложение поднимет `gigaam-core` вместо transcribe-cpp.

## Бенчмарк (CPU, ONNX Runtime `CPUExecutionProvider`)

```bash
python scripts/gigaam/benchmark.py \
  --model-dir models/gigaam-v4-onnx \
  --threads 4,8 --runs 3 \
  --json-out scripts/gigaam/results/bench-macos-m5pro-cpu.json
```

- По умолчанию используется официальный короткий пример GigaAM (`example.wav`).
- Свои файлы: `--audio path1.wav path2.wav` (только WAV 16 кГц, моно/стерео).
- Метрики: время загрузки сессий, медиана/мин/макс инференса, RTF (во сколько раз быстрее реального времени), пиковый RSS, тексты обоих head'ов (`e2e` — с пунктуацией, `raw`).

## Результаты Phase 1 (2026-12-24)

Apple M5 Pro, 24 ГБ RAM, macOS 27.3.1, Python 3.11.18, onnxruntime 1.23.2, torch 2.9.1, full-context fp32.

| Потоки | example.wav (11.29 с) | mixed-ru-en.wav (9.17 с) | en.wav (8.83 с) | Загрузка сессий | Пиковый RSS |
| ------ | --------------------- | ------------------------ | --------------- | --------------- | ----------- |
| 4      | 0.381 с (29.6×)       | 0.337 с (27.2×)          | 0.416 с (21.2×) | 0.97 с          | 2366 МБ     |
| 8      | 0.394 с (28.7×)       | 0.299 с (30.7×)          | 0.346 с (25.5×) | 1.08 с          | 2366 МБ     |

Размер экспорта — 966 МБ: `v4_rnnt_encoder.onnx` 953.3 МБ, `v4_rnnt_advance.onnx` 12.8 МБ, токенизаторы `e2e`/`raw`, `v4_rnnt.yaml`. Время экспорта — 7.4 с после скачивания чекпоинта (486 МБ).

Качество (sanity-check):

- `example.wav` e2e: «Ничьих не требуя похвал, Счастлив уж я надежды сладкой, Что дева с трепетом любви Посмотрит, может быть, украдкой На песни грешные мои У лукоморья дуб зелёный» — пунктуация и регистр верные.
- Смешанная фраза: русский текст распознан верно; латинские термины e2e-голова может транслитерировать («пул реквест деплоймент и гитхаб акшенс»), raw-голова при этом сохраняет `github actions`. Для диктовки кода/терминов в Phase 3 пригодятся словарь и/или выбор head'а.
- Английская фраза распознана полностью и с пунктуацией.

Манифест экспорта: `manifests/v4_rnnt-fp32-full.json`; полный JSON бенчмарка: `results/bench-macos-m5pro-cpu.json`.

## Корпус и оценка качества (Phase 4)

```bash
# 1) синтезировать аудио корпуса (macOS: say + afconvert; 27 фраз: RU/EN/mixed)
python scripts/gigaam/make_corpus.py --out /tmp/ruvoice-corpus

# 2) прогнать Rust-бэкенд по корпусу (модель грузится один раз; --audio повторяется)
crates/gigaam-core/target/release/gigaam-cli --model-dir models/gigaam-v4-onnx \
  --audio /tmp/ruvoice-corpus/ru-01.wav --audio /tmp/ruvoice-corpus/ru-02.wav ... \
  --threads 8 --runs 1 --json-out scripts/gigaam/results/corpus-rust.json

# 3) оценка: GigaAM e2e/raw, Whisper small (faster-whisper, CPU int8), сверка с Rust
pip install faster-whisper
python scripts/gigaam/eval_corpus.py --audio-dir /tmp/ruvoice-corpus \
  --model-dir models/gigaam-v4-onnx --whisper-model small \
  --rust-json scripts/gigaam/results/corpus-rust.json \
  --json-out scripts/gigaam/results/corpus-eval-macos-m5pro.json
```

Метрики — micro WER/CER после нормализации (lowercase, ё→е, без пунктуации) и RTF (длительность аудио / время инференса). Тексты фраз — в `corpus/phrases.json`; аудио в git не хранится.

### Результаты (Apple M5 Pro, CPU, 8 потоков, 27 фраз)

| Категория | GigaAM e2e WER | GigaAM raw WER | Whisper small WER | Rust RTF | Whisper RTF |
| --------- | -------------- | -------------- | ----------------- | -------- | ----------- |
| RU (9)    | 2.74%          | 0.00%          | 5.48%             | 36.6×    | 2.8×        |
| EN (9)    | 1.08%          | 0.00%          | 1.08%             | 32.8×    | 1.9×        |
| mixed (9) | 29.69%         | 35.94%         | 26.56%            | 33.3×    | 1.9×        |
| все (27)  | 9.57%          | 10.00%         | 9.57%             | 34.3×    | 2.2×        |

- RU/EN: `raw` — 0 ошибок; ошибки `e2e` только в числах цифрами («пять» → «5», «five» → «5»).
- mixed: обе модели спотыкаются о латинские термины; `e2e` транслитерирует («мейн», «пул реквест»), Whisper small немного точнее (26.6% vs 29.7%). Рычаг — словарь/подсказки или GigaAM Multilingual-v2.
- Rust-тексты совпали с Python на 27/27 фраз; RTF Rust 33–37× (Whisper small ~2×).

## Примечания

- `infer_onnx` из `gigaam.onnx_utils` не принимает `provider`/`num_threads`: они задаются при `load_onnx(..., provider="CPUExecutionProvider", num_threads=N)`. CoreML в бенчмарке намеренно не используется.
- Полный контекст рассчитан на клипы до 30 секунд (`LONGFORM_THRESHOLD` в GigaAM). Длинные записи — через VAD-нарезку (Phase 5).
- Полученные тексты стоит проверить глазами: бенчмарк печатает оба head'а, это быстрый sanity-check корректности экспорта.
- Версия torch зафиксирована на 2.9.1: в 2.16 `torch.jit.trace`/`script` убраны из верхнего уровня `torch.jit`, а GigaAM 1.0.0 использует их при экспорте (`_export_advance`).
