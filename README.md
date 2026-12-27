# RuVoice

Локальный голосовой ввод на русском и английском: нажал сочетание клавиш, сказал — текст появился в активном поле. Полностью офлайн, без облака и подписок.

RuVoice — открытый форк [Handy](https://github.com/cjpais/Handy) (MIT). В основе распознавания — модель [GigaAM-v4](https://github.com/salute-developers/GigaAM) (MIT, Sber): русский и английский, пунктуация и регистр из коробки.

> **Статус:** MVP для macOS (arm64): GigaAM v4 через ONNX Runtime, GUI-диктовка проверена. Сборки — в [GitHub Releases](https://github.com/mxshooter/RuVoice/releases) (подпись ad-hoc, без нотаризации).

## Планы

- GigaAM-v4 (ONNX Runtime) как основная модель распознавания — без Python в рантайме.
- Кроссплатформенность: macOS, Windows, Linux — за счёт инфраструктуры Handy.
- Русский интерфейс (ru-локаль уже есть в Handy).
- Сделано: потоковое распознавание (160 мс) с живым предпросмотром, словарь терминов (кириллица и транслитерация), GigaAM Multilingual v2. Позже: профили текста.

## Модели GigaAM

**GigaAM v4 (RU/EN)** (с живым предпросмотром, 160 мс) и **GigaAM Multilingual v2** (21 язык) скачиваются прямо в приложении — на шаге выбора модели в онбординге или в Настройках → Модели, в разделе **GigaAM**. Обе работают через встроенный ONNX Runtime (`crates/gigaam-core`), без Python.

У **GigaAM Multilingual v2** язык можно выбрать вручную в настройках модели (по умолчанию Auto); **GigaAM v4** сам определяет русский и английский.

Для разработки бандлы можно экспортировать и установить вручную (см. [scripts/gigaam/README.md](scripts/gigaam/README.md)):

```bash
python scripts/gigaam/export_onnx.py --out models/gigaam-v4-onnx
scripts/gigaam/install_local.sh models/gigaam-v4-onnx
```

## Сборка из исходников

Требования: Rust (stable), [Bun](https://bun.sh/), зависимости Tauri для вашей ОС (см. [BUILD.md](BUILD.md)).

```bash
# Зависимости фронтенда
bun install

# VAD-модель, нужна для запуска в dev-режиме
mkdir -p src-tauri/resources/models
curl -L -o src-tauri/resources/models/silero-vad-v6.2-F32.gguf \
  https://huggingface.co/handy-computer/silero-vad-v6.2-gguf/resolve/main/silero-vad-v6.2-F32.gguf

# Запуск в dev-режиме (на macOS при ошибке cmake: CMAKE_POLICY_VERSION_MINIMUM=3.5 bun run tauri dev)
bun run tauri dev

# Сборка фронтенда отдельно
bun run build

# Release-сборка приложения (.app на macOS)
CMAKE_POLICY_VERSION_MINIMUM=3.5 node_modules/.bin/tauri build --bundles app
# → src-tauri/target/release/bundle/macos/RuVoice.app
```

На macOS бандл подписывается ad-hoc (без Developer ID и нотаризации) — для локального запуска этого достаточно; для распространения нужны Developer ID, нотаризация и `.dmg`.

## Распространение

Готовые `.dmg`/`.zip` и подписанные обновления — в [GitHub Releases](https://github.com/mxshooter/RuVoice/releases). Сборка подписывается ad-hoc (без Developer ID и нотаризации).

## Благодарности и лицензия

- Код — под лицензией [MIT](LICENSE); © 2025 CJ Pais (Handy).
- [Handy](https://github.com/cjpais/Handy) — база форка: UI, горячие клавиши, история, вставка текста.
- [GigaAM](https://github.com/salute-developers/GigaAM) — открытая модель распознавания речи (MIT).
- [BiVox](https://github.com/DirectX/bivox) — референс-реализация GigaAM-v4 на Rust + ONNX Runtime.

RuVoice — независимый проект, не связанный с авторами Handy и не одобренный ими. Название и логотип Handy не входят в открытую лицензию; весь брендинг RuVoice — собственный: белый силуэт V-руки на сине-голубом градиенте (иконка приложения, иконки трея в меню, маскот, словесный логотип «RuVoice», иконки в интерфейсе); акцент интерфейса — синий. Исходники — `scripts/release/brand/*.svg`, генерация — `scripts/release/make_icon.py`.
