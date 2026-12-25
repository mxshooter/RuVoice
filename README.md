# RuVoice

Локальный голосовой ввод на русском и английском: нажал сочетание клавиш, сказал — текст появился в активном поле. Полностью офлайн, без облака и подписок.

RuVoice — открытый форк [Handy](https://github.com/cjpais/Handy) (MIT). В основе распознавания — модель [GigaAM-v4](https://github.com/salute-developers/GigaAM) (MIT, Sber): русский и английский, пунктуация и регистр из коробки.

> **Статус:** MVP для macOS (arm64): GigaAM v4 через ONNX Runtime, GUI-диктовка проверена. Сборки — в [GitHub Releases](https://github.com/mxshooter/RuVoice/releases) (подпись ad-hoc, без нотаризации).

## Планы

- GigaAM-v4 (ONNX Runtime) как основная модель распознавания — без Python в рантайме.
- Кроссплатформенность: macOS, Windows, Linux — за счёт инфраструктуры Handy.
- Русский интерфейс (ru-локаль уже есть в Handy).
- Сделано: потоковое распознавание (160 мс) с живым предпросмотром, словарь терминов (кириллица и транслитерация), GigaAM Multilingual v2. Позже: профили текста.


## Модель GigaAM v4 (локально)

Пока модель ставится вручную (без хостинга и авто-скачивания):

```bash
# 1) один раз экспортировать бандл (см. scripts/gigaam/README.md)
python scripts/gigaam/export_onnx.py --out models/gigaam-v4-onnx
# 2) скопировать его в каталог данных приложения
scripts/gigaam/install_local.sh models/gigaam-v4-onnx
```

Затем перезапустите RuVoice (или нажмите «Пересканировать» в Настройках → Модели) и выберите **GigaAM v4 (RU/EN)**. Модель появится в списке как «своя» и будет работать через встроенный ONNX Runtime (`crates/gigaam-core`), без Python.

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
