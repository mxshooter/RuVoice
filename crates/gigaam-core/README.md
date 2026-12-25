# gigaam-core

Rust-бэкенд распознавания GigaAM-v4 (RNN-T, dual-head `e2e` + `raw`) на ONNX Runtime через крейт [`ort`](https://ort.pyke.io/). Без Python в рантайме.

## Пайплайн

```
16 kHz mono f32 PCM
  → log-mel 64×T (torchaudio-совместимый: Hann 320, hop 160, HTK mel, log(clamp(1e-9, 1e9)))
  → v4_rnnt_encoder.onnx   [1,64,T] + [1] → encoded_len [1], head_outputs [2,1,F,320]
  → v4_rnnt_advance.onnx   [2,1,F,320] + [1] → tokens [steps,2,1] (greedy RNN-T)
  → SentencePiece decode (e2e / raw tokenizers)
```

Голова 0 — `e2e` (пунктуация и регистр), голова 1 — `raw` (порядок из `onnx_fc: [e2e, raw]`).

## API

```rust
use gigaam_core::GigaAm;

let mut model = GigaAm::load("models/gigaam-v4-onnx", 8)?;
let tr = model.transcribe(&pcm_16k_mono)?; // &[f32] в [-1, 1]
println!("{}", tr.e2e);
println!("{}", tr.raw);
```

Модельные файлы в репозиторий не входят: их готовит `scripts/gigaam/export_onnx.py` (см. `scripts/gigaam/README.md`; локально — `RuVoice/models/gigaam-v4-onnx/`).

Зависимости: `ort = "2.0.0-rc.15"` (по умолчанию скачивает пребилт ONNX Runtime 1.31 при сборке), `rustfft`, `sentencepiece-rs`, `hound`.

## CLI

```bash
cd crates/gigaam-core
cargo build --release
./target/release/gigaam-cli \
  --model-dir ../../models/gigaam-v4-onnx \
  --audio /path/to/16k.wav \
  --threads 8 --runs 3 \
  [--dump-features /tmp/features.bin]
```

`--dump-features` пишет сырые f32 little-endian признаки (64 × frames) для сверки с Python-референсом.

## Верификация (Phase 2, 2026-12-24)

- **Признаки** (`example.wav`, 11.29 с, 64×1128) против torchaudio-референса: max abs diff **0.00083**, mean **3.9e-6** (накопление f32 FFT).
- **Текст**: `e2e` и `raw` побитово совпадают с Python `infer_onnx` на всех трёх тестовых файлах (официальный пример, русско-английский микс, английская фраза).

## Бенчмарк (Rust release, CPU)

Apple M5 Pro, 24 ГБ RAM, macOS 27.3.1, ONNX Runtime 1.31 (prebuilt для `ort`), CPUExecutionProvider, 3 прогретых прогона:

| Потоки | example.wav (11.29 с) | mixed-ru-en.wav (9.17 с) | en.wav (8.83 с) | Загрузка сессий |
| ------ | --------------------- | ------------------------ | --------------- | --------------- |
| 4      | 0.204 с (55.4×)       | 0.163 с (56.1×)          | 0.168 с (52.6×) | ~3.0 с          |
| 8      | 0.188 с (60.1×)       | 0.157 с (58.4×)          | 0.154 с (57.5×) | ~2.9–3.0 с      |

Для сравнения — Python-бенчмарк: RTF 21–31×, медиана 0.30–0.42 с. Rust-бэкенд примерно в 1.8–2 раза быстрее.

## Примечания

- `load` занимает ~3 с: сессии создаются с `GraphOptimizationLevel::Level3` (оптимизация графа ORT). Если понадобится быстрый старт — можно понизить уровень или лениво инициализировать бэкенд.
- Полный контекст рассчитан на клипы до 30 с (`LONGFORM_THRESHOLD` GigaAM); длинные записи — через VAD-нарезку (Phase 5).
- Смешанные фразы: `e2e` может транслитерировать латинские термины («гитхаб акшенс»), `raw` сохраняет `github actions`. Выбор головы/словарь — в Phase 3.
- Следующий шаг — интеграция в Handy (`TranscriptionManager`, выбор модели, UI).
