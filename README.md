# Сравнение офлайн-распознавания речи на FLEURS

Материалы к статье на Хабре о сравнении ASR-движков на HONOR Pad 10 и Linux x86-64.

- [Интерактивное демо онлайн](https://de1l.github.io/asr-benchmark-fleurs/demo/) с 22 записями, расшифровками и пословной подсветкой ошибок (локальная копия — `demo/index.html`).
- [Восемь аудиопримеров из статьи](audio/) и [все 22 записи для демо](demo/audio/).
- [Эталоны и результаты замеров](data/) в JSON и JSONL. Некоторые логи Gemma начинаются с диагностической строки загрузки OpenCL.
- [Сводные таблицы](summary_tables.md) и [графики](charts/) в SVG и PNG.

## Пересчёт метрик и сборка демо

Для пересчёта из сохранённых результатов нужен Python 3.10 или новее. Для генерации PNG также нужны Pillow и Chrome или Chromium. Путь к браузеру можно задать переменной `CHROME`.

```sh
python3 -m pip install Pillow
python3 build_habr_assets.py
python3 build_demo_page.py
python3 score_tinyasr.py
```

Скрипты пересчитывают WER, CER и F1 пунктуации по сохранённым результатам. Новый замер распознавания требует исходных моделей и соответствующего стенда.

## Источник аудио и эталонных текстов

[Google FLEURS](https://huggingface.co/datasets/google/fleurs), тестовая выборка, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Исходные моно WAV (16 кГц) перекодированы в моно MP3 (64 кбит/с).

## Новые записи

[Бенчмарк реальной речи](real-speech/README.md) запускает GigaAM-v3, v4, Multilingual v2, TinyASR и Whisper на пользовательских записях и собирает расшифровки и WER. Личные аудиозаписи в репозиторий не входят.
