# Бенчмарк записей в реальных условиях

Запускает пять конфигураций на одном наборе русскоязычных записей и сохраняет расшифровки, WER и время обработки. Аудио и эталонные тексты остаются локальными. Для работы не нужны приложение или Android-устройство.

| Конфигурация | Режим |
|---|---|
| `gigaam-v3`, `gigaam-v4` | onnx-asr, e2e RNN-T INT8, целая запись |
| `gigaam-multilingual-v2` | потоковый RNN-T e2e, 100-мс блоки без ожидания, четыре потока CPU |
| `tinyasr` | пакет `en-ru-uk`, VAD, file, язык ru, beam 4 |
| `whisper-turbo` | faster-whisper, INT8 CPU, язык ru, beam 5 |

## Подготовка записей

Создайте JSON-манифест вне публичного репозитория. Пути абсолютные или относительные к файлу манифеста. `reference` необязателен. Идентификатор состоит из латинских букв, цифр, `_` или `-`, и не повторяется.

```json
[
  {"id": "cafe", "audio": "audio/cafe.m4a", "reference": "references/cafe.txt"},
  {"id": "street", "audio": "audio/street.wav", "reference": "references/street.txt"},
  {"id": "untagged", "audio": "audio/another.wav"}
]
```

Эталон — UTF-8-текст, сверьте его с аудио. WER без эталона не вычисляется. Программа приводит аудио через FFmpeg к моно PCM 16 бит 16 кГц. Файл результата и промежуточный WAV могут содержать личные данные.

## Установка

Нужны Python 3.10+, FFmpeg и Linux x86-64 для TinyASR. Установите Python-зависимости в отдельное окружение. На сервере использовались `onnx-asr 0.13.0` и `faster-whisper 1.2.1`.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install 'onnx-asr==0.13.0' 'faster-whisper==1.2.1'
```

При первом запуске onnx-asr и faster-whisper скачивают веса с Hugging Face. Их версии на сервере определяются содержимым локального кеша, ссылки на модели могут обновляться. Для точного воспроизведения сохраняйте использованные версии весов и ПО.

### TinyASR

Нужны Git, Rust и компилятор C. Из корня этого репозитория выполните команды, указав каталог для сборки и моделей вне репозитория.

```sh
mkdir -p "$HOME/asr-models"
git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git "$HOME/asr-models/tinyasr"
git -C "$HOME/asr-models/tinyasr" sparse-checkout set --cone src include
git -C "$HOME/asr-models/tinyasr" checkout 27a9038d667b49350b529dfcadb45c210f98be75
mkdir -p "$HOME/asr-models/tinyasr/src/bin"
cp real-speech/bench_tinyasr.rs "$HOME/asr-models/tinyasr/src/bin/bench_tinyasr.rs"
cargo build --release --manifest-path "$HOME/asr-models/tinyasr/Cargo.toml" --bin bench_tinyasr
curl -fL https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz | gzip -dc > "$HOME/asr-models/silero_vad.onnx"
curl -fL https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz | gzip -dc > "$HOME/asr-models/en-ru-uk.tzf"
```

### GigaAM Multilingual v2

Нужны Java, `javac`, ONNX Runtime Java и `org.json`. Компиляция в отдельный каталог:

```sh
mkdir -p "$HOME/asr-models/java"
javac -cp "$HOME/asr-models/ort.jar:$HOME/asr-models/json.jar" -d "$HOME/asr-models/java" real-speech/GigaamE2eBench.java
```

В `ort.jar` нужна Java-сборка ONNX Runtime с нативной библиотекой для вашего процессора. Для `json.jar` подходит `org.json`. В тесте использовались ONNX Runtime Java 1.28.0 и пакет потоковой GigaAM Multilingual v2 INT8 с `android.json`, `mel.onnx`, файлами frontend, encoder, decoder, joint и внешними данными ONNX. Подготовленный пакет не входит в репозиторий. Если у вас есть архив `gigaam-v2.zip` с этим пакетом, распакуйте его полностью, включая внешние файлы ONNX. Укажите каталог в `--ml-model`; в `--ml-encoder` при необходимости укажите имя файла энкодера. `android.json` содержит конфигурацию и словарь для этого раннера. Оригинальная модель — [GigaAM](https://github.com/salute-developers/GigaAM). Универсальный скрипт подготовки такого пакета здесь пока не включён.

## Запуск

```sh
python real-speech/benchmark.py /path/to/manifest.json --output /path/to/new-result-dir \
  --tiny-binary "$HOME/asr-models/tinyasr/target/release/bench_tinyasr" \
  --tiny-vad "$HOME/asr-models/silero_vad.onnx" \
  --tiny-model "$HOME/asr-models/en-ru-uk.tzf" \
  --ml-model "$HOME/asr-models/gigaam-ml-v2" \
  --java-classpath "$HOME/asr-models/java:$HOME/asr-models/ort.jar:$HOME/asr-models/json.jar"
```

Результирующий каталог должен отсутствовать до запуска. Можно выбрать часть моделей, например `--models gigaam-v3 gigaam-v4 whisper-turbo`, без параметров TinyASR и Java. По умолчанию используются четыре потока. `--threads` меняет число потоков Python-моделей и TinyASR. Потоковая Multilingual v2 пока поддерживает только четыре потока.

`results.json` содержит результаты по каждой модели и записи, хеш исходного аудио, длительность, отдельное время декодирования и WER там, где задан эталон. Версии пакетов, хеши локальных файлов моделей и найденные идентификаторы ревизий Hugging Face записываются в метаданные. `report.md` содержит сводку WER, короткие фрагменты с отличиями, таблицу попарных отличий между моделями, а также эталон и полные расшифровки в раскрывающихся блоках для каждой записи. Попарное число изменений показывает различие ответов, а не их правильность. В сравнении зачёркнуты пропущенные слова из эталона, полужирным выделены добавленные слова. При замене показаны оба варианта. Сравнение приводится после той же нормализации, поэтому регистр и пунктуация в нём не отображаются. Нормализация соответствует статье — NFKC, нижний регистр, `ё` в `е`, удаление пунктуации и символов. Для сравнения скорости требуются отдельные контролируемые замеры. При ошибке частичные результаты сохраняются вместе с `error.txt`.

```sh
cd real-speech && python -m unittest -v
```
